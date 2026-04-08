use std::field::BoundaryField;
use std::field::Field;
use std::field::BoundaryCondition;

use std::math::SVector;
use std::gpu;
use std::gpu::ops;
use std::gpu::DevicePointer;
use std::gpu::DeviceBuffer;
use std::Res;
use std::ResView;
use std::print;
use std::println;
use std::dimension::PhyNum;

use comp_navier_stokes::DIM;
use comp_navier_stokes::NFACES;
use comp_navier_stokes::consts;
use comp_navier_stokes::fields;
use comp_navier_stokes::momentum;
use comp_navier_stokes::pressure;
use comp_navier_stokes::density;

use std::schemes::compressible;

/// Factor in front of the dampening function.
/// This is usually set to scale with the inverse of the time-step size.
let dampen_factor: f64 = std::env("consts.dampen_strength");
let PI: f64 = 3.14159265_f64;

/// Dampening strength depending on the position in the domain `pos`.
?comptime fn dampen_strength_fn(pos: SVector<f64, DIM>) -> f64 {
    let dampen_exp: f64 = 1.0 / consts::dims.non_dim(std::env("consts.dampen_exponent"));
    dampen_factor * (f64::exp(f64::max(0.0, dampen_exp * pos.index(0))) - 1.0) / (f64::exp(1.0) - 1.0)
}

/// Calculates the phase shift due to the position of the cell in the dampening
/// domain.
?comptime fn phase_shift_fn(pos: SVector<f64, DIM>) -> f64 {
    let rlambda: f64 = consts::f_value / consts::c_value;
    let time_from_source: f64 = std::env("consts.domain_length");
    - (pos.index(0) * rlambda + time_from_source) * PI * 2.0_f64
}

/// Dampening strength function, rendered to a field for each cell-center.
let dampen_strength: Field<f64, 1, 1> = Field::new(fields::domain);
let phase_shift: Field<f64, 1, 1> = Field::new(fields::domain);

/// Dampening strength function, rendered to a field for each boundary face center
let dampen_strength_mantle: Field<f64, 1, 1> = Field::zeros(fields::domain.count_boundary_faces("mantle"));
let phase_shift_mantle: Field<f64, 1, 1> = Field::zeros(fields::domain.count_boundary_faces("mantle"));
let src_mantle: Field<f64, DIM, 1> = Field::zeros(fields::domain.count_boundary_faces("mantle"));

/// Sets the boundary conditions for the velocity field (temporary)
fn init_boundaries() {
    fields::u.set_bc(fields::domain.get_boundary_id("mantle"), BoundaryCondition::dirichlet_fixed(comptime { src_mantle.intern() }));
}

/// Initializes the dampending function by inserting the evaluated dampening
/// function `dampen_strength` into the corresponding buffer `dampen_strength`.
fn init() {
    let mut i: usize = 0;
    loop {
        if i >= comptime { dampen_strength.intern().buffer().len() } { break; }

        let pos = fields::domain.get_cell_center(i);
        comptime { dampen_strength.intern() }
            .set(i, [SVector::<f64, 1>::new(dampen_strength_fn(pos))]);
        comptime { phase_shift.intern() }
            .set(i, [SVector::<f64, 1>::new(phase_shift_fn(pos))]);
        
        i += 1;
    }
    // multiply with cell volumes
    comptime {
        ops::VecBinopAction::mul(
            Res::new(dampen_strength.intern().buffer().len() as u32).into(),
            dampen_strength.intern().buffer().as_device_ptr(),
            fields::domain.gpu().cell_volumes().as_device_ptr(),
            dampen_strength.intern().buffer().as_device_ptr(),
        )
    }.dispatch();

    // setting dampening strength for boundary faces
    let boundary_id = fields::domain.get_boundary_id("mantle");
    i = 0;
    loop {
        if i >= comptime { dampen_strength_mantle.intern().buffer().len() } { break; }

        let global_id = fields::domain.bf_id_to_gf_id(i, boundary_id);
        let pos = fields::domain.get_face_center(global_id);

        comptime { dampen_strength_mantle.intern() }
            .set(i, [SVector::<f64, 1>::new(dampen_strength_fn(pos))]);
        comptime { phase_shift_mantle.intern() }
            .set(i, [SVector::<f64, 1>::new(phase_shift_fn(pos))]);
        
        i += 1;
    }
}

let reference_velocity: Field<f64, DIM, 1> = Field::new(fields::domain);
let reference_pressure: Field<f64, 1, 1> = Field::new(fields::domain);
let reference_density: Field<f64, 1, 1> = Field::new(fields::domain);

fn calc_reference_solution() {
    wave_reference(phase_shift, dampen_strength);
}

fn suppress_pressure() {
    let target_matrix = pressure::target_matrix;

    comptime {
        ops::VecBinopAction::<f64>::add(
            Res::<u32>::new(target_matrix.intern().diag().len() as u32).into(),
            target_matrix.intern().diag().as_device_ptr(),
            dampen_strength.intern().buffer().as_device_ptr(),
            target_matrix.intern().diag().as_device_ptr(),
        )
    }.dispatch();
    gpu::synchronize();

    // add source terms
    comptime {
        ops::VecBinopAction::<f64>::sub(
            Res::<u32>::new(reference_pressure.intern().buffer().len() as u32).into(),
            target_matrix.intern().source_terms().buffer().as_device_ptr(),
            reference_pressure.intern().buffer().as_device_ptr(),
            target_matrix.intern().source_terms().buffer().as_device_ptr(),
        )
    }.dispatch();
    gpu::synchronize();
}

fn suppress_density() {
    // let target_matrix = density::ddt_mat;

    // comptime {
    //     ops::VecBinopAction::<f64>::add(
    //         Res::<u32>::new(target_matrix.intern().diag().len() as u32).into(),
    //         target_matrix.intern().diag().as_device_ptr(),
    //         dampen_strength.intern().buffer().as_device_ptr(),
    //         target_matrix.intern().diag().as_device_ptr(),
    //     )
    // }.dispatch();
    // gpu::synchronize();

    // comptime {
    //     ops::VecBinopAction::<f64>::sub(
    //         Res::<u32>::new(reference_density.intern().buffer().len() as u32).into(),
    //         target_matrix.intern().source_terms().buffer().as_device_ptr(),
    //         reference_density.intern().buffer().as_device_ptr(),
    //         target_matrix.intern().source_terms().buffer().as_device_ptr(),
    //     )
    // }.dispatch();
    // gpu::synchronize();
}

/// Suppresses reflections at the end of the fluid domain by forcing
/// the system towards a reference solution.
///
/// # Reference solution
///
/// There are several valid choices for reference solutions.
/// The most straight forward approach is forcing the domain towards zero.
/// However, for good results, this requires **many** wavelenghts of additional
/// space behind the actual simulation domain.
/// Thus, this method is exceedingly cost intensive.
///
/// A more sensible approach might by to force the domain towards
/// a non-reflected, traveling wave near the outlet.
/// However, this needs to be tested.
fn suppress() {
    // add dampening strength to the diagonal of the momentum equation
    let target_matrix = momentum::mat0;
    let source_matrix = momentum::mat1;

    // std::println("suppressing values...");

    comptime {
        ops::VecBinopAction::<f64>::add(
            Res::<u32>::new(target_matrix.intern().diag().len() as u32).into(),
            target_matrix.intern().diag().as_device_ptr(),
            dampen_strength.intern().buffer().as_device_ptr(),
            target_matrix.intern().diag().as_device_ptr(),
        )
    }.dispatch();
    gpu::synchronize();
    
    // add source terms
    // let src: Field<f64, DIM, 1> = comptime { Field::new(fields::domain) };
    // let src_p: Field<f64, DIM, 1> = comptime { Field::new(fields::domain) };
    // wave_reference(phase_shift, dampen_strength, src);

    // add to the source terms of the matrix system
    comptime {
        ops::VecBinopAction::<f64>::sub(
            Res::<u32>::new(reference_velocity.intern().buffer().len() as u32).into(),
            target_matrix.intern().source_terms().buffer().as_device_ptr(),
            reference_velocity.intern().buffer().as_device_ptr(),
            target_matrix.intern().source_terms().buffer().as_device_ptr(),
        )
    }.dispatch();
    comptime {
        ops::VecBinopAction::<f64>::sub(
            Res::<u32>::new(reference_velocity.intern().buffer().len() as u32).into(),
            source_matrix.intern().source_terms().buffer().as_device_ptr(),
            reference_velocity.intern().buffer().as_device_ptr(),
            source_matrix.intern().source_terms().buffer().as_device_ptr(),
        )
    }.dispatch();
    gpu::synchronize();

    // set boundary condition for mantle surfaces
    wave_reference_mantle(src_mantle);
}

fn wave_reference_mantle(
    comptime dst: Field<f64, DIM, 1>,
) {
    let shift = phase_shift_mantle;
    let strength = dampen_strength_mantle;

    
    let mut dampen_direction = SVector::zeros();
    dampen_direction = dampen_direction.index_set(0, 1.0);

    let ref: Field<f64, 1, 1> = comptime { Field::new(fields::domain) };
    let phase: Res<f64> = comptime { Res::new(0.0) };
    phase <- comp_navier_stokes::time.get() * consts::f_value * PI * 2.0_f64;
    
    comptime {
        ops::VecScalarAction::add(
            Res::new(shift.intern().buffer().len()).into(),
            shift.intern().buffer().as_device_ptr(),
            phase.into(),
            ref.intern().buffer().as_device_ptr(),
        )
    }.dispatch();
    gpu::synchronize();
    // limit phase to positive values
    comptime {
        ops::VecScalarAction::max(
            Res::new(ref.intern().buffer().len()).into(),
            ref.intern().buffer().as_device_ptr(),
            Res::<f64>::new(0.0_f64).into(),
            ref.intern().buffer().as_device_ptr(),
        )
    }.dispatch();
    gpu::synchronize();
    
    // transform into sin(phase) * amp
    comptime {
        ops::VecSingleAction::sin(
            Res::new(ref.intern().buffer().len()).into(),
            ref.intern().buffer().as_device_ptr(),
            ref.intern().buffer().as_device_ptr(),
        )
    }.dispatch();
    gpu::synchronize();
    // add amplitude
    comptime {
        let p_amp: f64 = consts::dims.non_dim(std::env("consts.p_amp"));
        let rho: f64 = consts::dims.non_dim(std::env("consts.rho"));
        let c: f64 = consts::c_value;
        
        let u_amp: f64 = (p_amp / (rho * c)) * consts::amp_factor;
        ops::VecScalarAction::mul(
            Res::new(ref.intern().buffer().len()).into(),
            ref.intern().buffer().as_device_ptr(),
            Res::new(u_amp).into(),
            ref.intern().buffer().as_device_ptr(),
        )
    }.dispatch();
    gpu::synchronize();
    
    // calc final source terms from reference scaling field
    comptime { dst.intern() }.fill(dampen_direction);
    comptime {
        ops::VecStrideAction::mul(
            Res::<u32>::new(dst.intern().buffer().len() as u32).into(),
            DIM as u32,
            dst.intern().buffer().as_device_ptr(),
            ref.intern().buffer().as_device_ptr(),
            dst.intern().buffer().as_device_ptr(),
        )
    }.dispatch();
    gpu::synchronize();
}

/// Calculates a reference wave form for the velocity destribution on a
/// surface for center field.
fn wave_reference(
    /// Phase shift field
    comptime shift: Field<f64, 1, 1>,
    /// Dampening strength
    comptime strength: Field<f64, 1, 1>,
) {
    let mut dampen_direction = SVector::zeros();
    dampen_direction = dampen_direction.index_set(0, 1.0);

    let ref: Field<f64, 1, 1> = comptime { Field::new(fields::domain) };
    let phase: Res<f64> = comptime { Res::new(0.0) };
    phase <- comp_navier_stokes::time.get() * consts::f_value * PI * 2.0_f64;
    
    comptime {
        ops::VecScalarAction::add(
            Res::new(shift.intern().buffer().len()).into(),
            shift.intern().buffer().as_device_ptr(),
            phase.into(),
            ref.intern().buffer().as_device_ptr(),
        )
    }.dispatch();
    gpu::synchronize();
    // limit phase to positive values
    comptime {
        ops::VecScalarAction::max(
            Res::new(ref.intern().buffer().len()).into(),
            ref.intern().buffer().as_device_ptr(),
            Res::<f64>::new(0.0_f64).into(),
            ref.intern().buffer().as_device_ptr(),
        )
    }.dispatch();
    gpu::synchronize();
    
    // transform into sin(phase) * amp
    comptime {
        ops::VecSingleAction::sin(
            Res::new(ref.intern().buffer().len()).into(),
            ref.intern().buffer().as_device_ptr(),
            ref.intern().buffer().as_device_ptr(),
        )
    }.dispatch();
    gpu::synchronize();
    // add amplitude

    // let p_amp: f64 = consts::dims.non_dim(std::env("consts.p_amp"));
    // let rho: f64 = consts::dims.non_dim(std::env("consts.rho"));
    // let c: f64 = consts::c_value;
        
    // let u_amp: f64 = (p_amp / (rho * c)) * consts::amp_factor;
    // print("calculated velocity amplitude: ");
    // print(u_amp);
    // println(" in non-dimensional units");

    // let ref_p: Field<f64, 1, 1> = comptime { Field::new(fields::domain) };
    comptime {
        ops::VecBinopAction::mul(
            Res::new(ref.intern().buffer().len()).into(),
            ref.intern().buffer().as_device_ptr(),
            strength.intern().buffer().as_device_ptr(),
            ref.intern().buffer().as_device_ptr(),
        )
    }.dispatch();
    gpu::synchronize();

    comptime {
        let p_amp: f64 = consts::dims.non_dim(std::env("consts.p_amp"));
        ops::VecScalarAction::mul(
            Res::new(ref.intern().buffer().len() as u32).into(),
            ref.intern().buffer().as_device_ptr(),
            Res::new(p_amp).into(),
            reference_pressure.intern().buffer().as_device_ptr(),
        )
    }.dispatch();
    
    comptime {
        let p_amp: f64 = consts::dims.non_dim(std::env("consts.p_amp"));
        let rho_amp = p_amp * consts::psi_value;
        ops::VecScalarAction::mul(
            Res::new(ref.intern().buffer().len() as u32).into(),
            ref.intern().buffer().as_device_ptr(),
            Res::new(rho_amp).into(),
            reference_density.intern().buffer().as_device_ptr(),
        )
    }.dispatch();
    gpu::synchronize();

    comptime {
        let p_amp: f64 = consts::dims.non_dim(std::env("consts.p_amp"));
        let rho: f64 = consts::dims.non_dim(std::env("consts.rho"));
        let c: f64 = consts::c_value;
        
        let u_amp: f64 = (p_amp / (rho * c)) * consts::amp_factor;        
        ops::VecScalarAction::mul(
            Res::new(ref.intern().buffer().len()).into(),
            ref.intern().buffer().as_device_ptr(),
            Res::new(u_amp).into(),
            ref.intern().buffer().as_device_ptr(),
        )
    }.dispatch();
    comptime {
        ops::VecScalarAction::add(
            Res::new(reference_density.intern().buffer().len()).into(),
            reference_density.intern().buffer().as_device_ptr(),
            consts::rho0.into(),
            reference_density.intern().buffer().as_device_ptr(),
        )
    }.dispatch();
    gpu::synchronize();

    // calc final source terms from reference scaling field
    comptime { reference_velocity.intern() }.fill(dampen_direction);
    comptime {
        ops::VecStrideAction::mul(
            Res::<u32>::new(reference_velocity.intern().buffer().len() as u32).into(),
            DIM as u32,
            reference_velocity.intern().buffer().as_device_ptr(),
            ref.intern().buffer().as_device_ptr(),
            reference_velocity.intern().buffer().as_device_ptr(),
        )
    }.dispatch();
    gpu::synchronize();
}

