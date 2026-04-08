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
use comp_navier_stokes::FP;

/// Factor in front of the dampening function.
/// This is usually set to scale with the inverse of the time-step size.
let dampen_factor: FP = 1.0;
let PI: FP = 3.14159265;

/// Dampening strength depending on the position in the domain `pos`.
?comptime fn dampen_strength_fn(pos: SVector<FP, DIM>) -> FP {
    let dampen_exp: FP = consts::non_dim(1e1, "m^-1");
    dampen_factor * f32::exp(dampen_exp * pos.index(0))
}

/// Calculates the phase shift due to the position of the cell in the dampening
/// domain.
?comptime fn phase_shift_fn(pos: SVector<FP, DIM>) -> FP {
    let rlambda: FP = consts::f_value / consts::c_value;
    let time_from_source: FP = 0.0; // std::env("consts.domain_length");
    - (pos.index(0) * rlambda + time_from_source) * PI * 2.0
}

/// Dampening strength function, rendered to a field for each cell-center.
let dampen_strength: Field<FP, 1, 1> = Field::new(fields::domain);
let phase_shift: Field<FP, 1, 1> = Field::new(fields::domain);

/// Dampening strength function, rendered to a field for each boundary face center
let dampen_strength_mantle: Field<FP, 1, 1> = Field::zeros(fields::domain.count_boundary_faces("mantle"));
let phase_shift_mantle: Field<FP, 1, 1> = Field::zeros(fields::domain.count_boundary_faces("mantle"));
let src_mantle: Field<FP, DIM, 1> = Field::zeros(fields::domain.count_boundary_faces("mantle"));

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
            .set(i, [SVector::<FP, 1>::new(dampen_strength_fn(pos))]);
        comptime { phase_shift.intern() }
            .set(i, [SVector::<FP, 1>::new(phase_shift_fn(pos))]);
        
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
            .set(i, [SVector::<FP, 1>::new(dampen_strength_fn(pos))]);
        comptime { phase_shift_mantle.intern() }
            .set(i, [SVector::<FP, 1>::new(phase_shift_fn(pos))]);
        
        i += 1;
    }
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

    comptime {
        ops::VecBinopAction::<FP>::add(
            Res::<u32>::new(target_matrix.intern().diag().len() as u32).into(),
            target_matrix.intern().diag().as_device_ptr(),
            dampen_strength.intern().buffer().as_device_ptr(),
            target_matrix.intern().diag().as_device_ptr(),
        )
    }.dispatch();
    gpu::synchronize();
    
    // add source terms
    let src: Field<FP, DIM, 1> = comptime { Field::new(fields::domain) };
    wave_reference(phase_shift, dampen_strength, src);

    // add to the source terms of the matrix system
    comptime {
        ops::VecBinopAction::<FP>::sub(
            Res::<u32>::new(src.intern().buffer().len() as u32).into(),
            target_matrix.intern().source_terms().buffer().as_device_ptr(),
            src.intern().buffer().as_device_ptr(),
            target_matrix.intern().source_terms().buffer().as_device_ptr(),
        )
    }.dispatch();
    comptime {
        ops::VecBinopAction::<FP>::sub(
            Res::<u32>::new(src.intern().buffer().len() as u32).into(),
            source_matrix.intern().source_terms().buffer().as_device_ptr(),
            src.intern().buffer().as_device_ptr(),
            source_matrix.intern().source_terms().buffer().as_device_ptr(),
        )
    }.dispatch();
    gpu::synchronize();

    // set boundary condition for mantle surfaces
    wave_reference_mantle(src_mantle);
}

fn wave_reference_mantle(
    comptime dst: Field<FP, DIM, 1>,
) {
    let shift = phase_shift_mantle;
    let strength = dampen_strength_mantle;

    
    let mut dampen_direction = SVector::zeros();
    dampen_direction = dampen_direction.index_set(0, 1.0);

    let ref: Field<FP, 1, 1> = comptime { Field::new(fields::domain) };
    let phase: Res<FP> = comptime { Res::new(0.0) };
    phase <- comp_navier_stokes::time.get() * consts::f_value * PI * 2.0;
    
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
            Res::<FP>::new(0.0).into(),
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
        let p_amp: FP = consts::dims.non_dim(std::env_default("consts.p_amp", PhyNum::new(10.0, "kPa")));
        let u_amp: FP = consts::non_dim(6.75, "mm s^-1");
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
    comptime shift: Field<FP, 1, 1>,
    /// Dampening strength
    comptime strength: Field<FP, 1, 1>,
    comptime dst: Field<FP, DIM, 1>,
) {
    let mut dampen_direction = SVector::zeros();
    dampen_direction = dampen_direction.index_set(0, 1.0);

    let ref: Field<FP, 1, 1> = comptime { Field::new(fields::domain) };
    let phase: Res<FP> = comptime { Res::new(0.0) };
    phase <- comp_navier_stokes::time.get() * consts::f_value * PI * 2.0;
    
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
            Res::<FP>::new(0.0).into(),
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
        let p_amp: FP = consts::dims.non_dim(std::env_default("consts.p_amp", PhyNum::new(10.0, "kPa")));
        let u_amp: FP = consts::non_dim(6.75, "mm s^-1");
        ops::VecScalarAction::mul(
            Res::new(ref.intern().buffer().len()).into(),
            ref.intern().buffer().as_device_ptr(),
            Res::new(u_amp).into(),
            ref.intern().buffer().as_device_ptr(),
        )
    }.dispatch();
    gpu::synchronize();
    comptime {
        ops::VecBinopAction::mul(
            Res::new(ref.intern().buffer().len()).into(),
            ref.intern().buffer().as_device_ptr(),
            strength.intern().buffer().as_device_ptr(),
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

