use std::field::Field;
use std::field::BoundaryField;
use std::field::SurfaceField;

use std::solve::EllMatrix;
use std::solve::EllMatrixAction;
use std::solve::BiCGStab;
use std::solve::SolverInfo;
use std::solve::BiCGStabSolver;
use std::solve::DiagPrecon;
use std::solve::MatrixSol;
use std::solve::PreconAction;

use std::domain::Domain;
use std::gpu;
use std::gpu::ops;
use std::Res;
use std::ResView;
use std::dimension::Dimensions;
use std::dimension::PhyNum;
use std::print;
use std::println;

use std::schemes::gradient;
use std::schemes::difference;
use std::schemes::div;
use std::schemes::time;
use std::schemes::laplace;
use std::schemes::pressure;

use comp_navier_stokes::fields;
use comp_navier_stokes::consts;
use comp_navier_stokes::momentum;
use comp_navier_stokes::DIM;
use comp_navier_stokes::NFACES;
use comp_navier_stokes::SIMPLEC;
use comp_navier_stokes::delta_t;
use comp_navier_stokes::FP;


// auxiliary buffers
let phi_h_by_a: SurfaceField<FP, 1, 1> = SurfaceField::new(fields::domain);
let rho_by_a_f: SurfaceField<FP, 1, 1> = SurfaceField::new(fields::domain);
let rho_by_at_f: SurfaceField<FP, 1, 1> = SurfaceField::new(fields::domain);
let phid: SurfaceField<FP, 1, 1> = SurfaceField::new(fields::domain);
let dpdt: Field<FP, 1, 1> = Field::new(fields::domain);
// target buffers
let explicit_div_term: Field<FP, 1, 1> = Field::new(fields::domain);
let explicit_density_time_term: Field<FP, 1, 1> = Field::new(fields::domain);
let target_matrix: EllMatrix<FP, NFACES, 1> = EllMatrix::new(fields::domain.num_cells());
let div_matrix: EllMatrix<FP, NFACES, 1> = EllMatrix::new(fields::domain.num_cells());
let ddt_matrix: EllMatrix<FP, 0, 1> = EllMatrix::new(fields::domain.num_cells());
// reduce buffers
let reduce_explicit_terms: gpu::DeviceBuffer<gpu::DevicePointer<FP>> = gpu::DeviceBuffer::reduce_buffer([
    explicit_div_term.intern().buffer().as_device_ptr(),
    explicit_density_time_term.intern().buffer().as_device_ptr(),
    div_matrix.intern().source_terms().buffer().as_device_ptr(),
    ddt_matrix.intern().source_terms().buffer().as_device_ptr(),
    dpdt.intern().buffer().as_device_ptr(),
]);
let reduce_diag_terms: gpu::DeviceBuffer<gpu::DevicePointer<FP>> = gpu::DeviceBuffer::reduce_buffer([
    div_matrix.intern().diag().as_device_ptr(),
    ddt_matrix.intern().diag().as_device_ptr(),
]);
let reduce_terms: gpu::DeviceBuffer<gpu::DevicePointer<FP>> = gpu::DeviceBuffer::reduce_buffer([
    div_matrix.intern().terms().as_device_ptr(),
]);
let reduce_corr_terms: gpu::DeviceBuffer<gpu::DevicePointer<FP>> = gpu::DeviceBuffer::reduce_buffer([
    div_matrix.intern().corr_terms().buffer().as_device_ptr(),
]);
let reduce_pseudo_terms: gpu::DeviceBuffer<gpu::DevicePointer<FP>> = gpu::DeviceBuffer::reduce_buffer([
    div_matrix.intern().pseudo_terms().buffer().as_device_ptr(),
]);


let solver_info = SolverInfo::new(
    std::env_default("solver.pressure.max_iters", 50_usize),
    {
        let tmp: FP = consts::dims.non_dim(std::env_default::<PhyNum>("solver.pressure.tolerance", PhyNum::new(1.0 , "uPa")));
        tmp * tmp
    },
    std::env_default("solver.pressure.stab", 1.0e-7),
);
let solver: BiCGStab<FP, DiagPrecon<FP, 1>, 1> = BiCGStab::with_diag_precon(fields::domain.num_cells(), solver_info);


// loading schemes...
const DDT: str = std::env_default("solver.pressure.schemes.ddt", "euler-second");
const DDT_CORR: str = std::env_default("solver.pressure.schemes.ddt_corr", "euler-second");
const CONVECTION: str = std::env_default("solver.pressure.schemes.convection", "linear");



/// Discretizes all orthogonal terms of the pressure equation.
fn build_orthogonal() {
    discretize_orthogonal();
}

/// Discretizes all non-orthogonal terms of the pressure equation and reduces the pre-built
/// orthogonal terms with the updated non-orthogonal terms to the final equation system.
/// This equation system can then be solved using [solve_pressure].
fn build_non_orthogonal() {
    discretize_non_orthogonal();
    reduce();
}

/// Solves the discretized pressure equation system and updates the pressure field based on
/// the result.
fn solve_pressure() {
    comptime {
        PreconAction::<_, _, _, NFACES, DIM, _>::new(solver, target_matrix.intern())
    }.dispatch();
    gpu::synchronize();
    let s = solver.solve(fields::domain, target_matrix, comptime { fields::p.field_as_ptr() });

    // print("solved pressure equation with ");
    // print(s.iterations());
    // print(" iterations and a total residual of ");
    // println(s.err());

    fields::p.buffer_all::<"least-square", _>(fields::domain);
}

/// Corrects the flux vector using the flux from the discretized pressure equation.
fn correct_flux() {
    comptime {
        EllMatrixAction::corr_face_h(
            fields::domain,
            target_matrix.as_device_ptr(),
            fields::phi.as_device_ptr(),
            fields::p.as_device_ptr().field(),
            phi_h_by_a.as_device_ptr(),
        )
    }.dispatch();
    gpu::synchronize();
}

/// Corrects the velocity field using the velocity corrector equation from the SIMPLE algorithm.
fn correct_velocity() {
    comptime {
        ops::VecTrippleStrideAction::sub(
            Res::new(fields::u.intern().field().buffer().len()).into(),
            DIM as u32,
            momentum::h_by_a.intern().field().buffer().as_device_ptr(),
            momentum::pressure_src.intern().buffer().as_device_ptr(),
            momentum::a_inv.intern().buffer().as_device_ptr(),
            fields::u.intern().field().buffer().as_device_ptr(),
        )
    }.dispatch();
    gpu::synchronize();
}

/// Rebuilts the time-dependent buffer system inside of the pressure equation.
fn rebuild_time_buffer() {
    comptime {
        time::TimeDifferenceAction::<_, DDT, _, _, _>::explicit(
            fields::domain,
            fields::dp_dt.as_device_ptr(),
            delta_t.into(),
            consts::neg_psi.into(),
            fields::p.as_device_ptr(),
            dpdt.as_device_ptr(),
        )
    }.dispatch();
    gpu::synchronize();
}



/// Reduces the buffers into the final target matrix
fn reduce() {
    comptime {
        gpu::ReduceAction::reduce_buffer(
            Res::new(target_matrix.intern().source_terms().buffer().len()).into(),
            target_matrix.intern().source_terms().buffer().as_device_ptr(),
            reduce_explicit_terms,
        )
    }.dispatch();
    comptime {
        gpu::ReduceAction::reduce_buffer(
            Res::new(target_matrix.intern().diag().len()).into(),
            target_matrix.intern().diag().as_device_ptr(),
            reduce_diag_terms,
        )
    }.dispatch();
    comptime {
        gpu::ReduceAction::reduce_buffer(
            Res::new(target_matrix.intern().terms().len()).into(),
            target_matrix.intern().terms().as_device_ptr(),
            reduce_terms,
        )
    }.dispatch();
    comptime {
        gpu::ReduceAction::reduce_buffer(
            Res::new(target_matrix.intern().corr_terms().buffer().len()).into(),
            target_matrix.intern().corr_terms().buffer().as_device_ptr(),
            reduce_corr_terms,
        )
    }.dispatch();
    comptime {
        gpu::ReduceAction::reduce_buffer(
            Res::new(target_matrix.intern().pseudo_terms().buffer().len()).into(),
            target_matrix.intern().pseudo_terms().buffer().as_device_ptr(),
            reduce_pseudo_terms,
        )
    }.dispatch();
    gpu::synchronize();
}

#[inline]
fn discretize_non_orthogonal() {
    comptime {
        laplace::LaplaceAction::sparse_scale(
            fields::domain,
            fields::p.as_device_ptr(),
            consts::neg_eu.into(),
            Res::<FP>::new(1.0).into(),
            target_matrix.as_device_ptr(),
            if SIMPLEC {
                rho_by_at_f.as_device_ptr()
            } else {
                rho_by_a_f.as_device_ptr()
            }
        )
    }.dispatch();
    gpu::synchronize();
}

#[inline]
fn rebuild_surface_fields() {
    comptime {
        difference::InterpolateCellAction::<_, "linear", _, _, _>::difference(
            fields::domain,
            fields::rho.as_device_ptr(),
            momentum::by_a.as_device_ptr(),
            rho_by_a_f.as_device_ptr(),
        )
    }.dispatch();

    if SIMPLEC {
        comptime {
            difference::InterpolateCellAction::<_, "linear", _, _, _>::difference(
                fields::domain,
                fields::rho.as_device_ptr(),
                momentum::by_at.as_device_ptr(),
                rho_by_at_f.as_device_ptr(),
            )
        }.dispatch();
    }
    gpu::synchronize();

    let flux_corr = comptime { SurfaceField::<_, 1, 1>::new(fields::domain) };
    // prepare correction term
    comptime {
        time::TimeCorrectionAction::<FP, DDT_CORR, 1, _, _>::compressible(
            fields::domain,
            fields::drho_dt.as_device_ptr(),
            fields::du_dt.as_device_ptr(),
            fields::dphi_dt.as_device_ptr(),
            delta_t.into(),
            Res::<FP>::new(1.0).into(),
            flux_corr.intern().buffer().as_device_ptr(),
        )
    }.dispatch();
    gpu::synchronize();
    // discretize
    let f = comptime {
        pressure::PressureFields::new(fields::p.as_device_ptr(), fields::rho.as_device_ptr())
    };
    let s = comptime {
        pressure::PressureSurfaces::new(
            flux_corr.as_device_ptr(),
            rho_by_a_f.as_device_ptr(),
            phi_h_by_a.as_device_ptr(),
            phid.as_device_ptr(),
        )
    };
    if SIMPLEC {
        comptime {
            pressure::PressureAction::correct_consistent_flux(
                fields::domain,
                f,
                s,
                consts::psi.into(),
                rho_by_at_f.as_device_ptr(),
                consts::eu.into(),
            )
        }.dispatch();
    } else {
        comptime {
            pressure::PressureAction::correct_flux(
                fields::domain,
                f,
                s,
                consts::psi.into(),
            )
        }.dispatch();
    }
    gpu::synchronize();
}

fn discretize_orthogonal() {
    rebuild_surface_fields();
    // discretize explicit density term
    comptime {
        time::TimeDifferenceAction::<_, DDT, _, _, _>::explicit(
            fields::domain,
            fields::drho_dt.as_device_ptr(),
            delta_t.into(),
            Res::<FP>::new(1.0).into(),
            fields::rho.as_device_ptr(),
            explicit_density_time_term.as_device_ptr(),
        )
    }.dispatch();
    // discretize explicit div term
    comptime {
        div::DivAction::div_surface(
            fields::domain,
            phi_h_by_a.as_device_ptr(),
            Res::<FP>::new(1.0).into(),
            explicit_div_term.intern().buffer().as_device_ptr(),
        )
    }.dispatch();
    // discretize div term
    comptime {
        div::DivWithFluxAction::<_, CONVECTION, _, _, _>::implicit(
            fields::domain,
            fields::p.as_device_ptr(),
            phid.as_device_ptr(),
            Res::<FP>::new(1.0).into(),
            div_matrix.as_device_ptr(),
        )
    }.dispatch();
    // discretize corr dpdt term
    comptime {
        time::TimeDifferenceAction::<_, DDT, _, _, _>::sparse(
            fields::domain,
            fields::dp_dt.as_device_ptr(),
            delta_t.into(),
            consts::psi.into(),
            ddt_matrix.as_device_ptr(),
        )
    }.dispatch();
    gpu::synchronize();
}

