//! Pressure-Poisson equation and SIMPLE velocity / flux correction.
//!
//! # Role in the SIMPLE algorithm
//!
//! The SIMPLE (Semi-Implicit Method for Pressure-Linked Equations) algorithm
//! decouples the momentum and pressure equations by a predictor-corrector
//! approach:
//!
//!  1. Predict velocity  v*  from momentum.eq (pressure held from previous iter).
//!  2. Solve this Poisson-like pressure equation for a pressure correction dp.
//!  3. Correct the face flux phi and cell velocity v using dp.
//!
//! The pressure equation is derived by substituting the SIMPLE velocity
//! correction into the continuity equation:
//!
//!   k^2 * d_t rho  =  -div(phi)  +  q
//!
//! with  phi  replaced by the Rhie-Chow corrected expression:
//!
//!   phi = phi_h_by_a  -  (rho/A) * (grad p)_face · n_face * A_face
//!
//! Rearranging yields an implicit equation for p.
//!
//! # Non-orthogonal corrections
//!
//! On non-orthogonal meshes the Laplacian has an explicit cross-diffusion
//! component.  This is handled by iterating:
//!
//!   1. build_orthogonal()   — assemble the implicit orthogonal stencil
//!   2. build_non_orthogonal() — add the cross-diffusion correction and
//!                               reduce to the final target_matrix
//!   3. solve_pressure()     — solve target_matrix for p
//!
//! This is the same structure as the original compressible NS solver.
//! See pressure.eq in comp_navier_stokes_f64 for the original derivation.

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

use comp_lns::fields;
use comp_lns::consts;
use comp_lns::momentum;
use comp_lns::DIM;
use comp_lns::NFACES;
use comp_lns::SIMPLEC;
use comp_lns::delta_t;

// ---------------------------------------------------------------------------
// Auxiliary surface fields
// ---------------------------------------------------------------------------

/// Rhie-Chow corrected face flux  A^-1 H(v) · n.
let phi_h_by_a: SurfaceField<f64, 1, 1> = SurfaceField::new(fields::domain);

/// Density-weighted A^-1 face value  rho/A  (SIMPLE).
let rho_by_a_f: SurfaceField<f64, 1, 1> = SurfaceField::new(fields::domain);

/// Consistent flux variant  rho/(A+H1)  (SIMPLEC).
let rho_by_at_f: SurfaceField<f64, 1, 1> = SurfaceField::new(fields::domain);

/// Corrected face flux (after time correction).
let phid: SurfaceField<f64, 1, 1> = SurfaceField::new(fields::domain);

/// Explicit pressure time derivative  -psi_lns * d_t p  (for compressible correction).
let dpdt: Field<f64, 1, 1> = Field::new(fields::domain);

// ---------------------------------------------------------------------------
// Explicit intermediate buffers
// ---------------------------------------------------------------------------

let explicit_div_term: Field<f64, 1, 1> = Field::new(fields::domain);
let explicit_density_time_term: Field<f64, 1, 1> = Field::new(fields::domain);

// ---------------------------------------------------------------------------
// Linear equation system matrices
// ---------------------------------------------------------------------------

/// Final assembled pressure system.
let target_matrix: EllMatrix<f64, NFACES, 1> = EllMatrix::new(fields::domain.num_cells());

/// Divergence contribution matrix.
let div_matrix: EllMatrix<f64, NFACES, 1> = EllMatrix::new(fields::domain.num_cells());

/// Density time-derivative contribution matrix.
let ddt_matrix: EllMatrix<f64, 0, 1> = EllMatrix::new(fields::domain.num_cells());

// ---------------------------------------------------------------------------
// GPU reduce buffers
// ---------------------------------------------------------------------------

let reduce_explicit_terms: gpu::DeviceBuffer<gpu::DevicePointer<f64>> = gpu::DeviceBuffer::reduce_buffer([
    explicit_div_term.intern().buffer().as_device_ptr(),
    explicit_density_time_term.intern().buffer().as_device_ptr(),
    div_matrix.intern().source_terms().buffer().as_device_ptr(),
    ddt_matrix.intern().source_terms().buffer().as_device_ptr(),
    dpdt.intern().buffer().as_device_ptr(),
]);
let reduce_diag_terms: gpu::DeviceBuffer<gpu::DevicePointer<f64>> = gpu::DeviceBuffer::reduce_buffer([
    div_matrix.intern().diag().as_device_ptr(),
    ddt_matrix.intern().diag().as_device_ptr(),
]);
let reduce_terms: gpu::DeviceBuffer<gpu::DevicePointer<f64>> = gpu::DeviceBuffer::reduce_buffer([
    div_matrix.intern().terms().as_device_ptr(),
]);
let reduce_corr_terms: gpu::DeviceBuffer<gpu::DevicePointer<f64>> = gpu::DeviceBuffer::reduce_buffer([
    div_matrix.intern().corr_terms().buffer().as_device_ptr(),
]);
let reduce_pseudo_terms: gpu::DeviceBuffer<gpu::DevicePointer<f64>> = gpu::DeviceBuffer::reduce_buffer([
    div_matrix.intern().pseudo_terms().buffer().as_device_ptr(),
]);

// ---------------------------------------------------------------------------
// Iterative solver
// ---------------------------------------------------------------------------

let solver_info = SolverInfo::new(
    std::env_default("solver.pressure.max_iters", 50_usize),
    {
        let tmp: f64 = consts::dims.non_dim(std::env_default::<PhyNum>("solver.pressure.tolerance", PhyNum::new(1.0 , "uPa")));
        tmp * tmp
    },
    std::env_default("solver.pressure.stab", 1e-7),
);
let solver: BiCGStab<f64, DiagPrecon<f64, 1>, 1> = BiCGStab::with_diag_precon(fields::domain.num_cells(), solver_info);

const DDT: str = std::env_default("solver.pressure.schemes.ddt", "euler-second");
const DDT_CORR: str = std::env_default("solver.pressure.schemes.ddt_corr", "euler-second");
const CONVECTION: str = std::env_default("solver.pressure.schemes.convection", "linear");

// ---------------------------------------------------------------------------
// Public API
// ---------------------------------------------------------------------------

/// Assembles the orthogonal (main) stencil of the pressure equation.
/// Must be called before build_non_orthogonal.
fn build_orthogonal() {
    discretize_orthogonal();
}

/// Adds the non-orthogonal cross-diffusion correction and reduces to the final
/// target_matrix ready for solve_pressure.
fn build_non_orthogonal() {
    discretize_non_orthogonal();
    reduce();
}

/// Solves the assembled pressure system and refreshes pressure boundary buffers.
fn solve_pressure() {
    comptime {
        PreconAction::<_, _, _, NFACES, DIM, _>::new(solver, target_matrix.intern())
    }.dispatch();
    gpu::synchronize();
    let s = solver.solve(fields::domain, target_matrix, comptime { fields::p.field_as_ptr() });
    fields::p.buffer_all::<"least-square", _>(fields::domain);
}

/// Updates the face flux phi using the solved pressure correction.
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

/// SIMPLE velocity correction:
///   v = h_by_a - a_inv * grad(p)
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

/// Refreshes the explicit pressure time-derivative buffer  -psi_lns * d_t p.
fn rebuild_time_buffer() {
    comptime {
        time::TimeDifferenceAction::<_, DDT, _, _, _>::explicit(
            fields::domain,
            fields::dp_dt.as_device_ptr(),
            delta_t.into(),
            consts::neg_psi_lns.into(),   // -psi_lns  (thermal-corrected compressibility)
            fields::p.as_device_ptr(),
            dpdt.as_device_ptr(),
        )
    }.dispatch();
    gpu::synchronize();
}

// ---------------------------------------------------------------------------
// Internal implementation
// ---------------------------------------------------------------------------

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
    // Non-orthogonal Laplacian correction, weighted by rho/A (or rho/(A+H1))
    comptime {
        laplace::LaplaceAction::sparse_scale(
            fields::domain,
            fields::p.as_device_ptr(),
            consts::neg_eu.into(),
            Res::<f64>::new(1.0).into(),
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
    // Interpolate rho/A to faces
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
    comptime {
        time::TimeCorrectionAction::<f64, DDT_CORR, 1, _, _>::compressible(
            fields::domain,
            fields::drho_dt.as_device_ptr(),
            fields::du_dt.as_device_ptr(),
            fields::dphi_dt.as_device_ptr(),
            delta_t.into(),
            Res::<f64>::new(1.0).into(),
            flux_corr.intern().buffer().as_device_ptr(),
        )
    }.dispatch();
    gpu::synchronize();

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
                consts::psi_lns.into(),   // thermal-corrected compressibility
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
                consts::psi_lns.into(),
            )
        }.dispatch();
    }
    gpu::synchronize();
}

fn discretize_orthogonal() {
    rebuild_surface_fields();

    // Explicit density time term
    comptime {
        time::TimeDifferenceAction::<_, DDT, _, _, _>::explicit(
            fields::domain,
            fields::drho_dt.as_device_ptr(),
            delta_t.into(),
            Res::<f64>::new(1.0).into(),
            fields::rho.as_device_ptr(),
            explicit_density_time_term.as_device_ptr(),
        )
    }.dispatch();

    // Explicit divergence of the Rhie-Chow flux
    comptime {
        div::DivAction::div_surface(
            fields::domain,
            phi_h_by_a.as_device_ptr(),
            Res::<f64>::new(1.0).into(),
            explicit_div_term.intern().buffer().as_device_ptr(),
        )
    }.dispatch();

    // Implicit divergence term
    comptime {
        div::DivWithFluxAction::<_, CONVECTION, _, _, _>::implicit(
            fields::domain,
            fields::p.as_device_ptr(),
            phid.as_device_ptr(),
            Res::<f64>::new(1.0).into(),
            div_matrix.as_device_ptr(),
        )
    }.dispatch();

    // Implicit density time derivative (compressible correction)
    comptime {
        time::TimeDifferenceAction::<_, DDT, _, _, _>::sparse(
            fields::domain,
            fields::dp_dt.as_device_ptr(),
            delta_t.into(),
            consts::psi_lns.into(),       // thermal-corrected compressibility
            ddt_matrix.as_device_ptr(),
        )
    }.dispatch();
    gpu::synchronize();
}
