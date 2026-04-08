//! Continuity equation and linearized equation of state.
//!
//! # First-order continuity  (Phase 1)
//!
//!   k^2 * d_t rho_1 = -div(v_1)                                   (1)
//!
//! # Second-order continuity  (Phase 2)
//!
//!   k^2 * d_t rho_2^s = -div(v_2^s) + q                          (2)
//!
//! where the mass source density q = -k^2 * div(<rho_1 * v_1>) is
//! a time-independent body source computed from the Phase-1 solution.
//! q is stored in source_terms::q_src and is zero during Phase 1.
//!
//! # Equation of state
//!
//!   p = rho_1 / (1 + R_T)   <==>   rho = rho_0 + psi_lns * p     (3)
//!
//! This is the linearized thermodynamic equation of state with the
//! thermal correction factor (1 + R_T).  For R_T = 0 it reduces to
//! the isentropic relation  p = c^2 * rho'.
//!
//! # Discretization
//!
//! Equation (1)/(2) is discretized by an implicit first-order Euler scheme
//! in time and the divergence is evaluated from the Rhie-Chow corrected face
//! flux phi.  The linear system to be solved is trivially diagonal:
//!
//!   (k^2 / dt) * rho_new = (k^2 / dt) * rho_old - div(phi) + q
//!
//! The factor k^2 is absorbed by passing inv_k_sq as the scale for the
//! divergence term rather than scaling the diagonal — this keeps the matrix
//! entries O(1) and avoids ill-conditioning.
//!
//! In practice the code discretizes the un-scaled equation using coefficient
//! 1.0 for the time term, then scales the divergence (and source q) by
//! 1/k^2 before adding them to the source vector.  The net result is the
//! same as equation (1)/(2) above.

use std::field::Field;
use std::field::SurfaceField;
use std::field::BoundaryField;
use std::Res;
use std::ResView;
use std::print;
use std::println;
use std::schemes::gradient;
use std::schemes::difference;
use std::schemes::div;
use std::schemes::time;
use std::schemes::laplace;
use std::schemes::pressure;
use std::schemes::compressible;
use std::math::SVector;
use std::solve::EllMatrix;
use std::solve::EllMatrixAction;
use std::solve::BiCGStab;
use std::solve::SolverInfo;
use std::solve::BiCGStabSolver;
use std::solve::DiagPrecon;
use std::solve::MatrixSol;
use std::solve::PreconAction;
use std::domain::Domain;
use std::dimension::Dimensions;
use std::dimension::PhyNum;
use std::gpu;
use std::gpu::ops;

use comp_lns::consts;
use comp_lns::fields;
use comp_lns::source_terms;
use comp_lns::DIM;
use comp_lns::NFACES;
use comp_lns::delta_t;


/// Diagonal linear system for the implicit density update.
/// Coefficient layout: ddt_mat.diag = k^2/dt  (one entry per cell)
///                     ddt_mat.source_terms = k^2/dt * rho_old - (1/k^2)*div(phi) + q_src
let ddt_mat: EllMatrix<f64, 0, 1> = EllMatrix::new(fields::domain.num_cells());


/// Solves the density continuity equation and writes back rho.
///
/// Solves the diagonal system built by [discretize_terms]:
///
///   diag * rho = source_terms   =>   rho = source_terms / diag
///
/// After solving, boundary buffers are refreshed so the updated rho is
/// available to all neighbouring modules.
fn enforce_continuity() {
    comptime {
        ops::VecBinopAction::uniary_div(
            Res::new(ddt_mat.intern().diag().len()).into(),
            ddt_mat.intern().source_terms().buffer().as_device_ptr(),
            ddt_mat.intern().diag().as_device_ptr(),
            fields::rho.intern().field().buffer().as_device_ptr(),
        )
    }.dispatch();
    gpu::synchronize();
    fields::rho.buffer_all::<"least-square", _>(fields::domain);
}


/// Updates the density via the linearized equation of state:
///
///   rho = rho_0 + psi_lns * p
///
/// where  psi_lns = eu / (c^2 * (1 + R_T)).
///
/// This enforces equation (3) after the pressure field has been updated by
/// the SIMPLE pressure solver.  Using the equation of state as a correction
/// step (rather than solving continuity directly) is the standard approach
/// for compressible SIMPLE solvers.
fn enforce_state() {
    comptime {
        compressible::StateEqnAction::new(
            Res::new(fields::rho.intern().field().buffer().len()).into(),
            consts::rho0.into(),
            fields::p.intern().field().buffer().as_device_ptr(),
            consts::psi_lns.into(),
            fields::rho.intern().field().buffer().as_device_ptr(),
        )
    }.dispatch();
    gpu::synchronize();
}


/// Builds the continuity equation system from the current field state.
///
/// Discretizes both terms of equation (1)/(2):
///
///   k^2 * d_t rho = -div(phi) + q_src
///
/// Step 1 — Time derivative (implicit, coefficient = 1.0 -> effective k^2 after
///           scaling):
///
///   (1/dt) * rho_new  = (1/dt) * rho_old          (time stencil)
///
/// Step 2 — Divergence of the face flux, scaled by 1/k^2:
///
///   source += -(1/k^2) * div(phi)
///
///   The 1/k^2 factor converts the raw divergence div(phi) into the quantity
///   that appears on the right-hand side of the density equation after
///   division by k^2.
///
/// Step 3 — Mass source term q from Phase-1 averages, scaled by 1/k^2:
///
///   source += (1/k^2) * q_src
///
///   During Phase 1, source_terms::q_src is identically zero, so this step
///   has no effect.
fn discretize_terms() {
    // -----------------------------------------------------------------------
    // Step 1: implicit time derivative  d_t rho  ~  (rho - rho_old) / dt
    // -----------------------------------------------------------------------
    comptime {
        time::TimeDifferenceAction::<_, "euler-second", _, _, _>::sparse(
            fields::domain,
            fields::drho_dt.as_device_ptr(),
            delta_t.into(),
            Res::<f64>::new(1.0).into(),   // coefficient = 1 (k^2 absorbed by 1/k^2 on div)
            ddt_mat.as_device_ptr(),
        )
    }.dispatch();

    // -----------------------------------------------------------------------
    // Step 2: divergence of face flux, scaled by 1/k^2
    // -----------------------------------------------------------------------
    let div_buf = comptime { Field::<f64, 1, 1>::new(fields::domain) };
    comptime {
        div::DivAction::div_surface(
            fields::domain,
            fields::phi.as_device_ptr(),
            consts::inv_k_sq.into(),       // scale by 1/k^2
            div_buf.intern().buffer().as_device_ptr(),
        )
    }.dispatch();
    gpu::synchronize();

    // Accumulate divergence into source terms
    comptime {
        ops::VecBinopAction::add(
            Res::new(div_buf.intern().buffer().len()).into(),
            div_buf.intern().buffer().as_device_ptr(),
            ddt_mat.intern().source_terms().buffer().as_device_ptr(),
            ddt_mat.intern().source_terms().buffer().as_device_ptr(),
        )
    }.dispatch();
    gpu::synchronize();

    // -----------------------------------------------------------------------
    // Step 3: mass source term q  (zero during Phase 1, active during Phase 2)
    //
    //   source += (1/k^2) * q_src
    //
    // q_src is already stored pre-scaled by 1/k^2 in source_terms::compute_sources(),
    // so we add it directly here.
    // -----------------------------------------------------------------------
    comptime {
        ops::VecBinopAction::add(
            Res::new(source_terms::q_src.intern().buffer().len()).into(),
            source_terms::q_src.intern().buffer().as_device_ptr(),
            ddt_mat.intern().source_terms().buffer().as_device_ptr(),
            ddt_mat.intern().source_terms().buffer().as_device_ptr(),
        )
    }.dispatch();
    gpu::synchronize();
}
