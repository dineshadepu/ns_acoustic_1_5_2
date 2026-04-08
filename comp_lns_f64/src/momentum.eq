//! Linearized momentum equation (velocity predictor) for both solver phases.
//!
//! # First-order momentum  (Phase 1)
//!
//!   d_t v_1 = -grad(p_1) + Ro^-1 * (laplacian(v_1) + beta * grad(div(v_1)))   (1)
//!
//! # Second-order momentum  (Phase 2)
//!
//!   d_t v_2^s = -grad(p_2^s)
//!             + Ro^-1 * (laplacian(v_2^s) + beta * grad(div(v_2^s)))
//!             + f                                                               (2)
//!
//! where the body force density f = -k^2 * <rho_1 * d_t v_1> - <(v_1·grad)v_1>
//! is a time-independent field computed from the Phase-1 solution.
//! f is stored in source_terms::f_src and is zero during Phase 1.
//!
//! # Key difference from the full Navier-Stokes solver
//!
//! The convection term  div(rho * v x v)  that appears in the full NS equations
//! is O(epsilon^2) and is therefore absent from both the first-order and
//! second-order linearized equations.  Removing it also removes the associated
//! DivWithFluxAction from the discretization.
//!
//! # Discretization
//!
//! The time derivative is treated implicitly (Euler-second scheme).
//! The Laplacian and grad(div) terms are also treated implicitly via a sparse
//! EllMatrix (mat1) so that they contribute both off-diagonal terms and a
//! diagonal stiffness that improves solver convergence.
//!
//! The pressure gradient is discretized explicitly and treated as a source
//! term in the SIMPLE algorithm:
//!
//!   mat0 * v = source_from_laplacian_and_time + pressure_gradient + f_src
//!
//! The SIMPLE velocity correction then enforces pressure-velocity coupling:
//!
//!   v_corrected = h_by_a - a_inv * grad(p)
//!
//! where h_by_a = A^-1 * H(v) is the off-diagonal influence field.

use std::field::Field;
use std::field::SurfaceField;
use std::field::BoundaryField;
use std::field::Past;
use std::field::ExplicitBoundaryField;
use std::field::BoundaryBufferAction;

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
use std::schemes::momentum;

use comp_lns::pressure;
use comp_lns::DIM;
use comp_lns::NFACES;
use comp_lns::SIMPLEC;
use comp_lns::fields;
use comp_lns::consts;
use comp_lns::source_terms;
use comp_lns::delta_t;

// ---------------------------------------------------------------------------
// SIMPLE algorithm auxiliary fields
// ---------------------------------------------------------------------------

/// A^-1 * H(v): off-diagonal velocity influence, used by the pressure equation.
let h_by_a: BoundaryField<_, DIM, _> = BoundaryField::zeros(fields::domain);

/// Diagonal inverse  A^-1 for velocity correction  (scalar per cell).
let by_a: BoundaryField<_, 1, _> = BoundaryField::zeros(fields::domain);

/// Consistent flux variant  (A + H1)^-1  for SIMPLEC.
let by_at: BoundaryField<_, 1, _> = BoundaryField::zeros(fields::domain);

/// Pointwise inverse of the main diagonal.
let a_inv: Field<_, 1, 1> = Field::new(fields::domain);

// ---------------------------------------------------------------------------
// Linear equation system matrices
// ---------------------------------------------------------------------------

/// Target matrix:  full assembled momentum system  A * v = rhs.
/// Off-diagonal entries come from the Laplacian; the diagonal includes the
/// time term and the Laplacian contribution.
let mat0: EllMatrix<f64, NFACES, DIM> = EllMatrix::new(fields::domain.num_cells());

/// Source matrix:  assembles all rhs terms except the pressure gradient.
/// Kept separate so pressure::build_orthogonal can access the rhs without
/// the pressure term when computing h_by_a.
let mat1: EllMatrix<f64, NFACES, DIM> = EllMatrix::new(fields::domain.num_cells());

/// Density-scaled time-derivative matrix (euler-second scheme with rho).
let mat2: EllMatrix<f64, 0, DIM> = EllMatrix::new(fields::domain.num_cells());

// ---------------------------------------------------------------------------
// Auxiliary source fields
// ---------------------------------------------------------------------------

/// Explicit pressure gradient  eu * grad(p), written into source terms.
let pressure_src: Field<_, 1, DIM> = Field::new(fields::domain);

/// Explicit shear viscosity source  (off-diagonal grad part of laplacian).
let shear_src: Field<_, DIM, 1> = Field::new(fields::domain);

/// Explicit bulk viscosity source  Ro^-1 * beta * grad(div(v)).
let bulk_src: Field<_, DIM, 1> = Field::new(fields::domain);

/// Explicit divergence of v used to compute the bulk correction.
let bulk_term = ExplicitBoundaryField::new(fields::domain);

// ---------------------------------------------------------------------------
// GPU reduce buffers (sum multiple source contributions on-device)
// ---------------------------------------------------------------------------

let reduce_sources_buffer: gpu::DeviceBuffer<gpu::DevicePointer<f64>> = gpu::DeviceBuffer::reduce_buffer([
    mat1.intern().source_terms().buffer().as_device_ptr(),
    mat2.intern().source_terms().buffer().as_device_ptr(),
    shear_src.intern().buffer().as_device_ptr(),
    bulk_src.intern().buffer().as_device_ptr(),
]);
let reduce_final_buffer: gpu::DeviceBuffer<gpu::DevicePointer<f64>> = gpu::DeviceBuffer::reduce_buffer([
    pressure_src.intern().buffer().as_device_ptr(),
]);
let reduce_terms_buffer: gpu::DeviceBuffer<gpu::DevicePointer<f64>> = gpu::DeviceBuffer::reduce_buffer([
    mat1.intern().terms().as_device_ptr(),
]);
let reduce_diags_buffer: gpu::DeviceBuffer<gpu::DevicePointer<f64>> = gpu::DeviceBuffer::reduce_buffer([
    mat1.intern().diag().as_device_ptr(),
    mat2.intern().diag().as_device_ptr(),
]);

// ---------------------------------------------------------------------------
// Iterative solver
// ---------------------------------------------------------------------------

let solver_info = SolverInfo::new(
    std::env_default("solver.momentum.max_iters", 50_usize),
    {
        let tmp: f64 = consts::dims.non_dim(std::env_default::<PhyNum>("solver.momentum.tolerance", PhyNum::new(1.0, "nm s^-1")));
        tmp * tmp
    },
    std::env_default("solver.momentum.stab", 1e-7_f64),
);
let solver: BiCGStab<f64, DiagPrecon<f64, DIM>, DIM> = BiCGStab::with_diag_precon(fields::domain.num_cells(), solver_info);

// Discretization scheme names (read from solver config with defaults)
const GRADIENT: str = std::env_default("solver.momentum.schemes.gradient", "least-square");
const DDT: str = std::env_default("solver.momentum.schemes.ddt", "euler-second");

// ---------------------------------------------------------------------------
// Initialisation
// ---------------------------------------------------------------------------

/// Initialises SIMPLE auxiliary fields and boundary associations.
fn init() {
    by_a.buffer_all::<"least-square", _>(fields::domain);
    by_at.buffer_all::<"least-square", _>(fields::domain);
    h_by_a.associate_boundaries(fields::domain, "velocity", "m s^-1");
    h_by_a.set_boundaries();
    h_by_a.buffer_all::<"least-square", _>(fields::domain);
}

// ---------------------------------------------------------------------------
// SIMPLE algorithm helpers (unchanged from the compressible NS solver)
// ---------------------------------------------------------------------------

fn target_matrix() -> EllMatrix<f64, NFACES, DIM> { mat0 }

fn device_source_terms() -> gpu::DevicePointer<Field<f64, DIM, 1>> {
    mat1.as_device_ptr().source_terms()
}

fn source_terms_intern() -> std::Intern<Field<f64, DIM, 1>> {
    mat1.intern().source_terms()
}

fn invert_a(comptime dst: gpu::DevicePointer<Field<f64, 1, 1>>) {
    comptime { EllMatrixAction::by_a(fields::domain, mat0.as_device_ptr(), dst) }.dispatch()
}

fn invert_at(comptime dst: gpu::DevicePointer<Field<f64, 1, 1>>) {
    comptime { EllMatrixAction::by_at(fields::domain, mat0.as_device_ptr(), dst) }.dispatch()
}

fn h(comptime dst: gpu::DevicePointer<Field<f64, DIM, 1>>) {
    comptime { EllMatrixAction::h(
        fields::domain,
        mat0.as_device_ptr(),
        dst,
        fields::u.as_device_ptr().field(),
        mat1.as_device_ptr().source_terms(),
    )}.dispatch()
}

fn h_scaled(
    comptime dst: gpu::DevicePointer<Field<f64, DIM, 1>>,
    comptime scaled: gpu::DevicePointer<Field<f64, 1, 1>>,
) {
    comptime { EllMatrixAction::h_scaled(
        fields::domain,
        mat0.as_device_ptr(),
        dst,
        fields::u.as_device_ptr().field(),
        mat1.as_device_ptr().source_terms(),
        scaled,
    )}.dispatch()
}

/// Rebuilds h_by_a and the face flux phi_h_by_a required by the pressure equation.
fn rebuild_h_by_a() {
    h_scaled(comptime { h_by_a.as_device_ptr().field() }, comptime { a_inv.as_device_ptr() });
    h_by_a.buffer_all::<"least-square", _>(fields::domain);
    populate_phi_h_by_a(pressure::phi_h_by_a);
}

/// Rebuilds the explicit pressure gradient source term  eu * grad(p).
fn rebuild_pressure_grad() {
    comptime { gradient::GradientAction::<_, GRADIENT, _, _, _>::explicit_vol(
        fields::domain,
        fields::p.as_device_ptr(),
        consts::eu.into(),
        pressure_src.as_device_ptr(),
    ) }.dispatch();
}

// ---------------------------------------------------------------------------
// Discretization
// ---------------------------------------------------------------------------

/// Pre-computes the bulk divergence  div(v)  needed for the grad(div(v)) term.
fn prepare_terms() {
    comptime {
        div::DivAction::<f64, NFACES, DIM>::div(
            fields::domain,
            fields::u.as_device_ptr(),
            Res::<f64>::new(1.0_f64).into(),
            bulk_term.intern().field().buffer().as_device_ptr(),
        )
    }.dispatch();
    gpu::synchronize();
}

let lambda: Res<f64> = Res::new(std::env_default("solver.momentum.lambda", 1.0_f64));

/// Discretizes all implicit and explicit terms of the linearized momentum equation.
///
/// Terms assembled:
///
/// 1. Time derivative  rho * d_t v  (mat2, density-scaled, implicit):
///
///      mat2.diag  +=  rho / dt
///      mat2.src   +=  rho_old * v_old / dt
///
/// 2. Viscous Laplacian  Ro^-1 * laplacian(v)  (mat1, implicit):
///
///      mat1.off-diag  +=  -Ro^-1 * face_area / face_dist   (diffusion stencil)
///      mat1.src       +=  Ro^-1 * boundary_flux
///
///    Note: consts::ro_inv < 0, matching the sign convention of nu_shear in
///    the original compressible NS solver.
///
/// 3. Viscous shear correction  Ro^-1 * (grad(v) + grad(v)^T) * n  (shear_src, explicit):
///
///    The off-diagonal part of the full viscous stress tensor, stored in shear_src.
///
/// 4. Bulk / compressibility  Ro^-1 * beta * grad(div(v))  (bulk_src, explicit):
///
///    Computed from the pre-computed div(v) stored in bulk_term.
///    Coefficient: consts::ro_inv_beta < 0.
///
/// NO convection term — this is the linearized equation.
///
/// After assembling all terms, the body force f_src is added:
///
/// 5. Body force  f  (source_terms::f_src, explicit):
///
///    During Phase 1 f_src = 0.  During Phase 2 it equals the frozen
///    acoustic streaming body force derived from Phase-1 averages.
fn discretize_terms() {
    // 1. Density-scaled time derivative  rho * d_t v
    comptime {
        time::TimeDifferenceAction::<_, DDT, _, _, _>::sparse_scaled(
            fields::domain,
            fields::du_dt.as_device_ptr(),
            delta_t.into(),
            Res::<f64>::new(1.0).into(),
            fields::rho.as_device_ptr(),
            fields::drho_dt.as_device_ptr(),
            mat2.as_device_ptr(),
        )
    }.dispatch();

    // 2. Viscous Laplacian  Ro^-1 * laplacian(v)
    comptime {
        laplace::LaplaceAction::sparse(
            fields::domain,
            fields::u.as_device_ptr(),
            consts::ro_inv.into(),        // Ro^-1 (negative sign convention)
            lambda.into(),
            mat1.as_device_ptr(),
        )
    }.dispatch();

    // 3. Shear correction  Ro^-1 * grad_T(v) · n
    comptime {
        momentum::MomentumAction::shear(
            fields::domain,
            fields::u.as_device_ptr(),
            consts::ro_inv.into(),
            shear_src.as_device_ptr(),
        )
    }.dispatch();

    // 4. Bulk term  Ro^-1 * beta * grad(div(v))
    comptime {
        momentum::MomentumAction::bulk(
            fields::domain,
            bulk_term.as_device_ptr(),
            consts::ro_inv_beta.into(),   // Ro^-1 * beta (negative sign convention)
            bulk_src.as_device_ptr(),
        )
    }.dispatch();
    gpu::synchronize();

    // 5. Body force  f_src  (zero in Phase 1, streaming force in Phase 2)
    //
    //    f is added to mat1's source terms so it appears in h_by_a
    //    (needed for correct pressure-velocity coupling) AND in mat0
    //    (the final rhs that is actually solved).
    comptime {
        ops::VecBinopAction::<f64>::add(
            Res::new(source_terms::f_src.intern().buffer().len()).into(),
            source_terms::f_src.intern().buffer().as_device_ptr(),
            mat1.intern().source_terms().buffer().as_device_ptr(),
            mat1.intern().source_terms().buffer().as_device_ptr(),
        )
    }.dispatch();
    gpu::synchronize();
}

/// Reduces the per-matrix contributions into the single target system mat0.
fn reduce_terms() {
    // Reduce source terms (without pressure)
    comptime {
        let len: Res<u32> = Res::new(mat0.intern().source_terms().buffer().len() as u32);
        gpu::ReduceAction::<f64>::reduce_buffer(len.into(), mat0.intern().source_terms().buffer().as_device_ptr(), reduce_sources_buffer)
    }.dispatch();
    gpu::synchronize();
    // Copy source-without-pressure to mat1 for h_by_a computation
    comptime { mat1.intern().source_terms().buffer() }
        .copy_from(comptime { mat0.intern().source_terms().buffer() });
    // Add pressure gradient to mat0 source terms
    comptime {
        let len: Res<u32> = Res::new(mat0.intern().source_terms().buffer().len() as u32);
        gpu::ReduceAction::reduce_buffer(len.into(), mat0.intern().source_terms().buffer().as_device_ptr(), reduce_final_buffer)
    }.dispatch();
    // Reduce off-diagonal terms
    comptime {
        let len: Res<u32> = Res::new(mat0.intern().terms().len() as u32);
        gpu::ReduceAction::reduce_buffer(len.into(), mat0.intern().terms().as_device_ptr(), reduce_terms_buffer)
    }.dispatch();
    // Reduce diagonal terms
    comptime {
        let len: Res<u32> = Res::new(mat0.intern().diag().len() as u32);
        gpu::ReduceAction::reduce_buffer(len.into(), mat0.intern().diag().as_device_ptr(), reduce_diags_buffer)
    }.dispatch();
    gpu::synchronize();
}

/// Solves the assembled momentum system and updates the velocity field.
fn solve() {
    comptime {
        PreconAction::<_, _, _, NFACES, DIM, _>::new(solver, mat0.intern())
    }.dispatch();
    gpu::synchronize();
    let s = solver.solve(fields::domain, mat0, comptime { fields::u.field_as_ptr() });
    fields::u.buffer_all::<"least-square", _>(fields::domain);
}

/// Executes the full momentum prediction:
///   prepare -> discretize -> reduce -> solve -> update SIMPLE auxiliary fields.
fn predict_momentum() {
    prepare_terms();
    discretize_terms();
    reduce_terms();

    // Invert the main diagonal for SIMPLE
    comptime {
        ops::VecSingleAction::inv(
            Res::new(mat0.intern().diag().len()).into(),
            mat0.intern().diag().as_device_ptr(),
            a_inv.intern().buffer().as_device_ptr(),
        )
    }.dispatch();
    mat0.by_a(fields::domain, by_a);
    if SIMPLEC {
        mat0.by_at(fields::domain, by_at);
    }
    gpu::synchronize();
    comptime { BoundaryBufferAction::<_, "least-square", _, _, _>::reset_status_flag(fields::domain, by_a.as_ref()) }.dispatch();
    comptime { BoundaryBufferAction::<_, "least-square", _, _, _>::boundary_value(fields::domain, by_a.as_ref()) }.dispatch();
    if SIMPLEC {
        comptime { BoundaryBufferAction::<_, "least-square", _, _, _>::reset_status_flag(fields::domain, by_at.as_ref()) }.dispatch();
        comptime { BoundaryBufferAction::<_, "least-square", _, _, _>::boundary_value(fields::domain, by_at.as_ref()) }.dispatch();
    }

    solve();
}

/// Computes the Rhie-Chow corrected face flux phi_h_by_a for the pressure equation.
fn populate_phi_h_by_a(comptime phi_h_by_a: SurfaceField<f64, 1, 1>) {
    comptime {
        momentum::PhiAction::new(
            fields::domain,
            a_inv.as_device_ptr(),
            fields::u.as_device_ptr(),
            fields::p.as_device_ptr(),
            h_by_a.as_device_ptr(),
            consts::eu.into(),
            phi_h_by_a.as_device_ptr(),
            std::env_default("solver.correct_skewness", true),
        )
    }.dispatch();
    gpu::synchronize();
}
