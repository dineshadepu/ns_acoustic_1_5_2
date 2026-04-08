//! Primary fields for the linearized Navier-Stokes solver.
//!
//! # Field layout
//!
//! The solver uses the same set of primary fields for both phases of the simulation:
//!
//! | Field | Symbol       | Phase 1 meaning        | Phase 2 meaning            |
//! |-------|--------------|------------------------|----------------------------|
//! | u     | v_1 / v_2^s  | first-order velocity   | steady second-order velocity |
//! | p     | p_1 / p_2^s  | first-order pressure   | steady second-order pressure |
//! | rho   | rho_1/rho_2^s| first-order density    | steady second-order density  |
//!
//! At the start of Phase 2, all primary fields are reset to zero and the solver
//! then converges to the steady second-order (acoustic streaming) solution driven
//! by the body force f and mass source q computed in source_terms.eq.
//!
//! # Past buffers
//!
//! du_dt, dp_dt, drho_dt and dphi_dt store the two most recent generations of
//! each primary field for use in the second-order time-derivative schemes.
//! dphi_dt stores the surface flux history for the compressible pressure correction.

use std::field::Field;
use std::field::BoundaryField;
use std::field::BoundaryCondition;
use std::field::SurfaceField;
use std::field::Past;
use std::field::PushGenerationAction;
use std::field::BoundaryBufferAction;

use std::gpu;
use std::math::SVector;

use comp_lns::cc;
use comp_lns::DIM;
use comp_lns::NFACES;
use comp_lns::consts;

use std::domain::Domain;

/// The fluid domain loaded from the project configuration.
let domain: Domain<f64, NFACES, DIM> = Domain::first(cc);

// ---------------------------------------------------------------------------
// Primary fields  (shared by both Phase 1 and Phase 2)
// ---------------------------------------------------------------------------

/// Velocity field.  During Phase 1 this holds v_1(x,t); during Phase 2 it
/// holds the steady streaming velocity v_2^s(x,t).
let u: BoundaryField<_, DIM, _> = BoundaryField::zeros(domain);

/// Pressure field.  During Phase 1: p_1(x,t); during Phase 2: p_2^s(x,t).
let p: BoundaryField<_, 1, _> = BoundaryField::zeros(domain);

/// Density field.  During Phase 1: rho_1(x,t); during Phase 2: rho_2^s(x,t).
let rho: BoundaryField<_, 1, _> = BoundaryField::zeros(domain);

/// Rhie-Chow corrected numerical mass flux through cell faces.
/// Used in the SIMPLE pressure-velocity coupling algorithm.
let phi: SurfaceField<_, 1, 1> = SurfaceField::new(domain);

// ---------------------------------------------------------------------------
// Past buffers  (two generations for Euler-second time schemes)
// ---------------------------------------------------------------------------

let num_generations = 2;

/// Velocity history buffer  (d_t v stencil).
let du_dt: Past<BoundaryField<_, DIM, _>> = Past::zeros(domain, num_generations);

/// Pressure history buffer  (d_t p stencil).
let dp_dt: Past<BoundaryField<_, 1, _>> = Past::zeros(domain, num_generations);

/// Density history buffer  (d_t rho stencil).
let drho_dt: Past<BoundaryField<_, 1, _>> = Past::zeros(domain, num_generations);

/// Face-flux history buffer  (d_t phi stencil).
let dphi_dt: Past<SurfaceField<f64, 1, 1>> = Past::zeros(domain.num_faces(), num_generations);

// ---------------------------------------------------------------------------
// Initialisation
// ---------------------------------------------------------------------------

/// Pushes the current field generation into the time-derivative past buffers.
/// Call once at the end of every time step.
fn push_generation() {
    du_dt.push_boundary_field(u);
    dp_dt.push_boundary_field(p);
    drho_dt.push_boundary_field(rho);
    dphi_dt.push_surface_field(phi);
}

/// Resets all primary fields to zero.
/// Called at the transition from Phase 1 to Phase 2 so the second-order solver
/// starts from a quiescent state driven only by the frozen sources q and f.
fn reset_fields() {
    comptime { u.intern().field() }.fill(SVector::<f64, DIM>::zeros());
    comptime { p.intern().field() }.fill(SVector::<f64, 1>::zeros());
    comptime { rho.intern().field() }.fill(SVector::<f64, 1>::zeros());
}

/// Associates boundary conditions from the project config and initialises all
/// field buffers and past-buffer generations.
fn init() {
    // Associate boundary conditions from AcoDyn.toml
    u.associate_boundaries(domain, "velocity", "m s^-1");
    p.associate_boundaries(domain, "pressure", "Pa");
    rho.associate_boundaries(domain, "density", "kg m^-3");

    u.set_boundaries();
    p.set_boundaries();
    rho.set_boundaries();

    // Populate boundary gradient buffers
    u.buffer_all::<"least-square", _>(domain);
    p.buffer_all::<"least-square", _>(domain);
    rho.buffer_all::<"least-square", _>(domain);

    // Set initial interior values: p = p_0, rho = rho_0, u = 0
    let mut pval = SVector::<f64, 1>::zeros();
    pval = pval.index_set(0usize, consts::p0.get());
    comptime { p.intern().field() }.fill(pval);

    let mut rhoval = SVector::<f64, 1>::zeros();
    rhoval = rhoval.index_set(0usize, consts::rho_value);
    comptime { rho.intern().field() }.fill(rhoval);

    // Seed all past buffer generations with the initial field values
    let mut gen = 0usize;
    loop {
        if gen > num_generations { break; }
        du_dt.push_boundary_field(u);
        dp_dt.push_boundary_field(p);
        drho_dt.push_boundary_field(rho);
        dphi_dt.push_surface_field(phi);
        gen += 1;
    }
}
