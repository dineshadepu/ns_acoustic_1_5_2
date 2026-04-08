//! This module is used to store the primary fields of the compressible navier-stokes solver.
//! These fields include the pressure, velocity and density fields, as well as their time derivative buffers and
//! a numerical flux which is used in Rhie- & Chow correction.
use std::field::Field;
use std::field::BoundaryField;
use std::field::BoundaryCondition;
use std::field::SurfaceField;
use std::field::Past;
use std::field::PushGenerationAction;
use std::field::BoundaryBufferAction;

use std::gpu;
use std::math::SVector;

use comp_navier_stokes::cc;
use comp_navier_stokes::DIM;
use comp_navier_stokes::NFACES;
use comp_navier_stokes::consts;

use std::domain::Domain;

/// The fluid domain for the compressible naviers stokes solver.
/// It is loaded from the project configuration.
/// Since the compressible navier stokes solver only really considers a single fluid domain, only the first domain
/// from the AcoDyn.toml configuration is actually loaded.
/// Thus, no name has to be specified for the mesh, which makes configuring the config easier as there are fewer
/// magic constants.
let domain: Domain<f64, NFACES, DIM> = Domain::first(cc);

/// This field contains the velocity field of the fluid.
/// The field is composed as a `BoundaryField`, meaning, that the field as boundary conditions.
/// It is also noteworthy that the dimensionality of the field is provided as a compiletime constant to the data type
/// of the field.
/// The dimensionality of the velocity field is equal to the number of spatial dimensions in the fluid domain, which
/// is imported from the root of the solver, where the configuration file is read.
let u: BoundaryField<_, DIM, _> = BoundaryField::zeros(domain);

/// The pressure field is defined in a similar fashion as the velocity field `u`.
/// The main difference is, that the pressure field is a scalar field, instead of a vector field.
/// Thus, the number of spatial dimension in the boundary field is hardcoded to `1`.
let p: BoundaryField<_, 1, _> = BoundaryField::zeros(domain);
/// Since the density of the fluid in a compressible fluid without consideration of thermodynamic properties is closely
/// related to the pressure in the system, we define the density analogously to the pressure field.
let rho: BoundaryField<_, 1, _> = BoundaryField::zeros(domain);

/// The field `phi` is the numerical flux that is closely related to the physical mass flux in the system.
/// It is defined over every unique cell surface in the fluid domain and plays an important role in Rhie- & Chow-like
/// correction terms to prevent chequerboard-oscillations in numerical fluid flows based on the SIMPLEC method.
let phi: SurfaceField<_, 1, 1> = SurfaceField::new(domain);

// -------------------  Past Buffers  ----------------------
let num_generations = 2; // number of generations saved in the time derivative buffers
let du_dt: Past<BoundaryField<_, DIM, _>> = Past::zeros(domain, num_generations);
let dp_dt: Past<BoundaryField<_, 1, _>> = Past::zeros(domain, num_generations);
let drho_dt: Past<BoundaryField<_, 1, _>> = Past::zeros(domain, num_generations);
let dphi_dt: Past<SurfaceField<f64, 1, 1>> = Past::zeros(domain.num_faces(), num_generations);
// ---------------------------------------------------------


/// Pushes the current generation of fields to their time-derivative buffers.
/// This function should be called at the end of each time-step to ensure that the temporal derivative terms stay
/// correct.
fn push_generation() {
    du_dt.push_boundary_field(u);
    dp_dt.push_boundary_field(p);
    drho_dt.push_boundary_field(rho);
    dphi_dt.push_surface_field(phi);
}

/// Sets the initial conditions of the field
fn set_initial_conditions() {
    let p_amp: f64 = consts::dims.non_dim(std::env("consts.p_amp"));
    let rho0: f64 = consts::dims.non_dim(std::env("consts.rho"));
    let c: f64 = consts::c_value;
    let u_amp: f64 = (p_amp / (rho0 * c)) * consts::amp_factor;
    let pi: f64 = 3.14159265;
    let f: f64 = consts::dims.non_dim(std::env("consts.f"));

    let domain_length = std::env("consts.domain_length");
    let mut cell_id: usize = 0;
    loop {
        if cell_id >= comptime { domain.num_cells() } {
            break;
        }
        let pos = domain.get_cell_center(cell_id);
        let d = pos.index(0) * (f / c) + domain_length; // assume that x = 0 is the interface between the domain and the dampen layer
        let tmp = -f64::sin(2.0 * pi * d);
        let p_value = tmp * p_amp;
        let u_value = tmp * u_amp;
        let rho_value = consts::psi.get() * p_value + consts::rho_value;

        // write values to field
        let mut vel = SVector::<f64, DIM>::zeros();
        vel = vel.index_set(0, u_value);
        comptime { u.intern().field() }.set(cell_id, [vel]);
        comptime { p.intern().field() }.set(cell_id, [SVector::new(p_value)]);
        comptime { rho.intern().field() }.set(cell_id, [SVector::new(rho_value)]);
        
        cell_id += 1;
    }
}

/// Inits the fields
fn init() {
    // set_initial_conditions();
    // associate boundary conditions for physical fields
    u.associate_boundaries(domain, "velocity", "m s^-1");
    p.associate_boundaries(domain, "pressure", "Pa");
    rho.associate_boundaries(domain, "density", "kg m^-3");

    // set boundaries from previously associated boundary config
    u.set_boundaries();
    p.set_boundaries();
    rho.set_boundaries();

    // update boundary buffers
    u.buffer_all::<"least-square", _>(domain);
    p.buffer_all::<"least-square", _>(domain);
    rho.buffer_all::<"least-square", _>(domain);

    // set initial values for physical fields
    let mut pval = SVector::<f64, 1>::zeros();
    pval = pval.index_set(0usize, consts::p0.get());
    comptime { p.intern().field() }.fill(pval);

    let mut rhoval = SVector::<f64, 1>::zeros();
    rhoval = rhoval.index_set(0usize, consts::rho0.get());
    comptime { rho.intern().field() }.fill(rhoval);

    // init past buffers with copies of the current fields
    let mut gen = 0usize;
    loop {
        if gen > num_generations {
            break;
        }
        du_dt.push_boundary_field(u);
        dp_dt.push_boundary_field(p);
        drho_dt.push_boundary_field(rho);
        dphi_dt.push_surface_field(phi);
        gen += 1;
    }
}
