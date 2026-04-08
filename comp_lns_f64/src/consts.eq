//! Physical constants and dimensionless groups for the linearized Navier-Stokes solver.
//!
//! # Non-dimensionalization
//!
//! All quantities are non-dimensionalized using the reference scales defined in AcoDyn.toml:
//!
//!   [dimensions]
//!   velocity  = v_ref     (e.g. 1 mm/s)
//!   pressure  = p_ref     (e.g. 100 kPa)
//!   density   = rho_ref   (e.g. 998.2 kg/m^3)
//!   length    = l_ref     (e.g. 1 um)
//!
//! Derived time scale:  t_ref = l_ref / v_ref
//! Euler number:        eu    = p_ref / (rho_ref * v_ref^2)
//!
//! # Dimensionless groups appearing in the equations
//!
//! ## Wave number squared  k^2
//!
//!   k^2 = (omega * l_ref / c_f)^2
//!
//! where omega = 2*pi*f is the angular frequency and c_f is the speed of sound.
//! In non-dimensional variables (omega_nd = omega * t_ref = omega * l_ref / v_ref,
//! c_nd = c_f / v_ref):
//!
//!   k^2 = (omega_nd / c_nd)^2 = (2*pi * f_nd / c_nd)^2
//!
//! k^2 enters the continuity equation as the pre-factor on the density time derivative:
//!
//!   k^2 * d_t rho_1 = -div(v_1)
//!
//! ## Roshko number  Ro
//!
//!   Ro = rho_0 * omega * l_ref^2 / mu_s
//!
//! Its inverse Ro^-1 = mu_s / (rho_0 * omega * l_ref^2) sets the strength of viscous
//! diffusion relative to acoustic inertia.  In non-dimensional variables:
//!
//!   Ro^-1 = (mu_s_nd / rho0_nd) / omega_nd  =  nu_s_nd / omega_nd
//!
//! where nu_s_nd = mu_s_nd / rho0_nd is the non-dim kinematic shear viscosity.
//!
//! ## Beta  beta
//!
//!   beta = 1/3 + mu_b / mu_s
//!
//! where mu_b is the dynamic bulk viscosity.  The combined coefficient Ro^-1 * beta
//! multiplies the grad(div(v)) term in the momentum equation.
//!
//! ## Thermal parameter  R_T
//!
//!   R_T = alpha^2 * T_0 * c_f^2 / c_p
//!
//! where alpha is the isobaric thermal expansion coefficient, T_0 the background
//! temperature and c_p the isobaric heat capacity.  It modifies the equation of state:
//!
//!   p_1 = rho_1 / (1 + R_T)
//!
//! For most liquids R_T << 1 and it defaults to 0.

use std::println;
use std::Res;
use std::ResView;
use std::dimension::Dimensions;
use std::dimension::PhyNum;


let dims: Dimensions<f64> = Dimensions::from_project();

/// Non-dimensionalizes the specified value and unit using the project's reference scales.
?comptime fn non_dim(val: f64, unit: str) -> f64 {
    dims.non_dim(PhyNum::<f64>::new(val, unit))
}

/// Re-dimensionalizes the specified value using the unit string.
?comptime fn re_dim(val: f64, unit: str) -> PhyNum<f64> {
    dims.re_dim(val, unit)
}

// ---------------------------------------------------------------------------
// Basic physical parameters
// ---------------------------------------------------------------------------

/// Speed of sound c_f  [non-dim].
let c_value: f64 = dims.non_dim(
    std::env_default("consts.c", PhyNum::<f64>::new(1484_f64, "m s^-1")));

/// Unperturbed mass density rho_0  [non-dim].
let rho_value: f64 = dims.non_dim(
    std::env_default("consts.rho", PhyNum::<f64>::new(998.2_f64, "kg m^-3")));

/// Sound frequency f  [non-dim].
let f_value: f64 = dims.non_dim(
    std::env_default("consts.f", PhyNum::<f64>::new(1.0, "MHz")));

/// Amplitude conversion factor: [kg/m^3 * (m/s)^2] / [Pa] in non-dim units.
/// Used when converting pressure amplitude to velocity amplitude.
let amp_factor: f64 = (non_dim(1.0, "kg m^-3") * non_dim(1.0, "m s^-1") * non_dim(1.0, "m s^-1")) / non_dim(1.0, "Pa");

// ---------------------------------------------------------------------------
// Euler number and compressibility
// ---------------------------------------------------------------------------

/// Euler number eu = p_ref / (rho_ref * v_ref^2)  [non-dim].
let eu: Res<f64> = Res::new(dims.eu());
let neg_eu: Res<f64> = Res::new(-dims.eu());

/// Isentropic compressibility  psi = eu / c^2  [non-dim].
/// Enters the equation of state:  rho = rho_0 + psi * p
let psi_value: f64 = dims.eu() / (c_value * c_value);
let psi: Res<f64> = Res::new(psi_value);
let neg_psi: Res<f64> = Res::new(-psi_value);

// ---------------------------------------------------------------------------
// Viscosities (stored with negative sign for use in the momentum equation,
// where all diffusion terms appear on the right-hand side with a + sign but
// are added to the left-hand matrix as negative coefficients)
// ---------------------------------------------------------------------------

/// Dynamic shear viscosity mu_s  [non-dim, negative sign].
let nu_shear_value: f64 = dims.non_dim(
    std::env_default("consts.nu_shear", PhyNum::<f64>::new(1.002_f64, "mPa s")));
let nu_shear: Res<f64> = Res::new(-nu_shear_value);

/// Dynamic bulk viscosity mu_b  [non-dim, negative sign].
let nu_bulk_value: f64 = dims.non_dim(
    std::env_default("consts.nu_bulk", PhyNum::<f64>::new(2.04_f64, "mPa s")));
let nu_bulk: Res<f64> = Res::new(-nu_bulk_value);

// ---------------------------------------------------------------------------
// Reference field values
// ---------------------------------------------------------------------------

/// Resting speed of sound  c  [non-dim].
let c: Res<f64> = Res::new(c_value);

/// Unperturbed density  rho_0  [non-dim].
let rho0: Res<f64> = Res::new(rho_value);

/// Unperturbed pressure  p_0  [non-dim].
let p0: Res<f64> = Res::new(dims.non_dim(
    std::env_default("consts.p", PhyNum::<f64>::new(0.0_f64, "Pa"))));

// ---------------------------------------------------------------------------
// Linearized NS dimensionless groups
// ---------------------------------------------------------------------------

let pi: f64 = 3.14159265358979_f64;

/// Dimensionless angular frequency  omega_nd = 2*pi*f_nd.
let omega_nd: f64 = 2.0 * pi * f_value;

/// Wave number squared  k^2 = (omega_nd / c_nd)^2  [non-dim].
///
/// Appears in the continuity equation as:
///   k^2 * d_t rho_1 = -div(v_1)
///
/// and correspondingly in the second-order continuity equation:
///   k^2 * d_t rho_2 = -div(v_2) + q
let k_sq_value: f64 = (omega_nd / c_value) * (omega_nd / c_value);
let k_sq: Res<f64> = Res::new(k_sq_value);

/// 1 / k^2  [non-dim].
/// Used to scale the divergence term before adding to the density source vector.
let inv_k_sq: Res<f64> = Res::new(1.0 / k_sq_value);

/// Inverse Roshko number  Ro^-1 = nu_s_nd / omega_nd  [non-dim].
///
/// Appears in the momentum equation as the coefficient of the Laplacian:
///   d_t v_1 = -grad(p_1) + Ro^-1 * (laplacian(v_1) + beta * grad(div(v_1)))
///
/// Stored with a negative sign because LaplaceAction adds the term as -coeff*laplacian(v)
/// to the left-hand side, so a negative coeff yields a positive contribution to the
/// right-hand side.
let ro_inv_value: f64 = (nu_shear_value / rho_value) / omega_nd;
let ro_inv: Res<f64> = Res::new(-ro_inv_value);

/// Beta factor  beta = 1/3 + mu_b/mu_s  [non-dim, dimensionless].
///
/// Weights the grad(div(v)) term relative to the Laplacian term.
/// For a Stokes fluid with bulk viscosity zero: beta = 1/3.
/// For water at 1 MHz: mu_b/mu_s ~ 2, so beta ~ 2.33.
let beta_value: f64 = 1.0 / 3.0 + nu_bulk_value / nu_shear_value;

/// Ro^-1 * beta  [non-dim, negative sign].
/// Pre-computed product for the grad(div(v)) term coefficient.
let ro_inv_beta: Res<f64> = Res::new(-ro_inv_value * beta_value);

/// Thermal parameter  R_T = alpha^2 * T_0 * c_f^2 / c_p  [dimensionless].
///
/// Modifies the linearized equation of state:
///   p_1 = rho_1 / (1 + R_T)
///
/// For most liquids R_T << 1 (e.g. water at 25 C: R_T ~ 0.01).
/// Defaults to 0, which recovers the purely isentropic approximation.
let R_T_value: f64 = std::env_default("consts.R_T", 0.0_f64);

/// Modified compressibility that incorporates the thermal correction:
///   psi_lns = eu / (c^2 * (1 + R_T))
///
/// This replaces psi in the linearized state equation so that
///   rho = rho_0 + psi_lns * p   <==>   p = rho_1 / (1 + R_T)
let psi_lns_value: f64 = dims.eu() / (c_value * c_value * (1.0 + R_T_value));
let psi_lns: Res<f64> = Res::new(psi_lns_value);
let neg_psi_lns: Res<f64> = Res::new(-psi_lns_value);
