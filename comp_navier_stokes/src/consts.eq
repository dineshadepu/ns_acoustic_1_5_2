use std::println;
use std::Res;
use std::ResView;
use std::dimension::Dimensions;
use std::dimension::PhyNum;

use comp_navier_stokes::FP;


let dims: Dimensions<FP> = Dimensions::from_project();

/// Non-dimensionalizes the specified value and unit using the characteristic
/// non-dimensionalization constans specified in the projects configuration
/// TOML.
?comptime fn non_dim(val: FP, unit: str) -> FP {
    dims.non_dim(PhyNum::<FP>::new(val, unit))
}

/// Re-dimensionalizes the specified value `val` using the unit `unit`.
///
/// # Note
///
/// This function assumes that `val` has been properly non-dimensionalized,
/// for example by [non_dim].
?comptime fn re_dim(val: FP, unit: str) -> PhyNum<FP> {
    dims.re_dim(val, unit)
}


// speed of sound
let c_value: FP = dims.non_dim(
    std::env_default("consts.c", PhyNum::<FP>::new(1484.0, "m s^-1")));
let rho_value: FP = dims.non_dim(
    std::env_default("consts.rho", PhyNum::<FP>::new(998.2, "kg m^-3")));
let f_value: FP = dims.non_dim(
    std::env_default("consts.f", PhyNum::<FP>::new(1.0, "MHz")));

/// Compressibility
let psi: Res<FP> = Res::new(dims.eu() / (c_value * c_value));
/// Compressibility but with a negative sign
let neg_psi: Res<FP> = Res::new(-dims.eu() / (c_value * c_value));

/// Shear viscosity.
/// Sign is negative, since all terms that use the shear viscosity have a negative
/// sign on it.
let nu_shear: Res<FP> = Res::new(-dims.non_dim(
    std::env_default("consts.nu_shear", PhyNum::<FP>::new(1.002, "mPa s"))));
/// Bulk viscosity.
/// Sign is negative, since all terms that use the bulk viscosity have a negative
/// sign on it.
let nu_bulk: Res<FP> = Res::new(-dims.non_dim(
    std::env_default("consts.nu_bulk", PhyNum::<FP>::new(2.04, "mPa s"))));
/// Speed of sound
let c: Res<FP> = Res::new(c_value);
/// Normal density
let rho0: Res<FP> = Res::new(rho_value);
/// Normal pressure
let p0: Res<FP> = Res::new(dims.non_dim(
    std::env_default("consts.p", PhyNum::<FP>::new(0.0, "Pa"))));
/// Euler number (based on non-dimensionalization constants)
let eu: Res<FP> = Res::new(dims.eu());
let neg_eu: Res<FP> = Res::new(-dims.eu());

