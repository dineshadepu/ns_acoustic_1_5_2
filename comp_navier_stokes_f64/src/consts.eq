use std::println;
use std::Res;
use std::ResView;
use std::dimension::Dimensions;
use std::dimension::PhyNum;


let dims: Dimensions<f64> = Dimensions::from_project();

/// Non-dimensionalizes the specified value and unit using the characteristic
/// non-dimensionalization constans specified in the projects configuration
/// TOML.
?comptime fn non_dim(val: f64, unit: str) -> f64 {
    dims.non_dim(PhyNum::<f64>::new(val, unit))
}

/// Re-dimensionalizes the specified value `val` using the unit `unit`.
///
/// # Note
///
/// This function assumes that `val` has been properly non-dimensionalized,
/// for example by [non_dim].
?comptime fn re_dim(val: f64, unit: str) -> PhyNum<f64> {
    dims.re_dim(val, unit)
}


// speed of sound
let c_value: f64 = dims.non_dim(
    std::env_default("consts.c", PhyNum::<f64>::new(1484_f64, "m s^-1")));
let rho_value: f64 = dims.non_dim(
    std::env_default("consts.rho", PhyNum::<f64>::new(998.2_f64, "kg m^-3")));
let f_value: f64 = dims.non_dim(
    std::env_default("consts.f", PhyNum::<f64>::new(1.0, "MHz")));
let amp_factor: f64 = (non_dim(1.0, "kg m^-3") * non_dim(1.0, "m s^-1") * non_dim(1.0, "m s^-1")) / non_dim(1.0, "Pa");

/// Compressibility
let psi_value: f64 = dims.eu() / (c_value * c_value);
let psi: Res<f64> = Res::new(psi_value);
/// Compressibility but with a negative sign
let neg_psi: Res<f64> = Res::new(-dims.eu() / (c_value * c_value));

/// Shear viscosity.
/// Sign is negative, since all terms that use the shear viscosity have a negative
/// sign on it.
let nu_shear: Res<f64> = Res::new(-dims.non_dim(
    std::env_default("consts.nu_shear", PhyNum::<f64>::new(1.002_f64, "mPa s"))));
/// Bulk viscosity.
/// Sign is negative, since all terms that use the bulk viscosity have a negative
/// sign on it.
let nu_bulk: Res<f64> = Res::new(-dims.non_dim(
    std::env_default("consts.nu_bulk", PhyNum::<f64>::new(2.04_f64, "mPa s"))));
/// Speed of sound
let c: Res<f64> = Res::new(c_value);
/// Normal density
let rho0: Res<f64> = Res::new(rho_value);
/// Normal pressure
let p0: Res<f64> = Res::new(dims.non_dim(
    std::env_default("consts.p", PhyNum::<f64>::new(0.0_f64, "Pa"))));
/// Euler number (based on non-dimensionalization constants)
let eu: Res<f64> = Res::new(dims.eu());
let neg_eu: Res<f64> = Res::new(-dims.eu());

