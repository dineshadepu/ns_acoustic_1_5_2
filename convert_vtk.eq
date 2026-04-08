//! [script]
//! authors = ["Adrian Paskert"]
//! version = "0.1.0"
//! acodyn_version = "0.2.4"
//! license = "MIT"
//! description = "Converts the default file outputs from the incompressible Stokes solver into the .VTK file format"
//!
//! [dependencies]
//! acodyn = { version="0.2.4" }

use std::Res;
use std::ResView;
use std::field::Field;
use std::field::BoundaryCondition;
use std::CommandAndControl;
use std::domain::Domain;
use std::dimension::Dimensions;
use std::dimension::PhyNum;
use std::info;
use std::debug;
use std::math::SVector;
use std::log::FieldLoader;
use std::vtk::VtkBuilder;

use std::gpu;
use std::gpu::ops;
use std::time::SystemTime;
use std::time::Duration;


type FP = f64;

const SAVE_PATH: str = std::env("output");
const CONVERT_PATH: str = std::env("script.output");
const DIM: usize = std::domain::dim_first();
const NFACES: usize = std::domain::nfaces_first();

let cc = CommandAndControl::new(std::env("interactive"), "cc_handle");
let dims = Dimensions::from_project();
let domain: Domain<FP, NFACES, DIM> = Domain::first(cc);

let pressure: Field<_, 1, 1> = Field::new(domain);
let velocity: Field<_, DIM, 1> = Field::new(domain);
let rho: Field<_, 1, 1> = Field::new(domain);
let elongation_strain_stress: Field<_, DIM, 1> = Field::new(domain);

/// # About this script
///
/// This script can be used to convert the file-format outputed by AcoDyn into
/// the more common .VTK file format.
/// Since this format can be interpreted by tools like [paraview](https://www.paraview.org/)
/// this script is very useful in practice.
///
/// # Running this script
///
/// To run this script on your AcoDyn installation, simply enter
/// ``acodyn script convert_vtk.eq``
/// in the project folder of the project which output you want to convert.
///
/// # Compatibility
///
/// This script is compatible with any solver that outputs a standard pressure
/// and velocity field.
/// In this case, _standard_ means that the pressure field must be a scalar field
/// and the velocity field must be a vector field were each element has exactly
/// as many components as the fluid domain has spatial dimensions.
///
/// In the official AcoDyn catalogue this includes the solvers:
///
/// - stokes
/// - incomp_stokes
/// - ddt_stokes
///
/// Making this script work with other solvers is basically a matter of adjusting
/// the order in which the save-file field components are read.
/// The official solvers do all come with a version of this script that should work
/// for them out of the box.
/// Please refer to the documentation of the solver for more information about
/// how to convert the output of the solver to other formats.
fn main() {
    // load fields from solver
    let loader = comptime { FieldLoader::<FP>::new() };
    loader.open(SAVE_PATH);
    
    let writer = comptime { VtkBuilder::<FP, DIM>::new(CONVERT_PATH) };
        // .insert_geometry(comptime { domain.intern() });
    // starting to read time-steps...
    loop {
        std::info("reading timestep...");
        if !loader.read(comptime { pressure.intern() }) {
            // std::info("Failed to read pressure from file!");
            break;
        }
        if !loader.read(comptime { velocity.intern() }) {
            std::info("Failed to read velocity from file!");
            break;
        }
        if !loader.read(comptime { rho.intern() }) {
            std::info("Failed to read density from file!");
            break;
        }
        if !loader.read(comptime { elongation_strain_stress.intern() }) {
            std::info("Failedto read elongation strain stress from field!");
            break;
        }
        
        re_dim_fields();
        // writing data back to VTK file
        writer
            .insert_geometry(comptime { domain.intern() })
            .insert_field_data(comptime { pressure.intern() }, "pressure")
            .insert_velocity_data(comptime { velocity.intern() }, "velocity")
            .insert_field_data(comptime { rho.intern() }, "rho")
            .insert_velocity_data(comptime { elongation_strain_stress.intern() }, "elongation-strain-stress")
            // .insert_field_data(comptime { m.intern() }, "m")
            .flush_timestep();
    }
    std::info(" °^° done!");
}

/// Is used to re-dimensionalize field data
fn re_dim_fields() {
    let meter = comptime { Res::<FP>::new(1.0 / dims.non_dim(PhyNum::new(1.0, "m s^-1"))) };
    let pascal = comptime { Res::<FP>::new(1.0 / dims.non_dim(PhyNum::new(1.0, "Pa"))) };
    let strain = comptime { Res::<FP>::new(1.0 / (dims.non_dim(PhyNum::new(1.0, "m^-1")) * dims.non_dim(PhyNum::new(1.0, "m s^-1")))) };

    
    // gpu-accelerated re-dimensionalization (lol)
    // comptime { pressure.intern() }.scalar_scale(comptime { pascal.into() });
    // comptime { velocity.intern() }.scalar_scale(comptime { meter.into() });

    comptime {
        std::gpu::ops::VecScalarAction::mul(
            Res::new(pressure.intern().buffer().len() as u32).into(),
            pressure.intern().buffer().as_device_ptr(),
            pascal.into(),
            pressure.intern().buffer().as_device_ptr(),
        )
    }.dispatch();
    comptime {
        std::gpu::ops::VecScalarAction::mul(
            Res::new(velocity.intern().buffer().len() as u32).into(),
            velocity.intern().buffer().as_device_ptr(),
            meter.into(),
            velocity.intern().buffer().as_device_ptr(),
        )
    }.dispatch();
    comptime {
        std::gpu::ops::VecScalarAction::mul(
            Res::new(elongation_strain_stress.intern().buffer().len() as u32).into(),
            elongation_strain_stress.intern().buffer().as_device_ptr(),
            strain.into(),
            elongation_strain_stress.intern().buffer().as_device_ptr(),
        )
    }.dispatch();

    gpu::synchronize();
}
