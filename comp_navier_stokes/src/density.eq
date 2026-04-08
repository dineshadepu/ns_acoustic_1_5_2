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

use comp_navier_stokes::consts;
use comp_navier_stokes::fields;
use comp_navier_stokes::DIM;
use comp_navier_stokes::NFACES;
use comp_navier_stokes::delta_t;
use comp_navier_stokes::FP;


let ddt_mat: EllMatrix<FP, 0, 1> = EllMatrix::new(fields::domain.num_cells());


/// Discretizes the density equation and solves it for the density.
///
/// # Updates
///
/// This function updates the primary fields:
///
/// - rho (density)
///
/// Other than that, only internal buffers are changed.
fn enforce_continuity() {
    discretize_terms();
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



/// Updates the density by calculating the state equation based on the current state of the
/// system.
fn enforce_state() {
    comptime {
        compressible::StateEqnAction::new(
            Res::new(fields::rho.intern().field().buffer().len()).into(),
            consts::rho0.into(),
            fields::p.intern().field().buffer().as_device_ptr(),
            consts::psi.into(),
            fields::rho.intern().field().buffer().as_device_ptr(),
        )
    }.dispatch();
    gpu::synchronize();
}

fn discretize_terms() {
    // discretize time derivative term
    comptime {
        time::TimeDifferenceAction::<_, "euler-second", _, _, _>::sparse(
            fields::domain,
            fields::drho_dt.as_device_ptr(),
            delta_t.into(),
            Res::<FP>::new(1.0).into(),
            ddt_mat.as_device_ptr(),
        )
    }.dispatch();
    // discretize divergence term
    let div_buf = comptime { Field::<FP, 1, 1>::new(fields::domain) };
    comptime {
        div::DivAction::div_surface(
            fields::domain,
            fields::phi.as_device_ptr(),
            Res::<FP>::new(1.0).into(),
            div_buf.intern().buffer().as_device_ptr(),
        )
    }.dispatch();
    gpu::synchronize();

    // add divergence to source terms of matrix
    comptime {
        ops::VecBinopAction::add(
            Res::new(div_buf.intern().buffer().len()).into(),
            div_buf.intern().buffer().as_device_ptr(),
            ddt_mat.intern().source_terms().buffer().as_device_ptr(),
            ddt_mat.intern().source_terms().buffer().as_device_ptr(),
        )
    }.dispatch();
    gpu::synchronize();
}

