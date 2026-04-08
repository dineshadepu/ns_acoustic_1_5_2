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

use comp_navier_stokes::pressure;
use comp_navier_stokes::DIM;
use comp_navier_stokes::NFACES;
use comp_navier_stokes::SIMPLEC;
use comp_navier_stokes::fields;
use comp_navier_stokes::consts;
use comp_navier_stokes::delta_t;

/// The field $A^-1 H$ is a purely numerical field which is required in the context of the SIMPLE algorithm. 
let h_by_a: BoundaryField<_, DIM, _> = BoundaryField::zeros(fields::domain);
let by_a: BoundaryField<_, 1, _> = BoundaryField::zeros(fields::domain);
let by_at: BoundaryField<_, 1, _> = BoundaryField::zeros(fields::domain);
let a_inv: Field<_, 1, 1> = Field::new(fields::domain);

// auxiliary matrices
let mat0: EllMatrix<f64, NFACES, DIM> = EllMatrix::new(fields::domain.num_cells());
let mat1: EllMatrix<f64, NFACES, DIM> = EllMatrix::new(fields::domain.num_cells());
let mat2: EllMatrix<f64, 0, DIM> = EllMatrix::new(fields::domain.num_cells());

// auxiliary fields
let pressure_src: Field<_, 1, DIM> = Field::new(fields::domain);
let shear_src: Field<_, DIM, 1> = Field::new(fields::domain);
let bulk_src: Field<_, DIM, 1> = Field::new(fields::domain);

let bulk_term = ExplicitBoundaryField::new(fields::domain);

// reduce buffers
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


let solver_info = SolverInfo::new(
    std::env_default("solver.momentum.max_iters", 50_usize),
    {
        let tmp: f64 = consts::dims.non_dim(std::env_default::<PhyNum>("solver.momentum.tolerance", PhyNum::new(1.0, "nm s^-1")));
        tmp * tmp
    },
    std::env_default("solver.momentum.stab", 1e-7_f64),
);
let solver: BiCGStab<f64, DiagPrecon<f64, DIM>, DIM> = BiCGStab::with_diag_precon(fields::domain.num_cells(), solver_info);


const GRADIENT: str = std::env_default("solver.momentum.schemes.gradient", "least-square");
const DDT: str = std::env_default("solver.momentum.schemes.ddt", "euler-second");
const CONVECTON: str = std::env_default("solver.momentum.schemes.convection", "linear");



/// Init momentum solver
fn init() {
    by_a.buffer_all::<"least-square", _>(fields::domain);
    by_at.buffer_all::<"least-square", _>(fields::domain);
    // associate boundary conditions to fields with boundary conditions
    h_by_a.associate_boundaries(fields::domain, "velocity", "m s^-1");
    h_by_a.set_boundaries();
    h_by_a.buffer_all::<"least-square", _>(fields::domain);
}

/// Returns the matrix to which the result from the discretization of the momentum equation (Navier-Stokes equation)
/// is written to.
/// Usually, this is also the matrix that is solved for the solution of the momentum prediction.
fn target_matrix() -> EllMatrix<f64, NFACES, DIM> {
    mat0
}

/// Returns a device pointer to the source vector field from the disretized equation system.
///
/// # Disclaimer
///
/// The source terms returned by this function call **do not** include the pressure gradient
/// term, which is needed for correctly solving the equation system.
/// The reason for this is that the source terms **without** the pressure gradient are needed
/// for the discretization of the pressure equation, as well as updating the momentum prediction.
fn device_source_terms() -> gpu::DevicePointer<Field<f64, DIM, 1>> {
    mat1.as_device_ptr().source_terms()
}

/// Returns the source field of the linear equation system.
///
/// # Disclaimer
///
/// Like [device_source_terms] this function returns the source terms **without** the pressure
/// term.
/// To get the fully assembled source terms, use [target_matrix] instead.
fn source_terms() -> std::Intern<Field<f64, DIM, 1>> {
    mat1.intern().source_terms()
}

/// Inverts the main diagonal of the fully discretized Navier-Stokes equation component wise and writes the results
/// into the `dst` buffer.
fn invert_a(comptime dst: gpu::DevicePointer<Field<f64, 1, 1>>) {
    comptime { EllMatrixAction::by_a(
        fields::domain,
        mat0.as_device_ptr(),
        dst,
    )}.dispatch()
}

/// Returns the inverted, flux_consistent diagonal of the matrix of coefficients $(A + H_1)^-1$.
fn invert_at(comptime dst: gpu::DevicePointer<Field<f64, 1, 1>>) {
    comptime { EllMatrixAction::by_at(
        fields::domain,
        mat0.as_device_ptr(),
        dst,
    )}.dispatch()
}

/// Returns the cell flux values derived from the off-diagonal matrix coefficients and the
/// updated velocity vector.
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

/// Rebuilds the auxiliary field $A^-1 H(u)$ based on the values of the discretized momentum equation.
///
/// # Prerequisits
///
/// This function assumes that the boundaries of the velocity field match the cell-center contents of
/// the field.
/// The caller must make sure that this condition is met whenever the velocity field is updated.
///
/// # Updates
///
/// This function updates the secondary fields
///
/// - h_by_a
/// - pressure::phi_h_by_a
fn rebuild_h_by_a() {
    h_scaled(comptime { h_by_a.as_device_ptr().field() }, comptime { a_inv.as_device_ptr() });
    h_by_a.buffer_all::<"least-square", _>(fields::domain);
    populate_phi_h_by_a(pressure::phi_h_by_a);
}

/// Rebuilds the pressure gradient buffer for the momentum equation discretization.
/// The pressure gradient is buffered separately in the momentum equation, since it is important for velocity
/// correction in the SIMPLE and SIMPLEC solvers.
/// This method should be called **before** discretizing the momentum equation or **before** calling the velocity
/// correction mechanism, whenever the pressure field `fields::p` has been updated.
fn rebuild_pressure_grad() {
    comptime { gradient::GradientAction::<_, GRADIENT, _, _, _>::explicit_vol(
        fields::domain,
        fields::p.as_device_ptr(),
        consts::eu.into(),
        pressure_src.as_device_ptr(),
    ) }.dispatch();
}

/// Prepares all terms for discretization
fn prepare_terms() {
    // prepare bulk term
    // comptime {
    //     div::BoundaryDivAction::div_boundary(
    //         fields::domain,
    //         fields::u.as_device_ptr(),
    //         bulk_term.as_device_ptr().boundary_values(),
    //     )
    // }.dispatch();
    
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

fn discretize_terms() {
    // discretize ddt term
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

    // discretize convection term
    comptime {
        div::DivWithFluxAction::<_, "upwind", _, _, _>::implicit(
            fields::domain,
            fields::u.as_device_ptr(),
            fields::phi.as_device_ptr(),
            Res::<f64>::new(1.0).into(),
            mat0.as_device_ptr(),
        )
    }.dispatch();

    // discretize diffusion term
    comptime {
        laplace::LaplaceAction::sparse(
            fields::domain,
            fields::u.as_device_ptr(),
            consts::nu_shear.into(),
            lambda.into(),
            mat1.as_device_ptr(),
        )
    }.dispatch();

    // discretize shear term
    comptime {
        momentum::MomentumAction::shear(
            fields::domain,
            fields::u.as_device_ptr(),
            consts::nu_shear.into(),
            shear_src.as_device_ptr(),
        )
    }.dispatch();

    // discretize bulk term
    comptime {
        momentum::MomentumAction::bulk(
            fields::domain,
            bulk_term.as_device_ptr(),
            consts::nu_bulk.into(),
            bulk_src.as_device_ptr(),
        )
    }.dispatch();
    gpu::synchronize();
}

fn reduce_terms() {
    // reduce source terms from all discretized matrices, execpt for the pressure gradient
    comptime {
        let len: Res<u32> = Res::new(mat0.intern().source_terms().buffer().len() as u32);
        gpu::ReduceAction::<f64>::reduce_buffer(
            len.into(),
            mat0.intern().source_terms().buffer().as_device_ptr(),
            reduce_sources_buffer,
        )
    }.dispatch();
    gpu::synchronize();
    // copy source terms without pressure term to source term buffer of mat1
    comptime { mat1.intern().source_terms().buffer() }
        .copy_from(comptime { mat0.intern().source_terms().buffer() });
    // add pressure gradient to source terms of mat0
    comptime {
        let len: Res<u32> = Res::new(mat0.intern().source_terms().buffer().len() as u32);
        gpu::ReduceAction::reduce_buffer(
            len.into(),
            mat0.intern().source_terms().buffer().as_device_ptr(),
            reduce_final_buffer,
        )
    }.dispatch();

    // reduce off-diagonal terms from all sparse matrices
    comptime {
        let len: Res<u32> = Res::new(mat0.intern().terms().len() as u32);
        gpu::ReduceAction::reduce_buffer(
            len.into(),
            mat0.intern().terms().as_device_ptr(),
            reduce_terms_buffer,
        )
    }.dispatch();
    // reduce diagonal terms
    comptime {
        let len: Res<u32> = Res::new(mat0.intern().diag().len() as u32);
        gpu::ReduceAction::reduce_buffer(
            len.into(),
            mat0.intern().diag().as_device_ptr(),
            reduce_diags_buffer,
        )
    }.dispatch();
    gpu::synchronize();
}

/// Solves the discretized momentum equation and writes back the predicted velocity values to the velocity field
/// `fields::u`.
/// Since this method relies on the fact that the discretized version of the system that resides in `mat0` is an
/// accurate and up-to-date version of the fluid system, the caller must make sure that the system has been
/// discretized correctly before calling this function.
fn solve() {
    comptime {
        PreconAction::<_, _, _, NFACES, DIM, _>::new(solver, mat0.intern())
    }.dispatch();
    gpu::synchronize();
    let s = solver.solve(fields::domain, mat0, comptime { fields::u.field_as_ptr() });

    // print("solved momentum predictor equation with ");
    // print(s.iterations());
    // print(" iterations and a total residual of ");
    // println(s.err());

    fields::u.buffer_all::<"least-square", _>(fields::domain);
}

/// Performes the entire momentum prediction based on the current state of the velocity, pressure
/// and density fields.
///
/// # Updates
///
/// This function will update the following primary fields:
///
/// - fields::u (velocity field)
///
/// This function will update the following secondary fields:
///
/// - a_inv
/// - by_a
/// - by_at
/// - source_terms
///
/// Other internal fields (all of which are defined within this module) are also updated, but these
/// fields are to be treated as temporary buffers and should not the touched by external functions.
fn predict_momentum() {
    prepare_terms();
    discretize_terms();
    reduce_terms();
    comp_navier_stokes::momentum_forcing();

    // built auxilary matrix $A^-1$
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
    // update buffers for boundary fields by_a & by_at
    comptime { BoundaryBufferAction::<_, "least-square", _, _, _>::reset_status_flag(fields::domain, by_a.as_ref()) }.dispatch();
    comptime { BoundaryBufferAction::<_, "least-square", _, _, _>::boundary_value(fields::domain, by_a.as_ref()) }.dispatch();
    if SIMPLEC {
        comptime { BoundaryBufferAction::<_, "least-square", _, _, _>::reset_status_flag(fields::domain, by_at.as_ref()) }.dispatch();
        comptime { BoundaryBufferAction::<_, "least-square", _, _, _>::boundary_value(fields::domain, by_at.as_ref()) }.dispatch();
    }

    solve();
}


/// Populates the $A^-1 H(u)$ approximation for the conserved flux based on the discretized momentum equation
/// and the current velocity and pressure fields.
/// The output of this function is essential for the discretization of the pressure-Poisson equation in the
/// SIMPLE algorithm. 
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


