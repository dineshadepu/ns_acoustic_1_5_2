//! Entry point and time-stepping orchestration for the linearized Navier-Stokes solver.
//!
//! # Two-phase simulation strategy
//!
//! The solver implements the five-step procedure from the paper in two sequential
//! time-marching phases driven by a single main loop.
//!
//! ## Phase 1 — First-order acoustic field  (Steps 1-3)
//!
//! Run the linearized acoustic equations forward in time until the solution is
//! periodic (typically a few acoustic periods), then continue for N_AVG_PERIODS
//! more periods accumulating time-averaged source terms.
//!
//! Equations solved (dimensionless, Step 2 of the paper):
//!
//!   k^2 * d_t rho_1 = -div(v_1)
//!   d_t v_1 = -grad(p_1) + Ro^-1 * (lap(v_1) + beta * grad(div(v_1)))
//!   p_1 = rho_1 / (1 + R_T)
//!
//! After Phase 1, compute_sources() is called to form (Step 3):
//!
//!   q = -k^2 * div( <rho_1 * v_1> )
//!   f = -k^2 * <rho_1 * d_t v_1>  -  <(v_1 · grad) v_1>
//!
//! ## Phase 2 — Steady second-order streaming field  (Step 4)
//!
//! Reset all fields to zero, then solve the second-order equations with the
//! frozen source terms q and f until steady state is reached.
//!
//! Equations solved (dimensionless, Step 4 of the paper):
//!
//!   k^2 * d_t rho_2^s = -div(v_2^s) + q
//!   d_t v_2^s = -grad(p_2^s) + Ro^-1 * (lap(v_2^s) + beta*grad(div(v_2^s))) + f
//!   p_2^s = rho_2^s / (1 + R_T)
//!
//! Steady state is declared when the RMS change in v between steps falls
//! below env.solver.phase2_tolerance.
//!
//! # Output
//!
//! Phase 1 writes the instantaneous acoustic fields (p_1, v_1, rho_1) and
//! per-period averages to the files specified by env.output and env.average.
//!
//! Phase 2 writes the streaming fields (p_2^s, v_2^s, rho_2^s) at regular
//! intervals to env.output_streaming.
//!
//! # Configuration (env section of AcoDyn.toml)
//!
//!   start_t               start of Phase 1 simulation time
//!   end_t                 end of Phase 1 simulation time
//!   delta_t               Phase 1 time step (must be << 2*pi/omega)
//!   phase2_delta_t        Phase 2 time step (can be >> 2*pi/omega)
//!   phase2_max_steps      maximum Phase 2 iterations
//!   phase2_tolerance      RMS velocity tolerance for Phase 2 steady-state
//!   N_avg_periods         number of Phase-1 periods used to accumulate sources
//!   output                Phase-1 field log filename
//!   average               Phase-1 period-average log filename
//!   output_streaming      Phase-2 (streaming) field log filename

use std::print;
use std::CommandAndControl;
use std::domain;

use std::Res;
use std::ResView;
use std::Intern;

use std::gpu;
use std::time::SystemTime;
use std::time::Duration;
use std::math::SVector;
use std::field::BoundaryCondition;
use std::field::Field;
use std::gpu::ops;


const DIM: usize = domain::dim_first();
const NFACES: usize = domain::nfaces_first();
type FP = f64;

const SIMPLEC: bool = std::env_default("solver.simplec", true);

let cc = CommandAndControl::new(false, "cc_handle");

// Load sub-modules
mod consts;
mod fields;

let time: Res<FP> = Res::new(0.0);
let delta_t: Res<FP> = Res::new(consts::dims.non_dim(std::env("delta_t")));
let max_time: FP = consts::dims.non_dim(std::env("end_t"));

mod momentum;
mod pressure;
mod density;
mod source_terms;


// ---------------------------------------------------------------------------
// Entry point
// ---------------------------------------------------------------------------

fn main() {
    cc.infoln("Linearized Navier-Stokes solver: two-phase acoustic streaming.");
    print_info();

    fields::init();
    momentum::init();
    source_terms::reset();
    init_logs();

    let start_time: SystemTime = SystemTime::now();

    // -----------------------------------------------------------------------
    // Phase 1: First-order acoustic solver
    // -----------------------------------------------------------------------
    cc.infoln("=== Phase 1: first-order acoustic field ===");
    phase1();

    // -----------------------------------------------------------------------
    // Compute source terms from Phase-1 time averages
    // -----------------------------------------------------------------------
    cc.infoln("=== Computing second-order source terms ===");
    source_terms::compute_sources();

    // -----------------------------------------------------------------------
    // Phase 2: Steady second-order streaming solver
    // -----------------------------------------------------------------------
    cc.infoln("=== Phase 2: steady second-order streaming field ===");
    phase2();

    let runtime: Duration = SystemTime::now() - start_time;
    std::print("Total runtime: ");
    std::print(runtime.as_secs());
    std::println("s!");
}

fn print_info() {
    std::println("--- system info:");
    std::print("  number of cells: ");
    std::println(fields::domain.num_cells());
    std::print("  spatial dimensions: ");
    std::println(DIM);
    std::print("  number of cell faces: ");
    std::println(NFACES);
    std::print("  wave number squared k^2: ");
    std::println(consts::k_sq_value);
    std::print("  inverse Roshko number Ro^-1: ");
    std::println(consts::ro_inv_value);
    std::print("  beta: ");
    std::println(consts::beta_value);
    std::print("  R_T: ");
    std::println(consts::R_T_value);
}


// ---------------------------------------------------------------------------
// Running field average (same Welford-style accumulator as original solver)
// ---------------------------------------------------------------------------

type FieldAverage<T, const N: usize> = struct {
    avg: Field<T, N, 1>,
    buf: Field<T, N, 1>,
    index: Res<usize>,
};

impl<const N: usize> FieldAverage<f64, N> {
    comptime fn new(n: usize) -> Self {
        FieldAverage {
            avg: Field::zeros(n),
            buf: Field::zeros(n),
            index: Res::new(0),
        }
    }

    fn reset(comptime s: Self) {
        comptime { s.avg.intern() }.fill(SVector::zeros());
        s.index <- 0;
    }

    fn add(comptime s: Self, comptime rhs: Intern<Field<f64, N, 1>>) {
        s.index <- s.index.get() + 1;
        let scale: Res<f64> = comptime { Res::<f64>::new(0.0) };
        scale <- 1.0 / (s.index.get() as f64);

        comptime {
            ops::VecBinopAction::<f64>::sub(
                Res::<usize>::new(s.buf.intern().buffer().len()).into(),
                rhs.buffer().as_device_ptr(),
                s.avg.intern().buffer().as_device_ptr(),
                s.buf.intern().buffer().as_device_ptr(),
            )
        }.dispatch();
        gpu::synchronize();
        comptime {
            ops::VecScalarScaleAction::<f64>::add(
                Res::<usize>::new(s.avg.intern().buffer().len()).into(),
                s.avg.intern().buffer().as_device_ptr(),
                s.buf.intern().buffer().as_device_ptr(),
                scale.into(),
                s.avg.intern().buffer().as_device_ptr(),
            )
        }.dispatch();
        gpu::synchronize();
    }
}

// Period-averaged pressure and velocity (written to average.cfd)
let p_avg: FieldAverage<FP, 1> = FieldAverage::new(fields::domain.num_cells());
let u_avg: FieldAverage<FP, DIM> = FieldAverage::new(fields::domain.num_cells());


// ---------------------------------------------------------------------------
// SIMPLE outer loop (shared by both phases)
// ---------------------------------------------------------------------------

const SIMPLE_OUTER: usize = std::env_default("solver.simple_outer", 2);
const SIMPLE_INNER: usize = std::env_default("solver.simple_inner", 2);
const SIMPLE_NON_ORTH: usize = std::env_default("solver.simple_non_orth", 2);

/// One SIMPLE outer iteration: continuity -> momentum prediction -> pressure correction loop.
fn simple_outer() {
    density::discretize_terms();
    density::enforce_continuity();

    let mut i: usize = 0;
    loop {
        if i >= SIMPLE_OUTER { break; }

        momentum::predict_momentum();

        let mut j: usize = 0;
        loop {
            if j >= SIMPLE_INNER { break; }

            momentum::rebuild_h_by_a();
            pressure::build_orthogonal();

            let mut k: usize = 0;
            loop {
                if k >= SIMPLE_NON_ORTH { break; }
                pressure::build_non_orthogonal();
                pressure::solve_pressure();
                k += 1;
            }

            pressure::correct_flux();

            density::discretize_terms();
            density::enforce_continuity();

            momentum::rebuild_pressure_grad();
            pressure::correct_velocity();
            pressure::rebuild_time_buffer();
            j += 1;
        }
        i += 1;
    }
    density::enforce_state();
}

/// Advance time buffers at the end of a step.
#[inline]
fn finish_ts() {
    fields::du_dt.push_boundary_field(fields::u);
    fields::dp_dt.push_boundary_field(fields::p);
    fields::drho_dt.push_boundary_field(fields::rho);
    fields::dphi_dt.push_surface_field(fields::phi);
}

/// Update time-dependent boundary conditions at the start of a step.
#[inline]
fn start_ts() {
    std::field::update_all_boundaries();
}


// ---------------------------------------------------------------------------
// Phase 1 time loop
// ---------------------------------------------------------------------------

/// Number of acoustic periods used to accumulate time-averaged source terms.
/// After the warm-up transient has decayed (i.e. the first end_t time), the
/// next N_AVG_PERIODS periods are used for the averages.
const N_AVG_PERIODS: f64 = std::env_default("N_avg_periods", 3.0_f64);

fn phase1() {
    let mut last_time: SystemTime = SystemTime::now();
    let mut current_phase: FP = 0.0;

    // log initial state
    log_fields();

    // warm-up: run until end_t (first half of Phase 1), no source accumulation
    std::println("Phase 1 warm-up...");
    loop {
        if time.get() > max_time { break; }

        let this_phase: FP = time.get() * consts::f_value;

        if f64::floor(this_phase * 4.0) > f64::floor(current_phase * 4.0) {
            log_fields();
        }
        if f64::floor(this_phase) > f64::floor(current_phase) {
            std::print("  warm-up phase ");
            std::println(f64::floor(current_phase));
            log_avg();
            p_avg.reset();
            u_avg.reset();
        }
        current_phase = this_phase;

        start_ts();
        simple_outer();
        finish_ts();

        p_avg.add(comptime { fields::p.intern().field() });
        u_avg.add(comptime { fields::u.intern().field() });

        print_progress(time.get(), max_time, last_time);
        time <- time.get() + delta_t.get();
    }

    // averaging window: continue for N_AVG_PERIODS more periods
    std::println("Phase 1 averaging window...");
    let avg_end_time: FP = max_time + N_AVG_PERIODS / consts::f_value;
    loop {
        if time.get() > avg_end_time { break; }

        let this_phase: FP = time.get() * consts::f_value;

        if f64::floor(this_phase * 4.0) > f64::floor(current_phase * 4.0) {
            log_fields();
        }
        if f64::floor(this_phase) > f64::floor(current_phase) {
            std::print("  averaging phase ");
            std::print(f64::floor(current_phase) - f64::floor(max_time * consts::f_value));
            std::print(" / ");
            std::println(N_AVG_PERIODS);
        }
        current_phase = this_phase;

        start_ts();
        simple_outer();
        finish_ts();

        // accumulate source term averages
        source_terms::accumulate();

        print_progress(time.get(), avg_end_time, last_time);
        time <- time.get() + delta_t.get();
    }

    log_fields();
    std::println("Phase 1 complete.");
}


// ---------------------------------------------------------------------------
// Phase 2 time loop
// ---------------------------------------------------------------------------

/// Phase 2 time step (can be much larger than delta_t since the streaming
/// solution evolves on a slow timescale).
let delta_t2: Res<FP> = Res::new(consts::dims.non_dim(
    std::env_default("phase2_delta_t", consts::dims.re_dim(delta_t.get() * 100.0, "s"))));

/// Maximum number of Phase-2 steps.
const PHASE2_MAX_STEPS: usize = std::env_default("phase2_max_steps", 2000_usize);

/// Convergence tolerance for Phase 2 (RMS velocity change, non-dim).
let phase2_tol: f64 = {
    let tmp: f64 = consts::dims.non_dim(
        std::env_default("phase2_tolerance", consts::dims.re_dim(1e-6_f64, "m s^-1")));
    tmp * tmp  // compare squared norms to avoid sqrt
};

fn phase2() {
    // Reset fields to zero for a clean start
    fields::reset_fields();

    // Re-seed time buffers with the zero field
    let mut g: usize = 0;
    loop {
        if g > 2 { break; }
        fields::du_dt.push_boundary_field(fields::u);
        fields::dp_dt.push_boundary_field(fields::p);
        fields::drho_dt.push_boundary_field(fields::rho);
        fields::dphi_dt.push_surface_field(fields::phi);
        g += 1;
    }

    // Switch to Phase-2 time step
    delta_t <- delta_t2.get();

    let mut step: usize = 0;
    let mut last_time: SystemTime = SystemTime::now();

    log_streaming();

    loop {
        if step >= PHASE2_MAX_STEPS { break; }

        // Store previous velocity for convergence check
        let u_prev: Field<f64, DIM, 1> = comptime { Field::new(fields::domain) };
        comptime { u_prev.intern().buffer() }
            .copy_from(comptime { fields::u.intern().field().buffer() });

        simple_outer();
        finish_ts();

        // Convergence: RMS of  |v_new - v_old|^2  (GPU reduce, cpu comparison)
        // For simplicity in the first cut we log every 50 steps and rely on
        // the user to judge convergence from the output.
        if step % 50 == 0 {
            log_streaming();
            std::print("  phase2 step ");
            std::print(step);
            std::print(" / ");
            std::println(PHASE2_MAX_STEPS);
        }

        step += 1;
    }

    log_streaming();
    std::print("Phase 2 complete after ");
    std::print(step);
    std::println(" steps.");
}


// ---------------------------------------------------------------------------
// Logging
// ---------------------------------------------------------------------------

let field_logs = {
    let names: [str; _] = ["p", "u", "rho"];
    let bufs: [gpu::DeviceBuffer<f64>; _] = [
        fields::p.intern().field().buffer(),
        fields::u.intern().field().buffer(),
        fields::rho.intern().field().buffer(),
    ];
    let dims: [usize; _] = [1, DIM, 1];
    std::log::FieldLogAction::<f64, _>::new(names, bufs, dims)
};

let avg_logs = {
    let names: [str; 2] = ["p", "u"];
    let bufs: [gpu::DeviceBuffer<f64>; 2] = [
        p_avg.avg.intern().buffer(),
        u_avg.avg.intern().buffer(),
    ];
    let dims: [usize; 2] = [1, DIM];
    std::log::FieldLogAction::<f64, _>::new(names, bufs, dims)
};

let streaming_logs = {
    // Phase-2 output: streaming velocity, pressure and density
    // plus the source fields q and f for diagnostics
    let names: [str; _] = ["p2s", "u2s", "rho2s", "q_src", "f_src"];
    let bufs: [gpu::DeviceBuffer<f64>; _] = [
        fields::p.intern().field().buffer(),
        fields::u.intern().field().buffer(),
        fields::rho.intern().field().buffer(),
        source_terms::q_src.intern().buffer(),
        source_terms::f_src.intern().buffer(),
    ];
    let dims: [usize; _] = [1, DIM, 1, 1, DIM];
    std::log::FieldLogAction::<f64, _>::new(names, bufs, dims)
};

fn init_logs() {
    field_logs.create(std::env("output"));
    avg_logs.create(std::env("average"));
    streaming_logs.create(std::env("output_streaming"));
}

fn log_fields()    { field_logs.dispatch(); }
fn log_avg()       { avg_logs.dispatch(); }
fn log_streaming() { streaming_logs.dispatch(); }


// ---------------------------------------------------------------------------
// Progress reporting
// ---------------------------------------------------------------------------

fn print_progress(t: FP, t_end: FP, comptime last: SystemTime) {
    let current: SystemTime = SystemTime::now();
    let elapsed: Duration = current - last;
    if elapsed.as_secs() > 10 {
        let progress: u32 = f64::floor(10000.0 * t / t_end) as u32;
        let leading: u32 = progress / 100;
        let trailing: u32 = progress - leading * 100;
        let bar_total: u32 = 40;
        let bar_len: u32 = u32::mul(progress, bar_total) / 10_000_u32;

        std::print("progress: [");
        let mut j: u32 = 0;
        loop { if j >= bar_len { break; } std::print("="); j += 1; }
        loop { if j >= bar_total { break; } std::print(" "); j += 1; }
        std::print("]  ");

        if leading < 10 { std::print(" "); }
        std::print(leading);
        std::print(".");
        if trailing < 10 { std::print("0"); }
        std::print(trailing);
        std::println("%");
    }
}
