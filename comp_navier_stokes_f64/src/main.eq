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


// Load configuration file from disc.
// The config contains important general information about the system and is important in dealing with rapidly changing
// environments, where simple configuration settings may be changed quickly.
const DIM: usize = domain::dim_first();
const NFACES: usize = domain::nfaces_first();
type FP = f64;

const SIMPLEC: bool = std::env_default("solver.simplec", true);

// Load the command and control module.
// This module deals with stuff like logging, and printouts.
let cc = CommandAndControl::new(false, "cc_handle");


// load fields
mod consts;
mod fields;

let time: Res<FP> = Res::new(0.0);
let delta_t: Res<FP> = Res::new(consts::dims.non_dim(std::env("delta_t")));
let max_time: FP = consts::dims.non_dim(std::env("end_t"));

// let phase_shift_mantle: Field<f64, 1, 1> = Field::zeros(fields::domain.count_boundary_faces("mantle"));
// let dampen_strength_mantle: Field<f64, 1, 1> = Field::zeros(fields::domain.count_boundary_faces("mantle"));

mod momentum;
mod pressure;
mod density;
mod suppress;

/// Main entry point.
///
/// The `main` function is a global function that serves as the main entry point into every EDL program.
/// While other definitions are possible, it's function signature is usually void of function parameters and returns
/// the default / empty return type (denoted by no return signifier or `-> ()`).
/// This function will be called by AcoDyn when the underlying digital infrastructure has been loaded and the resources
/// defined in the Fracht are all allocated and ready.
fn main() {
    cc.infoln("From the moment I understood the weakness of my CPU, it disgusted me.");
    cc.infoln("I craved the cold efficiency of the GPU, I aspired to the scalability of the blessed SIMD.");
    cc.infoln("Your kind cling to your SISD as if it will not be outpaced and fail you.");
    cc.infoln("One day, the crude rule that you call Moore's law will wither and you will bag my kind to aid you.");
    cc.infoln("But I am already saved, for the GPU scales better with die size.");
    cc.infoln("And even in death I serve Nvidia.");
    print_info();

    fields::init();
    momentum::init();
    suppress::init();
    suppress::init_boundaries();
    init_logs();

    let start_time: SystemTime = SystemTime::now();
    simple();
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
}

/// Implement logic for creating temporal averages of fields
type FieldAverage<T, const N: usize> = struct {
    avg: Field<T, N, 1>,
    buf: Field<T, N, 1>,
    index: Res<usize>,
};

impl<const N: usize> FieldAverage<f64, N> {
    /// Creates a new field average.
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


/// Create averaging tool for pressure and velocity fields
let p_avg: FieldAverage<FP, 1> = FieldAverage::new(fields::domain.num_cells());
let u_avg: FieldAverage<FP, DIM> = FieldAverage::new(fields::domain.num_cells());


fn simple() {
    let mut last_time: SystemTime = SystemTime::now();
    let mut steps: [usize; 6] = [0, 0, 0, 0, 0, 0];
    let mut i: usize = 0;

    // track phase
    let mut current_phase: FP = 0.0;

    log_fields();
    log_fields();

    std::println("spinning up solver");
    loop {
        if time.get() > max_time {
            break;
        }
        // update phase
        let this_phase: FP = time.get() * consts::f_value;
        // std::println(this_phase);
        if f64::floor(this_phase * 4.0) > f64::floor(current_phase * 4.0) {
            let m = (f64::floor(current_phase * 4.0) - f64::floor(current_phase)) as u32;
            std::print("logging field sample ");
            std::print(f64::floor(current_phase));
            std::print(" + (");
            std::print(m + 1);
            std::print(" / ");
            std::print(4u32);
            std::println(") !");
            // write out logs for averaged fields
            log_fields();
        }

        if f64::floor(this_phase) > f64::floor(current_phase) {
            std::print("finishing phase for averages ");
            std::print(f64::floor(current_phase));
            std::println("!");
            // write out logs for averaged fields
            log_avg();
            p_avg.reset();
            u_avg.reset();
        }
        
        current_phase = this_phase;

        // compute the actual time-step
        start_ts();
        simple_outer();
        finish_ts();

        // add fields to averaged field values
        p_avg.add(comptime { fields::p.intern().field() });
        u_avg.add(comptime { fields::u.intern().field() });

        // write logs
        let current: SystemTime = SystemTime::now();
        let mut duration: Duration = current - last_time;
        if duration.as_secs() > 10 {
            let s = steps[i];
            steps[i] = 0;
            i = (i + 1) % 6;

            // format progress report
            let progress: u32 = f64::floor(10000.0 * time.get() / max_time) as u32;
            let leading: u32 = progress / 100;
            let trailing: u32 = progress - leading * 100;
            
            std::print("progress: ");
            // format progress bar
            let bar_total: u32 = 40;
            let bar_len: u32 = u32::mul(progress, bar_total) / 10_000_u32;

            std::print("[");
            let mut j: u32 = 0;
            loop {
                if j >= bar_len { break; }
                std::print("=");
                j += 1;
            }
            loop {
                if j >= bar_total { break; }
                std::print(" ");
                j += 1;
            }
            std::print("]  ");

            if leading == 0 {
                std::print(" 0");
            } else if leading < 10 {
                std::print(" ");
                std::print(leading);
            } else {
                std::print(leading);
            }
            std::print(".");
            if trailing == 0 {
                std::print("0 ");
            } else if trailing < 10 {
                std::print("0");
                std::print(trailing);
            } else {
                std::print(trailing);
            }            
            
            std::print("%  (");
            std::print(s);
            std::println("# / min.)");
            last_time = current;
        }
        // increase step counter
        let mut c: usize = 0;
        loop {
            if c >= 6 { break; }
            steps[c] += 1;
            c += 1;
        }

        cc.infoln(time.get());
        time <- time.get() + delta_t.get();
    }
    log_fields();
}

const SIMPLE_OUTER: usize = std::env_default("solver.simple_outer", 2);
const SIMPLE_INNER: usize = std::env_default("solver.simple_inner", 2);
const SIMPLE_NON_ORTH: usize = std::env_default("solver.simple_non_orth", 3);

fn simple_outer() {
    // update density
    suppress::calc_reference_solution();

    density::discretize_terms();
    suppress::suppress_density();
    density::enforce_continuity();
    
    let mut i: usize = 0;
    loop {
        if i >= SIMPLE_OUTER { break; }

        // predict momentum
        momentum::predict_momentum();

        let mut j: usize = 0;
        loop {
            if j >= SIMPLE_INNER { break; }
            // enforce pressure equation
            momentum::rebuild_h_by_a();
            pressure::build_orthogonal();

            // non-orthogonal corrector
            let mut k: usize = 0;
            loop {
                if k >= SIMPLE_NON_ORTH { break; }
                // finish and solve pressure field
                pressure::build_non_orthogonal();
                suppress::suppress_pressure();
                pressure::solve_pressure();

                k += 1;
            }

            pressure::correct_flux();
            
            density::discretize_terms();
            suppress::suppress_density();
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

/// Finishes a timestep
#[inline]
fn finish_ts() {
    fields::du_dt.push_boundary_field(fields::u);
    fields::dp_dt.push_boundary_field(fields::p);
    fields::drho_dt.push_boundary_field(fields::rho);
    fields::dphi_dt.push_surface_field(fields::phi);
}

/// Starts a timestep
#[inline]
fn start_ts() {
    // update all time-dependent boundary conditions
    std::field::update_all_boundaries();
}

/// Forces the momentum equation in some parts of the domain
/// to a predetermined solution.
fn momentum_forcing() {
    suppress::suppress();
}


let elongation: Field<_, DIM, 1> = Field::new(fields::domain);

let field_logs = {
        let fields: [str; _] = ["p", "u", "rho", "elongation"];
        let buffers: [gpu::DeviceBuffer<f64>; _] = [
            fields::p.intern().field().buffer(),
            fields::u.intern().field().buffer(),
            fields::rho.intern().field().buffer(),
            elongation.intern().buffer()
        ];
        let dims: [usize; _] = [1, DIM, 1, DIM];
        std::log::FieldLogAction::<f64, _>::new(
            fields,
            buffers,
            dims,
        )
    };

let avg_logs = {
        let fields: [str; 2] = ["p", "u"];
        let buffers: [gpu::DeviceBuffer<f64>; 2] = [
            p_avg.avg.intern().buffer(),
            u_avg.avg.intern().buffer(),
        ];
        let dims: [usize; 2] = [1, DIM];
        std::log::FieldLogAction::<f64, _>::new(
            fields,
            buffers,
            dims,
        )
    };

fn init_logs() {
    field_logs.create(std::env("output"));
    avg_logs.create(std::env("average"));
}

fn log_fields() {
    // calc elongation stress factor
    let grad: Field<_, DIM, DIM> = comptime { Field::new(fields::domain) };
    // let elongation: Field<_, DIM, 1> = comptime { Field::new(fields::domain) };
    comptime {
        std::schemes::gradient::GradientAction::<_, "least-square", _, _, _>::explicit(
            fields::domain,
            fields::u.as_device_ptr(),
            Res::<f64>::new(1.0).into(),
            grad.as_device_ptr(),
        )
    }.dispatch();
    gpu::synchronize();

    let mut i: usize = 0;
    loop {
        if i >= fields::domain.num_cells() { break }

        let value = comptime { grad.intern() }.get(i);
        let mut e = std::math::SVector::zeros();
        let mut j: usize = 0;
        loop {
            if j >= DIM { break }
            e = e.index_set(j, value[j].index(j));
            j += 1;
        }
        comptime { elongation.intern() }.set(i, [e]);
        
        i += 1;
    }

    field_logs.dispatch();
}

fn log_avg() {
    avg_logs.dispatch();
}

