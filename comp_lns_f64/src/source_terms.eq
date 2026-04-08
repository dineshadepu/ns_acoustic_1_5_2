//! Acoustic streaming source terms: time-averaged products from the Phase-1 solution.
//!
//! # Physical derivation
//!
//! Inserting the perturbation expansion  v = v_1 + eps*v_2 + ...  into the
//! Navier-Stokes equations and collecting O(eps^2) terms yields the steady
//! second-order (acoustic streaming) equations with the following source terms:
//!
//! ## Mass source density  q
//!
//!   q = -k^2 * div( <rho_1 * v_1> )
//!
//! where <...> denotes a time average over one acoustic period.
//! Physically, q represents the rectified mass flux induced by the correlation
//! between the first-order density and velocity oscillations.
//!
//! ## Body force density  f
//!
//!   f = -k^2 * <rho_1 * d_t v_1>  -  <(v_1 · grad) v_1>
//!
//! The first term arises from the density-weighted inertia of the acoustic
//! field and the second from the Reynolds stress (acoustic radiation pressure).
//!
//! # Implementation overview
//!
//! During Phase 1 (first-order acoustic solver), at every time step:
//!
//!  1. Compute the density perturbation:  rho_prime = rho - rho_0
//!  2. Compute the velocity time derivative:  dv_dt = (v_new - v_old) / dt
//!  3. Accumulate running averages of:
//!       - rho_prime * v           (for q)
//!       - rho_prime * dv_dt       (for the first term of f)
//!       - (v · grad) v            (for the second term of f)
//!
//! After Phase 1 completes, compute_sources() is called once to:
//!
//!  1. Compute q by taking the divergence of <rho_1 * v_1>:
//!       q_src = -(1/k^2) * div(<rho_1 * v_1>)          (pre-scaled by 1/k^2)
//!
//!  2. Assemble f:
//!       f_src = -k^2 * <rho_1 * dv_dt> - <(v · grad) v>
//!
//! # Divergence of the averaged vector field
//!
//! To compute div(<rho_1 * v_1>), the averaged vector field rho1_v1_avg is
//! stored as a BoundaryField with zero-gradient (von-Neumann) boundary values,
//! populated by calling buffer_all after accumulation.  DivAction::div then
//! computes the cell-centered divergence using the Gauss theorem over cell faces.
//!
//! # (v · grad) v computation
//!
//! The convective acceleration (v · grad)v requires the velocity gradient tensor
//! grad(v), a DIM×DIM field computed via GradientAction.  The contraction with v
//! is then evaluated by a cell loop on the CPU:
//!
//!   ((v · grad) v)_i = sum_j  v_j * dv_i/dx_j
//!
//! For large meshes this CPU loop can be replaced by a custom GPU kernel; for
//! the first cut the loop is acceptable since it runs only once per simulation.

use std::field::Field;
use std::field::BoundaryField;
use std::field::SurfaceField;
use std::math::SVector;
use std::gpu;
use std::gpu::ops;
use std::Res;
use std::ResView;
use std::schemes::div;
use std::schemes::gradient;

use comp_lns::consts;
use comp_lns::fields;
use comp_lns::DIM;
use comp_lns::NFACES;
use comp_lns::delta_t;


// ---------------------------------------------------------------------------
// Output fields (consumed by density.eq and momentum.eq)
// ---------------------------------------------------------------------------

/// Mass source term  q  for the second-order continuity equation:
///   k^2 * d_t rho_2 = -div(v_2) + q
///
/// Stored pre-scaled by 1/k^2 so it can be added directly to the source
/// vector of the diagonal density system (which uses 1/k^2 * div(phi)).
/// Zero during Phase 1.
let q_src: Field<f64, 1, 1> = Field::new(fields::domain);

/// Body force density  f  for the second-order momentum equation:
///   d_t v_2 = -grad(p_2) + Ro^-1 * (lap(v_2) + beta*grad(div(v_2))) + f
///
/// Stored in dimensional non-dim units; added directly to the momentum
/// source vector.  Zero during Phase 1.
let f_src: Field<f64, DIM, 1> = Field::new(fields::domain);


// ---------------------------------------------------------------------------
// Running average accumulators
// ---------------------------------------------------------------------------

/// Running time average of  rho_1 * v_1  [DIM components, cell-centred].
/// Used to compute q via divergence after Phase 1.
let rho1_v1_avg: BoundaryField<f64, DIM, 1> = BoundaryField::zeros(fields::domain);

/// Running time average of  rho_1 * d_t v_1  [DIM components, cell-centred].
/// First term of f.
let rho1_dtv1_avg: Field<f64, DIM, 1> = Field::new(fields::domain);

/// Running time average of  (v_1 · grad) v_1  [DIM components, cell-centred].
/// Second term of f.
let v1_conv_v1_avg: Field<f64, DIM, 1> = Field::new(fields::domain);

/// Sample counter for the running averages.
let avg_count: Res<usize> = Res::new(0);


// ---------------------------------------------------------------------------
// Public API
// ---------------------------------------------------------------------------

/// Resets all accumulators to zero.
/// Must be called before starting Phase 1.
fn reset() {
    comptime { rho1_v1_avg.intern().field() }.fill(SVector::<f64, DIM>::zeros());
    comptime { rho1_dtv1_avg.intern() }.fill(SVector::<f64, DIM>::zeros());
    comptime { v1_conv_v1_avg.intern() }.fill(SVector::<f64, DIM>::zeros());
    avg_count <- 0;
}

/// Accumulates one sample of all three running averages from the current fields.
///
/// Should be called after every Phase-1 time step.
///
/// # Running mean update rule
///
///   avg_new = avg_old + (sample - avg_old) / n
///
/// This is numerically stable for large n (Welford's algorithm).
fn accumulate() {
    let n: usize = avg_count.get() + 1;
    avg_count <- n;
    let scale: Res<f64> = comptime { Res::<f64>::new(0.0) };
    scale <- 1.0 / (n as f64);

    // -----------------------------------------------------------------
    // 1.  rho_prime = rho - rho_0  (density perturbation, scalar)
    //
    //     rho1_v1_sample_i = rho_prime * v_i
    // -----------------------------------------------------------------
    let rho_prime: Field<f64, 1, 1> = comptime { Field::new(fields::domain) };
    comptime {
        ops::VecScalarAction::sub(
            Res::new(fields::rho.intern().field().buffer().len()).into(),
            fields::rho.intern().field().buffer().as_device_ptr(),
            consts::rho0.into(),
            rho_prime.intern().buffer().as_device_ptr(),
        )
    }.dispatch();
    gpu::synchronize();

    // rho_prime * v  (scalar × vector using stride multiply)
    let rho1_v1_sample: Field<f64, DIM, 1> = comptime { Field::new(fields::domain) };
    comptime {
        ops::VecStrideAction::mul(
            Res::<u32>::new(rho1_v1_sample.intern().buffer().len() as u32).into(),
            DIM as u32,
            fields::u.intern().field().buffer().as_device_ptr(),
            rho_prime.intern().buffer().as_device_ptr(),
            rho1_v1_sample.intern().buffer().as_device_ptr(),
        )
    }.dispatch();
    gpu::synchronize();

    // Update running average:  avg += (sample - avg) / n
    let rho1_v1_diff: Field<f64, DIM, 1> = comptime { Field::new(fields::domain) };
    comptime {
        ops::VecBinopAction::sub(
            Res::new(rho1_v1_diff.intern().buffer().len()).into(),
            rho1_v1_sample.intern().buffer().as_device_ptr(),
            rho1_v1_avg.intern().field().buffer().as_device_ptr(),
            rho1_v1_diff.intern().buffer().as_device_ptr(),
        )
    }.dispatch();
    comptime {
        ops::VecScalarScaleAction::<f64>::add(
            Res::new(rho1_v1_avg.intern().field().buffer().len()).into(),
            rho1_v1_avg.intern().field().buffer().as_device_ptr(),
            rho1_v1_diff.intern().buffer().as_device_ptr(),
            scale.into(),
            rho1_v1_avg.intern().field().buffer().as_device_ptr(),
        )
    }.dispatch();
    gpu::synchronize();

    // -----------------------------------------------------------------
    // 2.  rho_prime * d_t v  (velocity time derivative from past buffer)
    //
    //     d_t v ~ (v_new - v_old) / dt   (forward finite difference)
    //     rho1_dtv1_sample_i = rho_prime * dtv_i
    // -----------------------------------------------------------------
    let dtv: Field<f64, DIM, 1> = comptime { Field::new(fields::domain) };
    comptime {
        ops::VecBinopAction::sub(
            Res::new(dtv.intern().buffer().len()).into(),
            fields::u.intern().field().buffer().as_device_ptr(),
            fields::du_dt.intern(0).field().buffer().as_device_ptr(),  // previous step
            dtv.intern().buffer().as_device_ptr(),
        )
    }.dispatch();
    comptime {
        ops::VecScalarAction::mul(
            Res::new(dtv.intern().buffer().len()).into(),
            dtv.intern().buffer().as_device_ptr(),
            Res::new(1.0 / delta_t.get()).into(),
            dtv.intern().buffer().as_device_ptr(),
        )
    }.dispatch();
    gpu::synchronize();

    let rho1_dtv1_sample: Field<f64, DIM, 1> = comptime { Field::new(fields::domain) };
    comptime {
        ops::VecStrideAction::mul(
            Res::<u32>::new(rho1_dtv1_sample.intern().buffer().len() as u32).into(),
            DIM as u32,
            dtv.intern().buffer().as_device_ptr(),
            rho_prime.intern().buffer().as_device_ptr(),
            rho1_dtv1_sample.intern().buffer().as_device_ptr(),
        )
    }.dispatch();
    gpu::synchronize();

    // Update running average
    let rho1_dtv1_diff: Field<f64, DIM, 1> = comptime { Field::new(fields::domain) };
    comptime {
        ops::VecBinopAction::sub(
            Res::new(rho1_dtv1_diff.intern().buffer().len()).into(),
            rho1_dtv1_sample.intern().buffer().as_device_ptr(),
            rho1_dtv1_avg.intern().buffer().as_device_ptr(),
            rho1_dtv1_diff.intern().buffer().as_device_ptr(),
        )
    }.dispatch();
    comptime {
        ops::VecScalarScaleAction::<f64>::add(
            Res::new(rho1_dtv1_avg.intern().buffer().len()).into(),
            rho1_dtv1_avg.intern().buffer().as_device_ptr(),
            rho1_dtv1_diff.intern().buffer().as_device_ptr(),
            scale.into(),
            rho1_dtv1_avg.intern().buffer().as_device_ptr(),
        )
    }.dispatch();
    gpu::synchronize();

    // -----------------------------------------------------------------
    // 3.  (v · grad) v  (convective acceleration, CPU cell loop)
    //
    //     Compute gradient tensor  grad_v[i][j] = dv_i / dx_j  using
    //     GradientAction (least-square), then contract:
    //
    //       ((v · grad) v)_i = sum_j  v_j * grad_v[i][j]
    //
    //     The gradient computation is GPU-based; the contraction is a
    //     small CPU loop.
    // -----------------------------------------------------------------
    let grad_v: Field<f64, DIM, DIM> = comptime { Field::new(fields::domain) };
    comptime {
        gradient::GradientAction::<_, "least-square", _, _, _>::explicit(
            fields::domain,
            fields::u.as_device_ptr(),
            Res::<f64>::new(1.0).into(),
            grad_v.as_device_ptr(),
        )
    }.dispatch();
    gpu::synchronize();

    let conv_sample: Field<f64, DIM, 1> = comptime { Field::new(fields::domain) };

    // CPU loop: contract v with gradient tensor at every cell
    let mut cell: usize = 0;
    loop {
        if cell >= comptime { fields::domain.num_cells() } { break; }

        let v  = comptime { fields::u.intern().field() }.get(cell);     // SVector<DIM>
        let gv = comptime { grad_v.intern() }.get(cell);                // [SVector<DIM>; DIM]

        // result_i = sum_j  v[j] * gv[j][i]
        let mut result = SVector::<f64, DIM>::zeros();
        let mut i: usize = 0;
        loop {
            if i >= DIM { break; }
            let mut val: f64 = 0.0;
            let mut j: usize = 0;
            loop {
                if j >= DIM { break; }
                val = val + v[0].index(j) * gv[j].index(i);
                j += 1;
            }
            result = result.index_set(i, val);
            i += 1;
        }

        comptime { conv_sample.intern() }.set(cell, [result]);
        cell += 1;
    }
    gpu::synchronize();

    // Update running average
    let conv_diff: Field<f64, DIM, 1> = comptime { Field::new(fields::domain) };
    comptime {
        ops::VecBinopAction::sub(
            Res::new(conv_diff.intern().buffer().len()).into(),
            conv_sample.intern().buffer().as_device_ptr(),
            v1_conv_v1_avg.intern().buffer().as_device_ptr(),
            conv_diff.intern().buffer().as_device_ptr(),
        )
    }.dispatch();
    comptime {
        ops::VecScalarScaleAction::<f64>::add(
            Res::new(v1_conv_v1_avg.intern().buffer().len()).into(),
            v1_conv_v1_avg.intern().buffer().as_device_ptr(),
            conv_diff.intern().buffer().as_device_ptr(),
            scale.into(),
            v1_conv_v1_avg.intern().buffer().as_device_ptr(),
        )
    }.dispatch();
    gpu::synchronize();
}


/// Computes q_src and f_src from the accumulated averages.
///
/// Call this exactly once after Phase 1 ends, before starting Phase 2.
///
/// # q_src computation
///
///   q = -k^2 * div(<rho_1 * v_1>)
///
/// Pre-scaled to match the 1/k^2 factor in density.eq::discretize_terms:
///
///   q_src_stored = (1/k^2) * q = -div(<rho_1 * v_1>)
///
/// Boundary values for rho1_v1_avg are populated using a zero-gradient
/// condition (least-square buffer) before calling DivAction::div.
///
/// # f_src computation
///
///   f = -k^2 * <rho_1 * d_t v_1>  -  <(v_1 · grad) v_1>
///
/// Stored without additional scaling; added directly to the momentum
/// source vector in momentum.eq::discretize_terms.
fn compute_sources() {
    std::println("computing second-order source terms from phase-1 averages...");

    // -----------------------------------------------------------------
    // q_src = -div( <rho_1 * v_1> )
    //
    // Step 1: populate boundary buffers of rho1_v1_avg using least-square
    //         reconstruction (zero-gradient approximation at boundaries).
    // Step 2: compute divergence using DivAction::div.
    // Step 3: negate.
    // -----------------------------------------------------------------
    rho1_v1_avg.buffer_all::<"least-square", _>(fields::domain);

    comptime {
        div::DivAction::<f64, NFACES, DIM>::div(
            fields::domain,
            rho1_v1_avg.as_device_ptr(),
            Res::<f64>::new(1.0).into(),
            q_src.intern().buffer().as_device_ptr(),
        )
    }.dispatch();
    gpu::synchronize();

    // Negate: q_src = -div(...)
    comptime {
        ops::VecSingleAction::neg(
            Res::new(q_src.intern().buffer().len()).into(),
            q_src.intern().buffer().as_device_ptr(),
            q_src.intern().buffer().as_device_ptr(),
        )
    }.dispatch();
    gpu::synchronize();

    // -----------------------------------------------------------------
    // f_src = -k^2 * <rho_1 * d_t v_1>  -  <(v_1 · grad) v_1>
    //
    // Step 1: scale rho1_dtv1_avg by -k^2 -> f_src
    // Step 2: subtract v1_conv_v1_avg from f_src
    // -----------------------------------------------------------------
    comptime {
        ops::VecScalarAction::mul(
            Res::new(f_src.intern().buffer().len()).into(),
            rho1_dtv1_avg.intern().buffer().as_device_ptr(),
            Res::new(-consts::k_sq_value).into(),
            f_src.intern().buffer().as_device_ptr(),
        )
    }.dispatch();
    gpu::synchronize();

    comptime {
        ops::VecBinopAction::sub(
            Res::new(f_src.intern().buffer().len()).into(),
            f_src.intern().buffer().as_device_ptr(),
            v1_conv_v1_avg.intern().buffer().as_device_ptr(),
            f_src.intern().buffer().as_device_ptr(),
        )
    }.dispatch();
    gpu::synchronize();

    std::println("source terms ready.");
}
