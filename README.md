# Linearized Navier-Stokes Acoustic Streaming Solver

This repository contains two FVM solvers written in the AcoDyn EDL:

| Solver directory       | Description |
|------------------------|-------------|
| `comp_navier_stokes_f64` | Full compressible NS with reflection suppression (original) |
| `comp_lns_f64`           | **Linearized NS two-phase acoustic streaming solver (new)**  |

---

## Physics overview

The linearized Navier-Stokes (LNS) approach splits the fluid fields into a
background state, a small-amplitude first-order acoustic oscillation, and a
slow second-order steady streaming component:

```
rho(x,t) = rho_0  +  epsilon * rho_1(x,t)  +  epsilon^2 * rho_2^s(x)  + ...
v(x,t)   =          epsilon * v_1(x,t)     +  epsilon^2 * v_2^s(x)    + ...
p(x,t)   = p_0    +  epsilon * p_1(x,t)    +  epsilon^2 * p_2^s(x)    + ...
```

where `epsilon = a/l` is the smallness parameter (sound displacement amplitude
`a` divided by the characteristic length `l`).

---

## Non-dimensionalization (Step 1)

Select the following dimensional parameters:

| Symbol   | Meaning                        | AcoDyn.toml key         |
|----------|--------------------------------|-------------------------|
| `l`      | characteristic length          | `dimensions.length`     |
| `T_0`    | background temperature         | `consts.T0`             |
| `f`      | sound frequency                | `consts.f`              |
| `I`      | sound intensity                | (from `p_amp`)          |
| `c_f`    | speed of sound                 | `consts.c`              |
| `rho_0`  | unperturbed fluid density      | `consts.rho`            |
| `p_0`    | unperturbed fluid pressure     | `consts.p`              |
| `mu_s`   | dynamic shear viscosity        | `consts.nu_shear`       |
| `mu_b`   | dynamic bulk viscosity         | `consts.nu_bulk`        |
| `alpha`  | thermal expansion coefficient  | (via `consts.R_T`)      |
| `c_p`    | isobaric heat capacity         | (via `consts.R_T`)      |

Derived dimensionless groups (computed automatically in `consts.eq`):

```
omega  = 2*pi*f                      angular frequency
k^2    = (omega * l / c_f)^2        wave number squared
Ro     = rho_0 * omega * l^2 / mu_s  Roshko number
Ro^-1  = mu_s / (rho_0 * omega * l^2)
beta   = 1/3 + mu_b/mu_s
R_T    = alpha^2 * T_0 * c_f^2 / c_p  thermal parameter
```

---

## Step 2 — First-order acoustic equations  (Phase 1)

The linearized acoustic equations in dimensionless form:

```
k^2 * d_t rho_1 = -div(v_1)                                           (continuity)
d_t v_1 = -grad(p_1) + Ro^-1 * (lap(v_1) + beta * grad(div(v_1)))    (momentum)
p_1 = rho_1 / (1 + R_T)                                               (state)
```

**Key difference from full NS:** the convection term `div(rho * v ⊗ v)` is
absent — it is O(epsilon^2) and belongs to the second-order equations.

The factor `k^2` in the continuity equation comes from the non-dimensionalization.
In the code it enters via `consts::inv_k_sq` which scales the divergence term
before adding it to the density source vector.

`Ro^-1` replaces the raw dynamic viscosity `nu_shear` as the diffusion coefficient.
`beta * Ro^-1` replaces `nu_bulk` as the bulk/compression coefficient.

**Implementation:** `comp_lns_f64/src/{density,momentum,pressure}.eq`

---

## Step 3 — Time-averaged source terms

After the first-order solution has reached a periodic steady state, time averages
over one acoustic period `<...>` are computed:

```
q = -k^2 * div( <rho_1 * v_1> )           (mass source for Step 4)

f = -k^2 * <rho_1 * d_t v_1>
      - <(v_1 · grad) v_1>                 (body force for Step 4)
```

`q` represents the rectified mass flux due to density-velocity correlation.
`f` is the acoustic radiation force (Reynolds stress + density inertia correction).

**Implementation:** `comp_lns_f64/src/source_terms.eq`

Running averages are accumulated using Welford's algorithm to avoid catastrophic
cancellation for large sample counts. The convective term `(v · grad)v` is
evaluated via a gradient computation (GPU) followed by a contraction loop (CPU).

---

## Step 4 — Second-order streaming equations  (Phase 2)

With `q` and `f` frozen from Step 3, solve the second-order equations to steady state:

```
k^2 * d_t rho_2^s = -div(v_2^s) + q                                            (continuity)
d_t v_2^s = -grad(p_2^s) + Ro^-1*(lap(v_2^s) + beta*grad(div(v_2^s))) + f     (momentum)
p_2^s = rho_2^s / (1 + R_T)                                                     (state)
```

The structure is identical to Phase 1; the only additions are the source slots
`source_terms::q_src` (in `density.eq`) and `source_terms::f_src` (in `momentum.eq`),
which are zero during Phase 1 and non-zero during Phase 2.

Phase 2 uses a larger time step (`phase2_delta_t`) since the streaming solution
evolves on the slow advective timescale, not the fast acoustic timescale.

**Implementation:** `comp_lns_f64/src/main.eq::phase2()`

---

## Step 5 — Re-dimensionalization

| Quantity | Dimensional form |
|----------|-----------------|
| time        | `t_dim = t / omega`   |
| position    | `x_dim = x * l`       |
| 1st-order velocity  | `v1_dim = v_1 * a * omega`  |
| 1st-order pressure  | `p1_dim = p_1 * rho_0 * epsilon * omega^2 * l^2` |
| 1st-order density   | `rho1_dim = rho_1 * rho_0 * epsilon * omega^2 * l^2 / c_f^2` |
| streaming velocity  | `v2s_dim = v_2^s * a * omega` |
| streaming pressure  | `p2s_dim = p_2^s * rho_0 * epsilon * omega^2 * l^2` |
| streaming density   | `rho2s_dim = rho_2^s * rho_0 * epsilon * omega^2 * l^2 / c_f^2` |

where `a = Delta_p / (Z * omega)` is the displacement amplitude,
`Z = rho_0 * c_f` is the acoustic impedance, and `Delta_p = sqrt(I * Z)`.

Implement these conversions in a `convert_vtk_lns.eq` post-processing script
analogous to the existing `convert_vtk.eq`.

---

## Solver file map

```
comp_lns_f64/
├── Fracht.toml            package definition (name = "comp_lns")
└── src/
    ├── consts.eq          dimensionless groups: k^2, Ro^-1, beta, R_T, psi_lns
    ├── fields.eq          primary fields u, p, rho; past buffers; reset_fields()
    ├── density.eq         continuity (k^2 factor) + state equation (R_T corrected)
    ├── momentum.eq        linearized momentum: no convection, Ro^-1 Laplacian,
    │                      beta bulk term, f_src body force slot
    ├── pressure.eq        pressure-Poisson / SIMPLE (unchanged structure)
    ├── source_terms.eq    time-average accumulators; compute_sources()
    └── main.eq            two-phase orchestration; logging; convergence check
```

---

## AcoDyn.toml additions for `comp_lns_f64`

Add the following keys to the `[env]` and `[env.consts]` sections:

```toml
[solver]
name    = "comp_lns"
version = "1.0"
path    = "comp_lns_f64"

[env]
output_streaming = "streaming.cfd"    # Phase-2 output file
N_avg_periods    = 3.0                # periods used for source-term averaging
phase2_delta_t   = "10 ns"           # Phase-2 time step (>> acoustic period)
phase2_max_steps = 2000              # max Phase-2 iterations

[env.consts]
R_T = 0.0    # thermal parameter (0 = isentropic, good for water)
```

---

## Relationship to the original `comp_navier_stokes_f64` solver

The LNS solver shares the same SIMPLE pressure-velocity coupling algorithm and
the same numerical schemes (BiCGStab, least-square gradient, Euler-second time).
The key changes are:

1. **No convection** in `momentum.eq` (removed `DivWithFluxAction`).
2. **New dimensionless groups** `k^2`, `Ro^-1`, `beta`, `R_T` in `consts.eq`.
3. **Modified compressibility** `psi_lns = eu / (c^2 * (1 + R_T))` throughout.
4. **Source term module** `source_terms.eq` — new; does not exist in the original.
5. **Two-phase `main.eq`** — replaces the single time loop.
6. **`reset_fields()`** in `fields.eq` — zeros fields at the Phase 1 → 2 transition.
