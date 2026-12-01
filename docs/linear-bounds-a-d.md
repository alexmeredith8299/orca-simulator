# Linear information bounds A and D

Bound A gives a linear detector the oracle: the exact signature of this seed's fault and its
onset. Bound D gives it only what the fault catalog and the vehicle's own telemetry say. A is an
upper limit; D is what a linear detector built from the spec could reach. The gap between them is
the oracle's share of the gap between A and the MC dropout detectors.

Both are computed by `scripts/onset_bound.py` (stage `d` computes A and D together). It uses the
ridge models, residuals and noise models of `scripts/mc_linear_bound.py`. Bounds B and C (B:
unknown onset; C: unknown onset and signature) share this machinery and are described in the
script's docstring.

```bash
conda activate orca
python scripts/onset_bound.py d OUT.json F1,F7,gyro_bias,mag_bias,gnss_jump,F4
```

## 1. The question each bound answers

The detector must say whether this seed has the fault (y = 1) from the residual series x up to
an evaluation time t. The prior is P(y = 1) = π = 0.1, so H(y) = 0.469 bits. Each bound is the
mutual information I(y; x) = H(y) - H(y | x) in bits.

- Under y = 0, x is noise.
- Under y = 1, x is noise plus the fault's signature, which is zero until the fault arms.

**Evaluation times are measured from the take:** t = take + h for h = -2.5, -2, -1.5, -1, 0, 2, 6
and 24 h (`CLOCK_H`). The onset prior spans take - 3.17 h to take - 1.58 h, so at the early times
only some seeds are armed (the tables report how many). On this axis the onset is distributed
exactly as the detector's prior says, so for a correctly specified Bayes detector I(y; x) is a
true mutual information and cannot be negative beyond Monte Carlo noise.

An earlier version scored at t = arm + h, a fixed time after each seed's own arm. That design tells
the evaluation the onset, while B and D's posteriors assume the spec prior. The mismatch made
their information negative (mag_bias ramp, own inputs: D = -0.03 bits at arm + 0.5 h). A is still
also reported at arm + h (`arm_h`), as in the earlier tables.

The noise is the same for both bounds. Only the detector's knowledge of the signature differs.

## 2. Residuals: the detector's inputs and a linear model

A linear model gets exactly the MC network's inputs, and its miss is the residual. A
detector that models the nominal signal linearly from those inputs can only use what that
residual contains.

- **F1 and F7** (`mcd_eps`, `mcd_thermal`):
  - Grid: the 5 min MC grid (stride 10), with a 24-step window.
  - Inputs: the same features as the network (`McdEps.series`, `McdThermal.series`).
  - Targets: pack voltage for F1; every thermal node of the bus for F7 ("F7 all nodes").
- **Extended faults and F4** (`mcdn_gyro`, `mcdn_mag`, `mcdn_gnss`, `mcdn_wheels`):
  - Grid: the 30 s tick grid, at the detector's own samples.
  - Inputs: the detector's exact input vector.
  - Targets: each target column of the MLP. For gnss_jump, only the three position columns.
- **Fits:** one ridge per target, fitted on fault-free seeds 0 to 29 of `gyro/none`, with the
  penalty chosen on seeds 30 to 34.
  - F1 and F7: fitted per bus.
  - MLP faults: pooled over all six vehicles, as the shared MLP is.
- **Two forms (`kind`):**
  - `own`: the vehicle's own inputs.
  - `sw`: the `_sig` multi-satellite inputs, with the peers' measured signals at the same tick
    (instantaneous, so no comms delay).

## 3. Noise model

The noise model is fitted on the residuals of fault-free seeds 35 to 69, on the faulted vehicle
(`mc_linear_bound.noise_model`). It has three parts:

- **Regime spreads.** A per-channel standard deviation for each operating regime (eclipse quiet,
  sun charge, busy, and so on), taken within each seed.
- **Cross-correlation.** The cross-correlation between channels at each lag up to 30 h, on the
  standardized residuals.
- **Per-seed offset.** A covariance for the offset each seed adds to its whole run. It is the
  spread of the per-seed means, minus what the within-seed correlation already explains, clipped
  to be positive semidefinite.

`cov_window(nm, reg, idx)` builds the covariance of the stacked vector x over a window of
samples, ordered by time and then channel. The regime spreads follow each sample's actual regime
in that seed. The offset block is added to every pair of samples.

**Window.**
- Start: 6 h before the earliest candidate onset (both bounds use the same window).
- End: arm + h.
- Entries where the residual is missing (NaN) are dropped.

**Prefix Cholesky.** Let Σ = L Lᵀ, and whiten with w = L⁻¹x. The order is time-major and L is
lower triangular. So the first p entries of L⁻¹x depend only on the first p entries of x. One
factorization over the longest window therefore serves every horizon: each horizon takes a
prefix of the whitened vectors.

## 4. The oracle signature

μ is the residual of the faulted run minus the residual of the fault-free run of the same seed
(`mlb.pair`, `mlb.nn_pair`). Both runs are fed through the same ridge models.

- **What μ contains.** Apart from the fault, the two runs are bit-identical. So μ is zero before
  arm, and afterwards it is exactly the fault's effect on the residual.
- **What μ encodes.** It encodes everything about this fault on this seed: the onset, the shape
  in time, the size, the pattern across channels, and how the fault propagates through the inputs.
- **Seeds:**
  - F1 and F7: 30 seeds from `m9_forced`.
  - Extended faults: up to 15 seeds per profile from the forced batches (10 for gnss_jump).

## 5. Bound A: the oracle

Under the two hypotheses, x ~ N(0, Σ) or x ~ N(μ, Σ), with μ known exactly. The log-likelihood
ratio is linear in x and Gaussian:

- LLR | y = 1 ~ N(d²/2, d²)
- LLR | y = 0 ~ N(-d²/2, d²)

where d² = μᵀ Σ⁻¹ μ = |L⁻¹μ|². Then:

- A = H(y) - H(y | x) = `swarm_mi.h_gauss(π, d²)`.
- H(y | x) is a one-dimensional integral of the logistic loss over these two Gaussians.
- d² at time t is the squared norm of the whitened prefix through t (0 if the seed is not yet
  armed, so A = 0 for that seed).

The reported value is the mean of A over seeds. In stages `f1f7` and `nn`, a Monte Carlo
estimate (`A_mc`) checks the closed form; it agrees to about 0.005 bits.

## 6. Bound D: the catalog's fault model

D drops all oracle data. The signature becomes a family of signatures, one per onset τ and
profile, each written as

  μ_τ,prof(t) = B_τ,prof(t) θ,   θ ~ N(θ̄, P).

- **Basis B.** Built from the fault's physics as the catalog states it, and from the vehicle's
  own telemetry.
- **θ̄.** The catalog's magnitude.
- **P.** diag((0.25 θ̄)²): a 25 % spread (`REL_SD`). The exception is F7, below.
- **Onset prior.** The spec's prior, as in B: arm = take - lead, with lead ~ U(5700, 11400) s
  (`scenario.fault_lead_s`) and the take time known.
- **Candidates.**
  - For a step, one onset candidate at every sample in that range, so the true arm is always a
    candidate. For a ramp, one every 5 min (`RAMP_CAND_S`): a 6 h ramp barely changes over a
    few ticks, and this cuts the cost about tenfold.
  - With equal weight per (profile, onset).
  - At time t, candidates after t have no signal yet, so their LLR is exactly 0. They stay in
    the mixture with their prior weight.
- **Profiles.** The catalog's `shapes` (step, and ramp over t_r = 6 h), or its single profile.

### Bases per fault (`comps_simple`, `thermal_basis`, `gnss_filter_response`)

| Fault | Residual columns | Basis B (per unit θ) | θ̄ | Profiles |
|---|---|---|---|---|
| F1 | pack voltage | measured pack current × s(t - τ) | (m - 1) R₀ = 2 × R_pack | ramp |
| F7 | all thermal nodes | linearized network response to heat at bus_px: one constant column, one gated by sunlit | [IR - emission change, 0] W | step |
| gyro_bias | 3 rate axes | identity × s(t - τ), one column per axis | 5e-4 rad/s (in the detector's units) | step, ramp |
| mag_bias | x, y, z, \|B\| | identity on the axes; the \|B\| row is the measured field direction b̂ · bias | 300 nT per axis | step, ramp |
| gnss_jump | 3 position columns | onboard filter's response to a 1 m offset on every axis from τ | 10 m | step, ramp |
| F4 | 4 wheel targets | commanded torque u′ of the faulted wheel × s(t - τ) | (m - 1) k = -0.5 k | step |

Here s is the profile: 0 before τ, then 1 for a step, or rising linearly to 1 over 6 h for a ramp.
The bases need some explanation:

- **F1.** Resistance growth changes the terminal voltage by the current times ΔR(t). The
  catalog's ramp runs from 1× to 3× R over 6 h.
- **F7.** The catalog triples α and ε of bus_px (capped at 1). The basis comes from Euler-stepping
  the network linearized at 290 K (`Thermal(...).network().linearized(290)`). The step is one
  tick (30 s), driven by a unit heat input at bus_px, and the result is sampled on the MC grid.
  It has two amplitudes:
  - **Constant:** the added IR absorption minus the added emission, about -13.6 W. Its prior sd
    is half its size.
  - **Sunlit:** the added albedo absorption, which depends on attitude and so is uncertain. Its
    prior mean is 0 and its sd is the full catalog albedo term, about 35 W.
- **gnss_jump.** The filter partly absorbs the jump into its state, so the residual is not a
  plain 10 m step. The filter is rerun once per candidate onset, with `expand3.vehicle.nav.navigate`
  on the fault-free fixes from 2 h before the first candidate.
  - Run 1: the fault-free fixes with a 1 m offset on every axis added from τ.
  - Run 2: the same fixes without the offset.
  - The basis is the offset minus the difference in the solution. This assumes the filter is
    linear in its fixes.
  - A real detector could do the same online.
- **F4.** Halving the torque constant of wheel index 1 (`wheels.k[1]`) changes the residual on that wheel by (k′ - k) u′. The
  command must be u′, the one under the fault, because the controller reacts to the weak wheel.
  u′ is read from the faulted run's own detector inputs, which a detector also sees.
- **mag_bias.** The magnitude residual moves by b̂ · b, with b̂ the measured field direction.

**Telemetry source.** Telemetry (current, sunlit flag, field direction, GNSS fixes) is taken from
the fault-free run of the same seed, for both hypotheses. The one exception is F4's command, as
above.

### Mixture likelihood ratio

For component j (an onset and profile), the whitened data is Gaussian:

  w ~ N(m_j, I + U_j U_jᵀ)

where:
- m_j = L⁻¹ B_j θ̄ is the whitened mean;
- U_j = L⁻¹ B_j P^½ is the whitened spread, of rank q = 1 to 3.

Against the noise-only model w ~ N(0, I), with e = w - m_j and G = I + U_jᵀU_j, Woodbury gives:

  λ_j(w) = ½ [ |w|² - |e|² + (U_jᵀe)ᵀ G⁻¹ (U_jᵀe) - log det G ]

The detector's LLR is the prior-weighted mixture:

  Λ(w) = log Σ_j π_j exp λ_j(w)

computed with logsumexp. It is the exact Bayes posterior for the model D assumes. All of
B_j θ̄ and B_j P^½ are whitened in one triangular solve, together with μ. Each horizon then uses
a prefix, as in A.

### H(y | x) by Monte Carlo

A mixture has no closed form, so H(y | x) is estimated by Monte Carlo.

- Draw ε ~ N(0, I) in the whitened space: 2000 draws for F1 and F7, 1000 for the MLP faults.
- Under y = 0, w = ε. Under y = 1, w = L⁻¹μ + ε: the true oracle signature plus noise.
- The data always comes from the real fault; only the detector's model is the catalog's.
- With a = Λ + logit π, H(y | x) is estimated by π · mean softplus(-a₁) + (1 - π) ·
  mean softplus(a₀), converted to bits (`info_se`).
- D = H(y) - H(y | x).

Both classes use the same draws ε, which lowers the variance of A - D.

**Error bars.** Each value carries two standard errors (`summarize`):

- `_se_mc`, the Monte Carlo part. Per seed, the paired per-draw loss π·softplus(-a₁,i) +
  (1 - π)·softplus(a₀,i) has a standard error sd/√n over the draws. The seeds' errors combine as
  √(Σ se²)/S on the mean over S seeds. It is typically 0.0002 to 0.002 bits.
- `_se`, the total over seeds: sd of the per-seed values / √S. It also includes how the onset,
  telemetry and noise realisation differ between seeds. It is the right error for asking whether
  the population value is below zero. `A-D_se` is the same for the paired gap.

A D that is clearly below zero against `_se` means D's model is misspecified: its posterior is
confidently wrong on average. That is a real finding about the model, not noise.

### Capture diagnostic

For each seed, the run also reports `capture`: the fraction of the whitened oracle signature in
the span of the true component's basis [m_j, U_j], at the true profile and the latest candidate at
or before arm.

- Capture is 1 when the catalog's model can reproduce the true signature with some θ.
- It does not check that θ is within the prior, or its sign.

On check seeds, capture was at least 0.987 for all six faults. So any gap between D and A comes
from three sources:

- the onset uncertainty, which D shares with B;
- θ's prior;
- the remaining sliver of the signature that the basis misses.

## 7. What separates A from D

| | A | D |
|---|---|---|
| Onset | known | spec prior; candidates every sample (step) or 5 min (ramp) |
| Shape and channel pattern | exact (μ) | catalog physics and telemetry |
| Magnitude | exact | catalog value ± 25 % |
| Profile (step or ramp) | known | mixture over the catalog's shapes |
| Detector | linear filter μᵀΣ⁻¹x | mixture of quadratic (Woodbury) scores |
| Information | closed form | Monte Carlo |

The A - D gap measures what the oracle adds over a detector designed from the spec. D - (MC
detector) measures what the MC detector leaves on the table that a spec-designed linear detector
would not.

## 8. Caveats

- **Onset grid.** An earlier version used candidates every 300 s. On the 30 s grid, a strong
  step then has its template off by a few ticks. The posterior became confidently wrong:
  mag_bias step (own) gave B = -0.36 bits at 0.5 h, and F4's B levelled off at 0.34 bits.
  Step candidates are now every sample. B and C for the MLP faults still need a rerun on that
  grid and on the take-relative axis.
- **Residual misspecification.** On mag_bias ramp (own inputs), D is still -0.003 bits at
  take - 2.5 h, when 5 of 15 seeds are armed, and that is clearly below zero against its error.
  Possible causes are the 5 min ramp grid, the ±25 % magnitude prior and the fault-free telemetry.
  B on the same axis would separate the scoring from D's model.
- **Linearity.** Three pieces assume linearity:
  - F7: the network is linearized at 290 K;
  - gnss_jump: the filter's response is taken as linear in its fixes;
  - the residual: the ridge models make it linear in the inputs, but a fault that changes an
    input (F4's command, F1's current) is handled only through the telemetry fed to the basis.
- **Telemetry from the fault-free run.** D reads the telemetry from the fault-free run. The fault
  barely moves current, sunlit flag, field direction or the fixes, but a real detector would read
  them from its own (faulted) run.
- **Gaussian noise.** Both bounds assume Gaussian residual noise with the fitted covariance. A
  detector that exploits non-Gaussian structure could beat them. The covariance is also estimated
  from 35 seeds, so very long windows rely on the 30 h lag cutoff and the offset term.
- **Seed counts.** Values are seed means over 10 to 30 seeds, so differences of about 0.02 bits
  are within noise.
