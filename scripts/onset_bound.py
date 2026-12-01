"""Linear information bounds with less of the oracle, to split the gap to the MC detectors.

`mc_linear_bound.py` gives the Bayes detector the oracle: this seed's exact signature mu and its
onset. Here the same ridge residuals and noise models (Sigma over a window) are scored by three
detectors that know less:

- A, oracle: mu and the onset. The closed form d2 = mu' Sigma^-1 mu, and a Monte Carlo check.
- B, unknown onset: this seed's signature, shifted to an onset tau it does not know, with the
  spec prior: arm = take - lead, lead ~ U(fault_lead_s) and the take time known, so tau is
  uniform over about 1.6 h. The prior is cut at the evaluation time t (y = 1 means armed by t).
- C, unknown onset and signature: the signature is Gaussian, with the mean and covariance of
  the other seeds' signatures of the same fault and profile (leave one out), aligned at their
  arm and shifted to tau. This is what a linear detector could learn from labelled runs.
- D, the catalog's fault model: no oracle data. The signature is B_tau(t) theta, a basis built from
  the spec's fault (F1 current x resistance ramp, F7 the linearized thermal network's response to
  a heat change at bus_px, gyro and mag bias per axis, gnss_jump the onboard filter rerun with the
  offset, F4 the torque-constant change times the faulted command), theta ~ N(catalog value,
  (0.25 x value)^2), mixed over the catalog's profiles and the onsets as in B. Telemetry comes
  from the fault-free run, except F4's command. The run also reports how much of the whitened
  oracle signature the true component's basis captures.

Each candidate's log likelihood ratio is closed form in the whitened data w = L^-1 x
(B: v' w - |v|^2 / 2; C: a Gaussian with a rank-r covariance update, by Woodbury), and the
posterior averages it over the candidate onsets. H(y | x) has no closed form for a mixture, so it
is averaged over Monte Carlo draws of w: noise under y = 0, the true whitened signature plus
noise under y = 1. Every sample is a candidate onset (5 min on the MC grid, 30 s on the tick
grid), so the true arm is always one: a coarser grid leaves a strong step's template off by a few
ticks, and the posterior is then confidently wrong (negative information).

Usage (conda activate orca):
  python scripts/onset_bound.py f1f7 OUT.json              F1 pack V and F7 all nodes
  python scripts/onset_bound.py nn OUT.json FAULT,...       the MLP detectors' faults
  python scripts/onset_bound.py d OUT.json FAULT,...        D: the catalog's fault model
"""

from __future__ import annotations

import json
import sys
from concurrent.futures import ProcessPoolExecutor, as_completed
from pathlib import Path

import numpy as np
from scipy import linalg

sys.path.insert(0, str(Path(__file__).resolve().parent))
import mc_linear_bound as mlb
import swarm_mi as sm

from expand3.detect.data import SeedData
from expand3.params import load_params

LEAD = load_params(Path(mlb.PARAMS_DIR)).scenario.fault_lead_s
LEAD_LOW, LEAD_HIGH = float(LEAD.low), float(LEAD.high)
PI = sm.PI
HY = float(sm.h2(PI))
LOGIT_PI = float(np.log(PI / (1.0 - PI)))
CAND_S = 30.0  # candidate onset spacing: every sample, so the true arm is a candidate
RAMP_CAND_S = 300.0  # a 6 h ramp barely changes over a few ticks, so D's ramps use 5 min
# Evaluation times [h] relative to the take. The onset prior spans take - 3.17 h to take - 1.58 h.
# On this clock axis the detector's onset prior is the one the seeds were drawn from, so a Bayes
# detector's information is a true mutual information (>= 0 up to Monte Carlo noise).
CLOCK_H = (-2.5, -2.0, -1.5, -1.0, 0.0, 2.0, 6.0, 24.0)


def clock_ends(t, t_take):
    """Sample index one past the last sample at or before each clock time; None past the run."""
    out = []
    for h in CLOCK_H:
        te = t_take + h * 3600.0
        out.append(int(np.searchsorted(t, te, side="right")) if te <= t[-1] else None)
    return out


def cand_sets(t, t_take, profiles):
    """Candidate onset samples per profile over the spec prior: every sample for a step, every
    RAMP_CAND_S for a ramp."""
    rng = np.flatnonzero((t >= t_take - LEAD_HIGH) & (t <= t_take - LEAD_LOW))
    dt = float(t[1] - t[0])
    return {prof: rng[::max(1, round((CAND_S if prof == "step" else RAMP_CAND_S) / dt))]
            for prof in profiles}


def info_se(lam1, lam0):
    """I = H(y) - cross-entropy [bits] from mixture LLRs on paired draws (draw i of each class
    uses the same noise), and the Monte Carlo standard error of that estimate."""
    a1, a0 = lam1 + LOGIT_PI, lam0 + LOGIT_PI
    g = (PI * np.logaddexp(0.0, -a1) + (1.0 - PI) * np.logaddexp(0.0, a0)) / np.log(2.0)
    return HY - float(g.mean()), float(g.std(ddof=1) / np.sqrt(len(g)))


def mix(ll, logw, log_rest):
    """log sum_j w_j exp(ll_j) over the active components, plus the inactive ones (onset after
    the evaluation time: no signal yet, so their LLR is exactly 0) with total log weight
    log_rest (None if there are none)."""
    lam = np.logaddexp.reduce(np.asarray(ll) + np.asarray(logw)[:, None], axis=0)
    return lam if log_rest is None else np.logaddexp(lam, log_rest)


def put(row, key, lam1, lam0):
    row[key], row[key + "_se"] = info_se(lam1, lam0)


def ffill(a):
    """Forward fill NaN down each column; NaN before the first value is 0."""
    a = np.array(a, dtype=np.float64)
    for k in range(a.shape[1]):
        col = a[:, k]
        ok = np.isfinite(col)
        if not ok.any():
            col[:] = 0.0
            continue
        idx = np.maximum.accumulate(np.where(ok, np.arange(len(col)), 0))
        col[:] = np.where(ok[idx], col[idx], 0.0)
    return a


def delta(mu, i_arm, length):
    """The signature from its arm, (length, K), holding its last value past the run's end."""
    d = ffill(mu[i_arm:])
    if len(d) >= length:
        return d[:length]
    return np.vstack([d, np.repeat(d[-1:], length - len(d), axis=0)])


def shifted(dlt, ii, c, keep):
    """A signature started at sample c, at the window's samples ii, flattened and kept."""
    lag = ii - c
    m = np.where((lag >= 0)[:, None], dlt[np.clip(lag, 0, len(dlt) - 1)], 0.0)
    return m.reshape(-1)[keep]


def seed_info(job):
    """Per clock time: A (closed form, and Monte Carlo on the same draws), B and C with their Monte
    Carlo standard errors; and A at the arm-relative horizons for reference."""
    seed, mu, others, nm, reg, t, i_arm, t_take, hp, pre, n_mc = job
    n = len(mu)
    dt = float(t[1] - t[0])
    stride = max(1, round(CAND_S / dt))
    cands = np.flatnonzero((t >= t_take - LEAD_HIGH) & (t <= t_take - LEAD_LOW))[::stride]
    ends = clock_ends(t, t_take)
    hab = [i_arm + h if i_arm + h <= n else None for h in hp]
    i_end = max([e for e in [*ends, *hab] if e is not None], default=i_arm + 1)
    idx = np.arange(max(0, cands[0] - pre), i_end)
    fin = np.isfinite(mu[idx])
    rows = fin.any(axis=1)
    ii, fin = idx[rows], fin[rows]
    keep = fin.reshape(-1)
    cum = np.concatenate([[0], np.cumsum(fin.sum(axis=1))])
    cov = mlb.cov_window(nm, reg, ii)[np.ix_(keep, keep)]
    jit = 1e-9 * np.mean(np.diag(cov))
    L = linalg.cholesky(cov + jit * np.eye(len(cov)), lower=True)
    del cov
    length = i_end - cands[0] + 1
    own = delta(mu, i_arm, length)
    temps = np.stack([delta(m, a, length) for m, a in others])
    tbar = temps.mean(axis=0)
    dev = (temps - tbar) / np.sqrt(max(len(temps) - 1, 1))
    r, nc = len(temps), len(cands)
    mu_true = np.nan_to_num(mu[ii].reshape(-1)[keep])
    rhs = [mu_true[:, None],
           np.stack([shifted(own, ii, c, keep) for c in cands], axis=1),
           np.stack([shifted(tbar, ii, c, keep) for c in cands], axis=1),
           np.stack([shifted(dev[q], ii, c, keep) for c in cands for q in range(r)], axis=1)]
    v = linalg.solve_triangular(L, np.hstack(rhs), lower=True)
    del L
    v_true, vb, vc = v[:, 0], v[:, 1:1 + nc], v[:, 1 + nc:1 + 2 * nc]
    ve = v[:, 1 + 2 * nc:].reshape(len(v), nc, r)
    rng = np.random.default_rng(seed)
    eps = rng.standard_normal((len(v), n_mc))
    pos = lambda e: int(cum[np.searchsorted(ii, e)])  # noqa: E731
    arm = []
    for e in hab:
        d2 = float(v_true[:pos(e)] @ v_true[:pos(e)]) if e is not None else None
        arm.append(None if d2 is None else {"d2": d2, "A": HY - float(sm.h_gauss(PI, d2))})
    clock = []
    for h_end in ends:
        if h_end is None:
            clock.append(None)
            continue
        p = pos(h_end)
        cs = np.flatnonzero(cands < h_end)
        n_rest = nc - len(cs)
        log_rest = np.log(n_rest / nc) if n_rest else None
        logw = np.full(len(cs), -np.log(nc))
        vt = v_true[:p]
        d2 = float(vt @ vt)
        lam = {"A_mc": [], "B": [], "C": []}
        for cls in (1, 0):
            w = eps[:p] + (vt[:, None] if cls else 0.0)
            lam["A_mc"].append(vt @ w - 0.5 * d2)
            if not len(cs):
                lam["B"].append(np.zeros(n_mc))
                lam["C"].append(np.zeros(n_mc))
                continue
            b = vb[:p, cs]
            llb = b.T @ w - 0.5 * np.sum(b * b, axis=0)[:, None]
            lam["B"].append(mix(llb, logw, log_rest))
            ww = np.sum(w * w, axis=0)
            llc = []
            for c in cs:
                u = ve[:p, c]
                e = w - vc[:p, c][:, None]
                g = np.eye(r) + u.T @ u
                ue = u.T @ e
                cg = linalg.cho_factor(g)
                quad = np.sum(ue * linalg.cho_solve(cg, ue), axis=0)
                logdet = 2.0 * np.sum(np.log(np.diag(cg[0])))
                llc.append(0.5 * (ww - np.sum(e * e, axis=0) + quad - logdet))
            lam["C"].append(mix(llc, logw, log_rest))
        row = {"d2": d2, "armed": bool(i_arm < h_end), "A": HY - float(sm.h_gauss(PI, d2))}
        for key, (l1, l0) in lam.items():
            put(row, key, l1, l0)
        clock.append(row)
    return seed, {"clock": clock, "arm": arm}


def summarize(rows, keys):
    """Mean over seeds per clock time, with two standard errors of each mean:
    `_se_mc`, the Monte Carlo part (from the draws); `_se`, the total over seeds (Monte Carlo plus
    the seed-to-seed spread of onset, telemetry and noise realisation), sd / sqrt(n). For each
    weaker bound X, `A-X` is the paired mean gap and `A-X_se` its standard error over seeds."""
    clock = {}
    for j, hh in enumerate(CLOCK_H):
        ok = [r["clock"][j] for r in rows if r["clock"][j] is not None]
        if not ok:
            continue
        nn = len(ok)
        e = {"n_seeds": nn, "armed": sum(o["armed"] for o in ok)}
        for k in ["A", *keys]:
            x = np.array([o[k] for o in ok])
            e[k] = float(x.mean())
            e[k + "_se"] = float(x.std(ddof=1) / np.sqrt(nn)) if nn > 1 else None
            if k + "_se" in ok[0]:
                e[k + "_se_mc"] = float(np.sqrt(sum(o[k + "_se"] ** 2 for o in ok)) / nn)
            if k != "A":
                dlt = np.array([o["A"] - o[k] for o in ok])
                e["A-" + k] = float(dlt.mean())
                e["A-" + k + "_se"] = float(dlt.std(ddof=1) / np.sqrt(nn)) if nn > 1 else None
        clock[hh] = e
    arm = {}
    for j, hh in enumerate(sm.HORIZONS_H):
        ok = [r["arm"][j] for r in rows if r["arm"][j] is not None]
        if ok:
            arm[hh] = {"n_seeds": len(ok), "A": float(np.mean([o["A"] for o in ok]))}
    return {"clock_h": clock, "arm_h": arm}


def run_jobs(per_seed, nm, hp, pre, n_mc, workers):
    """per_seed: {seed: (mu, reg, t, i_arm, t_take)} for one case and kind."""
    jobs = []
    for seed, (mu, reg, t, i_arm, t_take) in per_seed.items():
        others = [(m, a) for s, (m, _, _, a, _) in per_seed.items() if s != seed]
        jobs.append((seed, mu, others, nm, reg, t, i_arm, t_take, hp, pre, n_mc))
    rows = []
    with ProcessPoolExecutor(workers) as ex:
        for fu in as_completed([ex.submit(seed_info, j) for j in jobs]):
            seed, row = fu.result()
            rows.append(row)
            print("seed", seed, json.dumps(row["clock"][3]), flush=True)
    return summarize(rows, ["A_mc", "B", "C"])


def stage_f1f7(out: Path):
    cols, fits, nmods, _ = mlb.prepare_bound()
    result = json.loads(out.read_text()) if out.is_file() else {}
    result["_lead_s"] = [LEAD_LOW, LEAD_HIGH]
    cases = {"F1 pack V": "F1", "F7 all nodes": "F7"}
    per = {(name, kind): {} for name in cases for kind in ("own", "sw")}
    for name, fault in cases.items():
        model, sel = mlb.case_columns(cols, name)
        seeds = [int(p.name.split("_")[1]) for p in sorted(mlb.FORCED[fault].glob("seed_*"))
                 if (mlb.NONE / p.name).is_dir()]
        with ProcessPoolExecutor(4) as ex:
            for fu in as_completed([ex.submit(mlb.pair, (fault, s)) for s in seeds]):
                _, seed, pr = fu.result()
                if pr is None:
                    continue
                vn = pr["n"]
                t_take = SeedData(mlb.NONE / f"seed_{seed:05d}").t_take_s(mlb.VEH)
                i_arm = int(np.searchsorted(vn["t"], pr["t_arm"]))
                rf = mlb.residuals(pr["f"], fits, cols, model)
                rn = mlb.residuals(vn, fits, cols, model)
                for kind in ("own", "sw"):
                    per[(name, kind)][seed] = ((rf[kind] - rn[kind])[:, sel], vn["reg"],
                                               vn["t"], i_arm, t_take)
        for kind in ("own", "sw"):
            summ = run_jobs(per[(name, kind)], nmods[(name, kind)], mlb.HP, mlb.PRE, 2000, 4)
            result.setdefault(name, {})[kind] = summ
            print(name, kind, json.dumps(summ), flush=True)
            out.write_text(json.dumps(result, indent=1))


def stage_nn(out: Path, faults: list[str]):
    result = json.loads(out.read_text()) if out.is_file() else {}
    result["_lead_s"] = [LEAD_LOW, LEAD_HIGH]
    for fault in faults:
        base, cols, fits, nmods, _, forced = mlb.prepare_nn(fault)
        for prof, batch in forced.items():
            seeds = sorted(int(p.name.split("_")[1]) for p in (mlb.BATCHES / batch).glob("seed_*")
                           if (p / "manifest.json").is_file() and (mlb.NONE / p.name).is_dir())
            per = {"own": {}, "sw": {}}
            with ProcessPoolExecutor(4) as ex:
                for fu in as_completed([ex.submit(mlb.nn_pair, (base, batch, s))
                                        for s in seeds[:mlb.NN_SEEDS]]):
                    seed, pr = fu.result()
                    if pr is None:
                        continue
                    t_take = SeedData(mlb.NONE / f"seed_{seed:05d}").t_take_s(pr["vehicle"])
                    rf = mlb.nn_resid(pr["f"], fits, cols)
                    rn = mlb.nn_resid(pr["n"], fits, cols)
                    t = np.asarray(pr["t_grid"], dtype=np.float64)
                    i_arm = int(np.searchsorted(t, pr["t_arm"]))
                    for kind in per:
                        per[kind][seed] = (rf[kind] - rn[kind], pr["n"]["reg"], t, i_arm, t_take)
            for kind in per:
                summ = run_jobs(per[kind], nmods[kind], mlb.NN_HP, mlb.NN_PRE, 1000, 3)
                result.setdefault(fault, {}).setdefault(prof, {})[kind] = summ
                print(fault, prof, kind, json.dumps(summ), flush=True)
                out.write_text(json.dumps(result, indent=1))


# ---------------------------------------------------------------- D: the spec's fault model
# The signature is B_tau(t) theta: a basis from the fault catalog's model and the vehicle's own
# (fault-free run's) telemetry, with theta ~ N(theta_bar, P) around the catalog's magnitude. The
# catalog's profiles (step, ramp over t_r) enter as a mixture with the onset. Nothing comes from
# a faulted run. Telemetry is taken from the fault-free run for both hypotheses; the fault itself
# barely moves the current, field direction, sunlit flag or commanded torque used here.
REL_SD = 0.25  # prior spread of a magnitude the catalog fixes


def catalog(fault: str):
    import yaml

    for name in ("faults.yaml", "faults_extended.yaml"):
        table = yaml.safe_load((Path(mlb.PARAMS_DIR) / name).read_text())
        if fault in table:
            return table[fault]
    raise KeyError(fault)


def shape(profile: str, lag_s, t_r_s):
    """0 before onset; 1 after for a step, rising linearly to 1 over t_r for a ramp."""
    lag = np.asarray(lag_s, dtype=np.float64)
    if profile == "step":
        return (lag >= 0).astype(np.float64)
    return np.clip(lag / t_r_s, 0.0, 1.0) * (lag >= 0)


def gnss_filter_response(seed: int, sat: str, t, cands: dict, warmup_s=7200.0):
    """The onboard filter's own response to the catalog's position offset: fix minus solution
    with the offset on every axis from each candidate onset, minus the same without it, on the
    fault-free fixes (the filter is near linear in its fixes, so this is what the filter does to
    the offset whatever the fixes). {(profile, onset): (n, 3)} [m] per metre of offset."""
    from expand3.env.frames import eci_to_ecef
    from expand3.params import ParamView, load_params
    from expand3.timebase import draw_seed
    from expand3.vehicle.nav import nav_model, navigate
    params = load_params(Path(mlb.PARAMS_DIR))
    view = ParamView(params, sat)
    draws = draw_seed(params, seed)
    pole = np.asarray(eci_to_ecef(draws.epoch_utc, np.asarray(t[:1]))[0, 2], dtype=np.float64)
    model = nav_model(params, sat, pole)
    m = SeedData(mlb.NONE / f"seed_{seed:05d}").measurements(sat)
    r = np.stack([m[f"gnss_r_{a}_km_meas"] for a in "xyz"], axis=1)
    v = np.stack([m[f"gnss_v_{a}_km_s_meas"] for a in "xyz"], axis=1)
    first = min(int(c[0]) for c in cands.values())
    fix = np.flatnonzero(np.isfinite(r[:, 0]) & (t >= t[first] - warmup_s))
    ts = t[fix]
    no_cmd = (ts[:1], np.zeros((1, 3)))
    base = navigate(view, model, ts, r[fix], v[fix], *no_cmd)
    _GNSS.update(view=view, model=model, ts=ts, r=r[fix], v=v[fix], no_cmd=no_cmd, base=base,
                 t=t, fix=fix, t_r=float(catalog("gnss_jump")["t_r_s"]))
    keys = [(prof, int(c)) for prof, cs in cands.items() for c in cs]
    with ProcessPoolExecutor(GNSS_WORKERS) as ex:      # forked: the workers inherit _GNSS
        return dict(zip(keys, ex.map(_gnss_one, keys, chunksize=8), strict=True))


GNSS_WORKERS = 8
_GNSS: dict = {}


def _gnss_one(key):
    from expand3.units import M_PER_KM
    from expand3.vehicle.nav import navigate
    g = _GNSS
    prof, c = key
    off = shape(prof, g["ts"] - g["t"][c], g["t_r"])[:, None] * np.ones((1, 3)) / M_PER_KM
    sol = navigate(g["view"], g["model"], g["ts"], g["r"] + off, g["v"], *g["no_cmd"])
    resp = np.zeros((len(g["t"]), 3))
    resp[g["fix"]] = (off - (sol.r_km - g["base"].r_km)) * M_PER_KM
    return resp


def thermal_basis(t_tick, sun_tick, onsets_tick, cols, step):
    """F7 at the MC grid: the linearized network's response at each node column to a unit heat
    step at bus_px (constant) and to a unit heat at bus_px while sunlit, from each onset, and the
    catalog's prior for the two amplitudes [W]."""
    from expand3.params import ParamView, load_params
    from expand3.vehicle.thermal import Thermal
    cat = catalog("F7")
    net = Thermal(ParamView(load_params(Path(mlb.PARAMS_DIR)), mlb.VEH)).network()
    i = net.names.index("bus_px")
    t_ref = 290.0
    a = net.linearized(t_ref)
    dt = float(t_tick[1] - t_tick[0])
    m = float(cat["m"])
    d_alpha = min(net.alpha[i] * m, 1.0) - net.alpha[i]
    d_eps = min(net.eps[i] * m, 1.0) - net.eps[i]
    scale = (net.R_E_km / (net.R_E_km + 500.0)) ** 2
    emit = d_eps * net.area_rad[i] * net.sigma * t_ref**4
    ir = d_eps * net.area_src[i] * net.q_IR * scale * net.view[i]
    alb = d_alpha * net.area_src[i] * net.a_alb * net.S * scale
    prior_mean = np.array([ir - emit, 0.0])
    prior_sd = np.array([0.5 * abs(ir - emit), alb])
    idx = [net.names.index(c.removeprefix("T_").removesuffix("_K_meas")) for c in cols]
    n = len(t_tick)
    out = {}
    for c in onsets_tick:
        resp = np.zeros((n, len(cols), 2))
        for j, u in enumerate((np.ones(n), sun_tick)):
            x = np.zeros(len(net.names))
            for k in range(c, n):
                x = x + dt * (-a @ x)
                x[i] += dt * u[k] / net.C[i]
                resp[k, :, j] = x[idx]
        out[c] = resp[::step]
    return out, prior_mean, prior_sd


def comps_simple(fault, t, i_arm, t_take, tele):
    """Mixture components (onset sample, weight, mean (n, K), devs (n, K, r)) for the faults
    whose signature is a catalog magnitude times a shape and the telemetry."""
    cat = catalog(fault)
    t_r = float(cat.get("t_r_s", 0.0))
    profiles = cat.get("shapes", [cat["profile"]])
    sets = cand_sets(t, t_take, profiles)
    comps = []
    for prof, cands in sets.items():
        for c in cands:
            lag = t - t[c]
            if fault == "F1":
                theta = float(cat["m"] - 1.0) * tele["R0"]
                b = (tele["amps"] * shape(prof, lag, t_r))[:, None, None]       # K = 1, q = 1
            elif fault == "F4":
                theta = float(cat["m"] - 1.0) * tele["k"]
                b = np.zeros((len(t), 4, 1))
                b[:, tele["wheel"], 0] = tele["u"] * shape(prof, lag, t_r)
            elif fault == "gyro_bias":
                theta = float(cat["set_to"]) / tele["unit"]
                b = shape(prof, lag, t_r)[:, None, None] * np.eye(3)[None]
            elif fault == "mag_bias":
                theta = float(cat["set_to"])
                sh = shape(prof, lag, t_r)[:, None]
                b = np.zeros((len(t), 4, 3))
                b[:, :3, :] = sh[:, :, None] * np.eye(3)[None]
                b[:, 3, :] = sh * tele["bhat"]
            elif fault == "gnss_jump":
                theta = float(cat["set_to"])
                b = tele["gnss_resp"][(prof, int(c))][:, :, None]
            mean = theta * b.sum(axis=2)
            devs = REL_SD * abs(theta) * b
            comps.append((int(c), 1.0 / (len(profiles) * len(cands)), prof, mean, devs))
    return comps


def seed_info_d(job):
    """Per clock time: A (closed form and Monte Carlo) and D, the catalog-model mixture, with
    Monte Carlo standard errors; A at the arm-relative horizons; and how much of the whitened
    oracle signature the true component's span holds (`capture`, at the last clock time)."""
    seed, mu, comps, true_prof, nm, reg, t, i_arm, t_take, hp, pre, n_mc = job
    n = len(mu)
    ends = clock_ends(t, t_take)
    hab = [i_arm + h if i_arm + h <= n else None for h in hp]
    i_end = max([e for e in [*ends, *hab] if e is not None], default=i_arm + 1)
    c0 = min(c for c, *_ in comps)
    idx = np.arange(max(0, c0 - pre), i_end)
    fin = np.isfinite(mu[idx])
    rows = fin.any(axis=1)
    ii, fin = idx[rows], fin[rows]
    keep = fin.reshape(-1)
    cum = np.concatenate([[0], np.cumsum(fin.sum(axis=1))])
    cov = mlb.cov_window(nm, reg, ii)[np.ix_(keep, keep)]
    jit = 1e-9 * np.mean(np.diag(cov))
    L = linalg.cholesky(cov + jit * np.eye(len(cov)), lower=True)
    del cov
    flat = lambda a: np.nan_to_num(a[ii].reshape(len(ii) * a.shape[1], -1)[keep])  # noqa: E731
    cols = [np.nan_to_num(mu[ii].reshape(-1)[keep])[:, None]]
    spans = []
    for _, _, _, mean, devs in comps:
        start = sum(x.shape[1] for x in cols)
        cols += [flat(mean[:, :, None]), flat(devs)]
        spans.append((start, devs.shape[2]))
    v = linalg.solve_triangular(L, np.hstack(cols), lower=True)
    del L, cols
    vt_all = v[:, 0]
    true_c = max((c for c, _, p, *_ in comps if p == true_prof and c <= i_arm), default=c0)
    rng = np.random.default_rng(seed)
    eps = rng.standard_normal((len(v), n_mc))
    pos = lambda e: int(cum[np.searchsorted(ii, e)])  # noqa: E731
    arm = []
    for e in hab:
        d2 = float(vt_all[:pos(e)] @ vt_all[:pos(e)]) if e is not None else None
        arm.append(None if d2 is None else {"d2": d2, "A": HY - float(sm.h_gauss(PI, d2))})
    clock, capture = [], None
    for h_end in ends:
        if h_end is None:
            clock.append(None)
            continue
        p = pos(h_end)
        vt = vt_all[:p]
        d2 = float(vt @ vt)
        allowed = [j for j, (c, *_) in enumerate(comps) if c < h_end]
        w_rest = sum(comps[j][1] for j in range(len(comps)) if comps[j][0] >= h_end)
        log_rest = np.log(w_rest) if w_rest > 0 else None
        logw = np.log([comps[j][1] for j in allowed])
        lam_a, lam_d = [], []
        for cls in (1, 0):
            w = eps[:p] + (vt[:, None] if cls else 0.0)
            lam_a.append(vt @ w - 0.5 * d2)
            if not allowed:
                lam_d.append(np.zeros(n_mc))
                continue
            ww = np.sum(w * w, axis=0)
            ll = []
            for j in allowed:
                s0, r = spans[j]
                m = v[:p, s0]
                u = v[:p, s0 + 1: s0 + 1 + r]
                e = w - m[:, None]
                g = np.eye(r) + u.T @ u
                ue = u.T @ e
                cg = linalg.cho_factor(g)
                quad = np.sum(ue * linalg.cho_solve(cg, ue), axis=0)
                logdet = 2.0 * np.sum(np.log(np.diag(cg[0])))
                ll.append(0.5 * (ww - np.sum(e * e, axis=0) + quad - logdet))
            lam_d.append(mix(ll, logw, log_rest))
        row = {"d2": d2, "armed": bool(i_arm < h_end), "A": HY - float(sm.h_gauss(PI, d2))}
        put(row, "A_mc", *lam_a)
        put(row, "D", *lam_d)
        clock.append(row)
        jt = next(j for j, (c, _, pr, *_) in enumerate(comps) if c == true_c and pr == true_prof)
        s0, r = spans[jt]
        basis = v[:p, s0:s0 + 1 + r]
        if d2 > 0:
            proj = basis @ np.linalg.lstsq(basis, vt, rcond=None)[0]
            capture = float(proj @ proj / d2)
    return seed, {"clock": clock, "arm": arm}, capture


def run_d(per_seed, nm, hp, pre, n_mc, workers):
    rows, caps = [], []
    with ProcessPoolExecutor(workers) as ex:
        futs = [ex.submit(seed_info_d, (seed, mu, comps, prof, nm, reg, t, i_arm, t_take, hp,
                                        pre, n_mc))
                for seed, (mu, comps, prof, reg, t, i_arm, t_take) in per_seed.items()]
        for fu in as_completed(futs):
            seed, row, cap = fu.result()
            rows.append(row)
            caps.append(cap)
            print("seed", seed, "capture", cap, json.dumps(row["clock"][3]), flush=True)
    summ = summarize(rows, ["A_mc", "D"])
    good = [c for c in caps if c is not None]
    summ["capture_median"] = float(np.median(good)) if good else None
    summ["capture_min"] = float(np.min(good)) if good else None
    return summ


def stage_d(out: Path, faults: list[str]):
    from expand3.detect.features import sunlit
    from expand3.detect.mcdnn import GYRO_UNIT_RAD_S
    from expand3.params import ParamView, load_params
    params = load_params(Path(mlb.PARAMS_DIR))
    result = json.loads(out.read_text()) if out.is_file() else {}
    for fault in faults:
        if fault in ("F1", "F7"):
            cols, fits, nmods, _ = mlb.prepare_bound()
            name = "F1 pack V" if fault == "F1" else "F7 all nodes"
            model, sel = mlb.case_columns(cols, name)
            tcols = [cols[model][sm.BUS[mlb.VEH]][j] for j in sel]
            seeds = [int(p.name.split("_")[1]) for p in sorted(mlb.FORCED[fault].glob("seed_*"))
                     if (mlb.NONE / p.name).is_dir()]
            per = {"own": {}, "sw": {}}
            with ProcessPoolExecutor(4) as ex:
                for fu in as_completed([ex.submit(mlb.pair, (fault, s)) for s in seeds]):
                    _, seed, pr = fu.result()
                    if pr is None:
                        continue
                    vn = pr["n"]
                    nd = SeedData(mlb.NONE / f"seed_{seed:05d}")
                    t_take = nd.t_take_s(mlb.VEH)
                    m = nd.measurements(mlb.VEH)
                    t = vn["t"]
                    i_arm = int(np.searchsorted(t, pr["t_arm"]))
                    if fault == "F1":
                        tele = {"amps": np.nan_to_num(m["pack_i_A_meas"][::mlb.STEP]),
                                "R0": ParamView(params, mlb.VEH).get("eps.R_pack_ohm")}
                        comps = comps_simple("F1", t, i_arm, t_take, tele)
                    else:
                        dtk = float(m["t_s"][1] - m["t_s"][0])
                        stride = max(1, round(CAND_S / (dtk * mlb.STEP)))
                        cands = np.flatnonzero((t >= t_take - LEAD_HIGH)
                                               & (t <= t_take - LEAD_LOW))[::stride]
                        resp, pm, psd = thermal_basis(m["t_s"], np.nan_to_num(sunlit(m, mlb.CFG)),
                                                      [int(c) * mlb.STEP for c in cands], tcols,
                                                      mlb.STEP)
                        comps = []
                        for c in cands:
                            b = resp[int(c) * mlb.STEP][: len(t)]
                            comps.append((int(c), 1.0 / len(cands), "step", b @ pm,
                                          b * psd[None, None, :]))
                    rf = mlb.residuals(pr["f"], fits, cols, model)
                    rn = mlb.residuals(vn, fits, cols, model)
                    for kind in per:
                        per[kind][seed] = ((rf[kind] - rn[kind])[:, sel], comps,
                                           catalog(fault)["profile"], vn["reg"], t, i_arm,
                                           t_take)
                    print("prepared", fault, seed, flush=True)
            for kind in per:
                res = run_d(per[kind], nmods[(name, kind)], mlb.HP, mlb.PRE, 2000, 4)
                result.setdefault(fault, {})[kind] = res
                print(fault, kind, json.dumps(res), flush=True)
                out.write_text(json.dumps(result, indent=1))
            continue
        base, cols, fits, nmods, _, forced = mlb.prepare_nn(fault)
        for prof, batch in forced.items():
            seeds = sorted(int(p.name.split("_")[1]) for p in (mlb.BATCHES / batch).glob("seed_*")
                           if (p / "manifest.json").is_file() and (mlb.NONE / p.name).is_dir())
            per = {"own": {}, "sw": {}}
            with ProcessPoolExecutor(4) as ex:
                for fu in as_completed([ex.submit(mlb.nn_pair, (base, batch, s))
                                        for s in seeds[:mlb.NN_SEEDS]]):
                    seed, pr = fu.result()
                    if pr is None:
                        continue
                    nd = SeedData(mlb.NONE / f"seed_{seed:05d}")
                    t_take = nd.t_take_s(pr["vehicle"])
                    t = np.asarray(pr["t_grid"], dtype=np.float64)
                    i_arm = int(np.searchsorted(t, pr["t_arm"]))
                    tele = {}
                    if fault == "gyro_bias":
                        tele["unit"] = GYRO_UNIT_RAD_S
                    elif fault == "mag_bias":
                        m = nd.measurements(pr["vehicle"])
                        bb = np.stack([m[f"mag_{a}_nT_meas"] for a in "xyz"], axis=1)
                        tele["bhat"] = np.nan_to_num(bb / np.linalg.norm(bb, axis=1,
                                                                         keepdims=True))
                    elif fault == "F4":
                        cat = catalog("F4")
                        wheel = int(cat["param"].split("[")[1].rstrip("]"))
                        u = np.zeros(len(t))
                        n_w = len(ParamView(params, pr["vehicle"]).array("wheels.k"))
                        # local = [u | h_prev]; the residual's change is (k' - k) u' with u'
                        # the command under the fault, an input the detector sees
                        local_u = pr["f"]["own"][:, -2 * n_w:-n_w]
                        u[pr["f"]["tick"]] = local_u[:, wheel]
                        tele.update(u=u, wheel=wheel, k=ParamView(params, pr["vehicle"]).array(
                            "wheels.k")[wheel])
                    elif fault == "gnss_jump":
                        cat = catalog(fault)
                        tele["gnss_resp"] = gnss_filter_response(
                            seed, pr["vehicle"], t,
                            cand_sets(t, t_take, cat.get("shapes", [cat["profile"]])))
                    comps = comps_simple(fault, t, i_arm, t_take, tele)
                    rf = mlb.nn_resid(pr["f"], fits, cols)
                    rn = mlb.nn_resid(pr["n"], fits, cols)
                    for kind in per:
                        per[kind][seed] = (rf[kind] - rn[kind], comps, prof, pr["n"]["reg"], t,
                                           i_arm, t_take)
            for kind in per:
                res = run_d(per[kind], nmods[kind], mlb.NN_HP, mlb.NN_PRE, 1000, 3)
                result.setdefault(fault, {}).setdefault(prof, {})[kind] = res
                print(fault, prof, kind, json.dumps(res), flush=True)
                out.write_text(json.dumps(result, indent=1))


if __name__ == "__main__":
    if sys.argv[1] == "f1f7":
        stage_f1f7(Path(sys.argv[2]))
    elif sys.argv[1] == "nn":
        stage_nn(Path(sys.argv[2]), sys.argv[3].split(","))
    elif sys.argv[1] == "d":
        stage_d(Path(sys.argv[2]), sys.argv[3].split(","))
