"""Linear oracle bound for the MC dropout detectors, against what they achieve.

For F1 (`mcd_eps`) and F7 (`mcd_thermal`), a ridge regression gets exactly the inputs of the MC
dropout network: the same stride-10 grid (5 min), the same 24-step window, and the same features
(`McdEps.series`, `McdThermal.series` for one vehicle; `McdMultiEpsSig.series`,
`McdMultiThermalSig.series` for the instantaneous multi-satellite form with the peers' measured
signals). Its miss is the residual. With an oracle signature (faulted minus fault-free run of the
same seed), the Gaussian information of that residual, swarm_mi.py's method extended to a vector of
channels, bounds a detector that models the nominal signal linearly from those inputs.

The information the MC detectors achieve is H(y) - cross-entropy of their fault posterior
(`detect/posterior_*_fresh/posterior.csv`), with y = fault on SAT-2 since its arm against no
fault on SAT-2, at the same prior and horizons.

Usage (conda activate orca; batches under $ORCA_BATCHES, default ~/orca-batches):
  python scripts/mc_linear_bound.py bound OUT.json      linear bound (gyro/none, m9_forced F1/F7)
  python scripts/mc_linear_bound.py achieved OUT.json   MC posteriors (m8_m10_combined)
  python scripts/mc_linear_bound.py nn OUT.json FAULT,...           MLP detectors (NN table)
  python scripts/mc_linear_bound.py nn_achieved OUT.json FAULT,...  their saved posteriors
"""

from __future__ import annotations

import json
import os
import sys
from concurrent.futures import ProcessPoolExecutor, as_completed
from pathlib import Path

import numpy as np
import pandas as pd
from scipy import linalg, optimize

sys.path.insert(0, str(Path(__file__).resolve().parent))
import swarm_mi as sm

from expand3.detect.data import SeedData
from expand3.detect.features import node_columns, sunlit
from expand3.detect.mcdmulti import McdMultiEpsSig
from expand3.detect.mcdrop import McdEps, _windows

BATCHES = Path(os.environ.get("ORCA_BATCHES", "~/orca-batches")).expanduser()
NONE = BATCHES / "gyro" / "none"
FORCED = {"F1": BATCHES / "m9_forced" / "F1", "F7": BATCHES / "m9_forced" / "F7"}
COMBINED = BATCHES / "m8_m10_combined"
PARAMS_DIR = str(Path(__file__).resolve().parents[1] / "params")
CFG = sm.CFG
STEP, LAGS = CFG.mcd_stride, CFG.mcd_lags
DT = sm.DT * STEP                       # 300 s
FIT, VAL, EVAL = range(0, 30), range(30, 35), range(35, 70)
ALPHAS = (1e-4, 1e-3, 1e-2, 1e-1, 1.0)  # ridge penalty on the correlation scale
PRE = int(sm.PRE_S / DT)                # 72 samples before arm
HP = [int(h * 3600 / DT) for h in sm.HORIZONS_H]
LMAX = 360                              # 30 h of lags
PI = sm.PI
VEH = "SAT-2"                           # F1 and F7 are on SAT-2
V_COL = "pack_v_V_meas"


# ---------------------------------------------------------------- inputs
def views(batch: Path, seed: int, sats=None):
    """Per vehicle: own and swarm windowed inputs (float32, flattened), targets, regimes.
    Columns: own = [voltage inputs | context], swarm = [voltage inputs | multi view]; the
    thermal models use the block after the voltage inputs (`McdThermal` has no such inputs)."""
    d = SeedData(batch / f"seed_{seed:05d}")
    me, ms = McdEps(CFG, PARAMS_DIR), McdMultiEpsSig(CFG, PARAMS_DIR)
    out = {}
    for sat in sats or d.sat_ids:
        t, xo, yv, _ = me.series(d, sat)
        _, xs, _, _ = ms.series(d, sat)
        m = d.measurements(sat)
        yt = {c: m[c][::STEP] for c in node_columns(m)}
        n = len(t)
        rows, start = np.arange(n), np.zeros(n, dtype=int)
        wo = _windows(np.nan_to_num(xo), rows, start, LAGS).reshape(n, -1)
        ws = _windows(np.nan_to_num(xs), rows, start, LAGS).reshape(n, -1)
        reg = sm.regimes(m, sunlit(m, CFG))[::STEP]
        y = {V_COL: yv[V_COL], **yt}
        out[sat] = dict(t=t, own=wo, sw=ws, y=y, reg=reg, bus=sm.BUS[sat])
    return seed, out


N_VOLT = 3  # `_voltage_inputs`: current, SoC estimate, battery temperature


def design(v, model, kind):
    """Rows of the design matrix for a target model. The window is lag-major, each lag holding
    [voltage inputs | features]; eps uses all of it, thermal drops the voltage inputs at every
    lag (`McdThermal` and `McdMultiThermalSig` have none)."""
    x = v[kind]
    if model == "eps":
        return x
    n = len(x)
    return x.reshape(n, LAGS, -1)[:, :, N_VOLT:].reshape(n, -1)


# ---------------------------------------------------------------- ridge
class Acc:
    """Sums for a ridge fit on standardized columns, several targets at once."""

    def __init__(self):
        self.n = 0
        self.sx = self.sxx = self.sy = self.sxy = self.syy = None

    def add(self, x, y):
        ok = np.all(np.isfinite(y), axis=1)
        x, y = x[ok].astype(np.float64), y[ok]
        if self.sx is None:
            p, k = x.shape[1], y.shape[1]
            self.sx, self.sxx = np.zeros(p), np.zeros((p, p))
            self.sy, self.sxy, self.syy = np.zeros(k), np.zeros((p, k)), np.zeros(k)
        self.n += len(x)
        self.sx += x.sum(0)
        self.sxx += x.T @ x
        self.sy += y.sum(0)
        self.sxy += x.T @ y
        self.syy += (y * y).sum(0)

    def __iadd__(self, o):
        for a in ("sx", "sxx", "sy", "sxy", "syy"):
            mine = getattr(self, a)
            setattr(self, a, getattr(o, a).copy() if mine is None else mine + getattr(o, a))
        self.n += o.n
        return self


class RidgeFit:
    def __init__(self, acc: Acc):
        n = acc.n
        self.mx, self.my = acc.sx / n, acc.sy / n
        cxx = acc.sxx / n - np.outer(self.mx, self.mx)
        sd = np.sqrt(np.clip(np.diag(cxx), 0, None))
        self.sd = np.where(sd > 1e-9 * max(sd.max(), 1e-300), sd, np.inf)
        self.c = cxx / np.outer(self.sd, self.sd)
        self.cxy = (acc.sxy / n - np.outer(self.mx, self.my)) / self.sd[:, None]
        self.lam, self.V = linalg.eigh(self.c)
        self.vc = self.V.T @ self.cxy

    def coef(self, alpha):
        """(p, k) coefficients on the raw columns for one penalty per target."""
        alpha = np.broadcast_to(np.asarray(alpha, float), (self.cxy.shape[1],))
        b = self.V @ (self.vc / (np.clip(self.lam, 0, None)[:, None] + alpha[None, :]))
        return b / self.sd[:, None]

    def predict(self, x, beta):
        return self.my + (x - self.mx) @ beta


def fit_models(cols):
    """Ridge per (model, kind, bus), penalty per target chosen on VAL, refit on FIT + VAL."""
    accs, val = {}, {}
    with ProcessPoolExecutor(4) as ex:
        bus_sats = [s for s in sm.SATS if sm.BUS[s] == sm.BUS[VEH]]
        futs = [ex.submit(views, NONE, s, bus_sats) for s in [*FIT, *VAL]]
        for f in as_completed(futs):
            seed, vs = f.result()
            for _sat, v in vs.items():
                for model, tc in cols.items():
                    y = np.stack([v["y"][c] for c in tc[v["bus"]]], axis=1)
                    for kind in ("own", "sw"):
                        key = (model, kind, v["bus"])
                        x = design(v, model, kind)
                        if seed in VAL:
                            val.setdefault(key, []).append((x.astype(np.float32), y))
                        else:
                            accs.setdefault(key, Acc()).add(x, y)
            print("fit seed", seed, flush=True)
    fits = {}
    for key, acc in accs.items():
        rf = RidgeFit(acc)
        errs = []
        for a in ALPHAS:
            b = rf.coef(a)
            e = sum(np.nansum((y - rf.predict(x.astype(np.float64), b)) ** 2, axis=0)
                    for x, y in val[key])
            errs.append(e)
        best = np.array(ALPHAS)[np.argmin(np.array(errs), axis=0)]
        full = Acc()
        full += acc
        for x, y in val[key]:
            full.add(x, y)
        rf = RidgeFit(full)
        fits[key] = dict(fit=rf, beta=rf.coef(best), alpha=best.tolist())
        print("ridge", key, "alpha", best.tolist(), flush=True)
    return fits


def residuals(v, fits, cols, model):
    """{'own': (n, K), 'sw': (n, K)} residuals of a vehicle's targets for one model."""
    tc = cols[model][v["bus"]]
    y = np.stack([v["y"][c] for c in tc], axis=1)
    out = {}
    for kind in ("own", "sw"):
        f = fits[(model, kind, v["bus"])]
        out[kind] = y - f["fit"].predict(design(v, model, kind).astype(np.float64), f["beta"])
    return out


# ---------------------------------------------------------------- noise model, vector form
def cross_corr(zs, lmax):
    """R[l + lmax, a, b] = corr(z_a(t), z_b(t + l)) for l in -lmax..lmax, pooled over seeds with
    missing samples masked, tapered and projected so every block-Toeplitz matrix built from it is
    positive semidefinite (non-negative cross-spectral matrix at every frequency)."""
    k = zs[0].shape[1]
    num = np.zeros((2 * lmax + 1, k, k))
    den = np.zeros((2 * lmax + 1, k, k))
    lags = np.arange(-lmax, lmax + 1)
    for z in zs:
        m = np.isfinite(z).astype(float)
        v = np.nan_to_num(z)
        nfft = 1 << int(np.ceil(np.log2(2 * len(z))))
        fv, fm = np.fft.rfft(v, nfft, axis=0), np.fft.rfft(m, nfft, axis=0)
        cv = np.fft.irfft(np.conj(fv)[:, :, None] * fv[:, None, :], nfft, axis=0)
        cm = np.fft.irfft(np.conj(fm)[:, :, None] * fm[:, None, :], nfft, axis=0)
        num += cv[lags % nfft]
        den += cm[lags % nfft]
    r = num / np.maximum(den, 1.0)
    d0 = np.sqrt(np.clip(np.diag(r[lmax]), 1e-300, None))
    r /= np.outer(d0, d0)[None]
    al = np.abs(lags)
    taper = np.where(al < lmax / 2, 1.0, 0.5 * (1 + np.cos(np.pi * (al - lmax / 2) / (lmax / 2))))
    r *= taper[:, None, None]
    circ = np.concatenate([r[lmax:], r[:lmax]], axis=0)  # lags 0..lmax, -lmax..-1
    s = np.fft.fft(circ, axis=0)
    s = 0.5 * (s + np.conj(np.transpose(s, (0, 2, 1))))
    w, u = np.linalg.eigh(s)
    w = np.maximum(w, 1e-6 * w.max())
    s = (u * w[:, None, :]) @ np.conj(np.transpose(u, (0, 2, 1)))
    circ = np.fft.ifft(s, axis=0).real
    r = np.concatenate([circ[-lmax:], circ[:lmax + 1]], axis=0)
    d0 = np.sqrt(np.diag(r[lmax]))
    return r / np.outer(d0, d0)[None]


def noise_model(series, regs, lmax=None):
    """Regime spreads (within-seed), cross-correlation and the per-seed offset covariance of a
    vector residual. `series` is a list of (n, K) arrays over seeds."""
    k = series[0].shape[1]
    dm = [x - np.nanmean(x, axis=0) for x in series]
    cat, rc = np.concatenate(dm), np.concatenate(regs)
    sd = np.full((len(sm.REGIMES), k), np.nan)
    for g in range(len(sm.REGIMES)):
        sel = rc == g
        if sel.sum() > 50:
            sd[g] = np.nanstd(cat[sel], axis=0)
    sd = np.where(np.isfinite(sd), sd, np.nanmax(sd, axis=0))
    zs = [x / sd[g] for x, g in zip(dm, regs, strict=True)]
    r = cross_corr(zs, LMAX if lmax is None else lmax)
    means = np.array([np.nanmean(x, axis=0) for x in series])
    sbar = np.sqrt(np.nanmean(cat ** 2, axis=0))
    lr = np.outer(sbar, sbar) * r.sum(axis=0)          # long-run covariance of one sample
    lr = 0.5 * (lr + lr.T)
    nn = np.array([np.isfinite(x).all(axis=1).sum() for x in series])
    off = np.cov(means.T).reshape(k, k) - lr * np.mean(1.0 / nn)
    w, u = np.linalg.eigh(off)
    off = (u * np.maximum(w, 0)) @ u.T
    return dict(sd=sd, r=r, off=off)


def cov_window(nm, reg, idx):
    """Time-major covariance of the K-vector at sample indices idx: (len(idx) K) square."""
    n, k = len(idx), nm["r"].shape[1]
    lm = (nm["r"].shape[0] - 1) // 2
    lag = np.clip(idx[None, :] - idx[:, None], -lm, lm) + lm
    blk = nm["r"][lag]                                  # (n, n, k, k): corr(i, a; j, b)
    s = nm["sd"][reg[idx]]                              # (n, k)
    c = blk * s[:, None, :, None] * s[None, :, None, :]
    c = c.transpose(0, 2, 1, 3).reshape(n * k, n * k)
    return c + np.tile(nm["off"], (n, n))


# ---------------------------------------------------------------- bound
def pair(args):
    fault, seed = args
    fd = SeedData(FORCED[fault] / f"seed_{seed:05d}")
    if fd.vehicle != VEH or fd.t_arm_s is None:
        return fault, seed, None
    _, vf = views(FORCED[fault], seed, [VEH])
    _, vn = views(NONE, seed, [VEH])
    return fault, seed, dict(t_arm=fd.t_arm_s, f=vf[VEH], n=vn[VEH])


CASES = {  # name: (fault, model, target columns or None for every node)
    "F1 pack V": ("F1", "eps", [V_COL]),
    "F7 battery": ("F7", "thermal", ["T_battery_K_meas"]),
    "F7 core": ("F7", "thermal", ["T_bus_core_K_meas"]),
    "F7 bus_px": ("F7", "thermal", ["T_bus_px_K_meas"]),
    "F7 all nodes": ("F7", "thermal", None),
}


def prepare_bound():
    """Ridge fits on FIT/VAL and the residual noise models on EVAL, per case and kind."""
    bus = sm.BUS[VEH]
    probe = views(NONE, 0, [VEH])[1][VEH]
    cols = {"eps": {bus: [V_COL]},
            "thermal": {bus: sorted(c for c in probe["y"] if c.startswith("T_"))}}
    fits = fit_models(cols)
    # noise models on EVAL, the target vehicle only
    res = {m: {"own": [], "sw": []} for m in cols}
    regs = []
    with ProcessPoolExecutor(4) as ex:
        for f in as_completed([ex.submit(views, NONE, s, [VEH]) for s in EVAL]):
            seed, vs = f.result()
            v = vs[VEH]
            regs.append(v["reg"])
            for m in cols:
                r = residuals(v, fits, cols, m)
                for kind in r:
                    res[m][kind].append(r[kind])
            print("eval seed", seed, flush=True)
    result = {"_H_y_bits": float(sm.h2(PI)),
              "_alpha": {str(k): v["alpha"] for k, v in fits.items()}}
    nmods = {}
    for name, (_, m, tcols) in CASES.items():
        allc = cols[m][sm.BUS[VEH]]
        sel = [allc.index(c) for c in (tcols or allc)]
        for kind in ("own", "sw"):
            nmods[(name, kind)] = noise_model([x[:, sel] for x in res[m][kind]], regs)
        own, sw = (np.mean([np.nanvar(x[:, sel], axis=0) for x in res[m][k]])
                   for k in ("own", "sw"))
        result.setdefault(name, {})["resid_var_own_sw"] = [float(own), float(sw)]
    return cols, fits, nmods, result


def case_columns(cols, name):
    _, m, tcols = CASES[name]
    allc = cols[m][sm.BUS[VEH]]
    return m, [allc.index(c) for c in (tcols or allc)]


def stage_bound(out: Path):
    cols, fits, nmods, result = prepare_bound()
    jobs = [(f, int(p.name.split("_")[1])) for f in FORCED for p in sorted(FORCED[f].glob("seed_*"))
            if (NONE / p.name).is_dir()]
    per = {name: [] for name in CASES}
    with ProcessPoolExecutor(4) as ex:
        for fu in as_completed([ex.submit(pair, j) for j in jobs]):
            fault, seed, pr = fu.result()
            if pr is None:
                continue
            vf, vn = pr["f"], pr["n"]
            i_arm = int(np.searchsorted(vn["t"], pr["t_arm"]))
            for name, (cf, m, tcols) in CASES.items():
                if cf != fault:
                    continue
                allc = cols[m][sm.BUS[VEH]]
                sel = [allc.index(c) for c in (tcols or allc)]
                rf, rn = residuals(vf, fits, cols, m), residuals(vn, fits, cols, m)
                hab = [min(i_arm + h, len(vn["t"])) for h in HP]
                valid = [i_arm + h <= len(vn["t"]) for h in HP]
                idx = np.arange(max(0, i_arm - PRE), hab[-1])
                row = {"seed": seed}
                for kind in ("own", "sw"):
                    mu_full = (rf[kind] - rn[kind])[:, sel]
                    ok = np.all(np.isfinite(mu_full[idx]), axis=1)
                    ii = idx[ok]
                    hp = [int(np.searchsorted(ii, p)) * len(sel) for p in hab]
                    cov = cov_window(nmods[(name, kind)], vn["reg"], ii)
                    d2 = sm.d2_curve(mu_full[ii].reshape(-1), cov, hp)
                    row[kind] = [float(x) if ok_h else None
                                 for x, ok_h in zip(d2, valid, strict=True)]
                per[name].append(row)
            print("pair", fault, seed, flush=True)
    hy = float(sm.h2(PI))
    for name, rows in per.items():
        summ = {}
        for j, hh in enumerate(sm.HORIZONS_H):
            ok = [r for r in rows if r["own"][j] is not None]
            if not ok:
                continue
            io = [hy - sm.h_gauss(PI, r["own"][j]) for r in ok]
            isw = [hy - sm.h_gauss(PI, r["sw"][j]) for r in ok]
            summ[hh] = dict(n_seeds=len(ok), Ix=float(np.mean(io)), Ixs=float(np.mean(isw)),
                            dI=float(np.mean(isw) - np.mean(io)),
                            d2x=float(np.median([r["own"][j] for r in ok])),
                            d2e=float(np.median([r["sw"][j] for r in ok])))
        result[name]["h"] = summ
        print(name, json.dumps(summ), flush=True)
    out.write_text(json.dumps(result, indent=1, default=float))


# ---------------------------------------------------------------- achieved
POSTERIORS = {"single": "posterior_mcd_fresh", "single, matched filter": "posterior_mcd_mf_fresh",
              "multi, instantaneous": "posterior_mcdm_sig_fresh",
              "multi, store-and-forward": "posterior_mcdm_sig_comms_fresh"}


def labels(seed, batch=COMBINED):
    return json.loads((batch / f"seed_{seed:05d}" / "labels.json").read_text())


def _logit(p):
    p = np.clip(np.asarray(p, float), 1e-12, 1 - 1e-12)
    return np.log(p) - np.log1p(-p)


def ce_bits(p1, p0, a=1.0, b=0.0):
    """pi-weighted cross-entropy [bits] of P(y=1) after the map logit P -> a logit P + b."""
    z1, z0 = a * _logit(p1) + b, a * _logit(p0) + b
    return float(PI * np.mean(np.logaddexp(0, -z1)) + (1 - PI) * np.mean(np.logaddexp(0, z0))) \
        / np.log(2)


def recal(p1, p0):
    """Platt map (a, b), lightly shrunk toward the identity so a perfect split stays finite."""
    def obj(v):
        return ce_bits(p1, p0, *v) + 1e-3 * ((v[0] - 1) ** 2 + v[1] ** 2)
    return optimize.minimize(obj, [1.0, 0.0], method="Nelder-Mead").x


def cv_ce(p1, s1, p0, s0, k=5):
    """Cross-entropy with the Platt map fitted on the other folds (folds by seed mod k)."""
    p1, s1, p0, s0 = map(np.asarray, (p1, s1, p0, s0))
    c1, c0 = [], []
    for f in range(k):
        t1, t0 = s1 % k == f, s0 % k == f
        if not t1.any() and not t0.any():
            continue
        a, b = recal(p1[~t1], p0[~t0])
        c1 += list(np.logaddexp(0, -(a * _logit(p1[t1]) + b)))
        c0 += list(np.logaddexp(0, a * _logit(p0[t0]) + b))
    return float(PI * np.mean(c1) + (1 - PI) * np.mean(c0)) / np.log(2)


def take_end(batch: Path, seed: int, sat: str):
    d = SeedData(batch / f"seed_{seed:05d}")
    return d.t_take_s(sat), d.t_end_s


def at(g, t, t_end):
    """The latest posterior at or before t (causal), the prior PI before the first one (a
    sparse detector, such as the wheels' at slews, has seen nothing yet), None past the run."""
    if t > t_end:
        return None
    ts = g.t_s.to_numpy()
    k = int(np.searchsorted(ts, t, side="right")) - 1
    return PI if k < 0 else float(g.p.iloc[k])


def achieved_rows(series, lab, pos, neg, batch: Path, veh: str, full=False):
    """Information per horizon, from the causal posterior (`at`). Positives are read at
    arm + h. Negatives are read at the same time relative to their own take (`I_recal_cv`):
    the posterior carries the spec's onset prior, which rises toward each seed's take, so
    reading negatives at the same clock time (`I_recal_cv_clock`) lets the prior's timing
    alone tell the classes apart."""
    hy = float(sm.h2(PI))
    te = {s: take_end(batch, s, veh) for s in [*pos, *neg]}
    takes = {s: te[s][0] for s in te}
    ends = {s: te[s][1] for s in te}
    rows = {}
    for hh in sm.HORIZONS_H:
        p1, s1, times, rel = [], [], [], []
        for s in pos:
            g = series.get(s)
            t = lab[s]["t_arm_s"] + hh * 3600
            v = None if g is None else at(g, t, ends[s])
            if v is None or takes[s] is None:
                continue
            p1.append(v)
            s1.append(s)
            times.append(t)
            rel.append(t - takes[s])
        if len(p1) < 2:
            continue
        p0, s0, q0, r0 = [], [], [], []
        for s in neg:
            g = series.get(s)
            if g is None:
                continue
            for t, dr in zip(times, rel, strict=True):
                v = at(g, t, ends[s])
                if v is not None:
                    q0.append(v)
                    r0.append(s)
                if takes[s] is not None and (v := at(g, takes[s] + dr, ends[s])) is not None:
                    p0.append(v)
                    s0.append(s)
        row = dict(n_pos=len(p1), n_neg=len(p0), I_recal_cv=hy - cv_ce(p1, s1, p0, s0),
                   I_recal_cv_clock=hy - cv_ce(p1, s1, q0, r0),
                   median_p1=float(np.median(p1)))
        if full:
            row.update(I_raw=hy - ce_bits(p1, p0),
                       I_recal_insample=hy - ce_bits(p1, p0, *recal(p1, p0)),
                       frac_p0_gt_0p5=float(np.mean(np.array(p0) > 0.5)))
        rows[hh] = row
    return rows


def stage_achieved(out: Path):
    result = {"_H_y_bits": float(sm.h2(PI))}
    for form, sub in POSTERIORS.items():
        path = COMBINED / "detect" / sub / "posterior.csv"
        if not path.is_file():
            continue
        post = pd.read_csv(path)
        post = post[post.sat_id == VEH]
        seeds = sorted(post.seed.unique())
        lab = {s: labels(s) for s in seeds}
        for fault in ("F1", "F7"):
            pf = post[post.fault_id == fault]
            pos = [s for s in seeds
                   if lab[s].get("fault_id") == fault and lab[s].get("vehicle") == VEH
                   and lab[s].get("t_arm_s") is not None]
            neg = [s for s in seeds if lab[s].get("fault_id") in (None, "none")
                   or lab[s].get("vehicle") != VEH]
            series = {s: g.sort_values("t_s") for s, g in pf.groupby("seed")}
            rows = achieved_rows(series, lab, pos, neg, COMBINED, VEH, full=True)
            result.setdefault(fault, {})[form] = rows
            print(fault, form, json.dumps(rows), flush=True)
    out.write_text(json.dumps(result, indent=1, default=float))


# ---------------------------------------------------------------- MLP detectors (mcdnn)
NN = {  # fault: (detector, target columns used, forced batches by profile, posteriors, mix batch)
    "mag_bias": ("mcdn_mag", None,
                 {"step": "multisat/mag_bias_step", "ramp": "multisat/mag_bias_ramp"},
                 {"single": "posterior_single", "multi, instantaneous": "posterior_sig",
                  "multi, store-and-forward": "posterior_sig_comms"}, "multisat/mix"),
    "gnss_jump": ("mcdn_gnss", [0, 1, 2],
                  {"step": "multisat/gnss_jump_step", "ramp": "multisat/gnss_jump_ramp"},
                  {"single": "posterior_single", "multi, instantaneous": "posterior_sig",
                   "multi, store-and-forward": "posterior_sig_comms"}, "multisat/mix"),
    "gyro_bias": ("mcdn_gyro", None,
                  {"step": "gyro/gyro_bias_step", "ramp": "gyro/gyro_bias_ramp"},
                  {"single": "posterior_gyro_single", "multi, instantaneous": "posterior_gyro_sig",
                   "multi, store-and-forward": "posterior_gyro_sig_comms"}, "gyro/mix"),
    "F4": ("mcdn_wheels", None, {"step": "m9_forced/F4"},
           {"single": "posterior_mcdn_single_fresh",
            "multi, instantaneous": "posterior_mcdn_sig_fresh",
            "multi, store-and-forward": "posterior_mcdn_sig_comms_fresh"}, "m8_m10_combined"),
}
NN_SEEDS = 15                      # paired seeds per profile
NN_HP = [int(h * 3600 / sm.DT) for h in sm.HORIZONS_H]
NN_PRE = int(sm.PRE_S / sm.DT)
NN_LMAX = int(30 * 3600 / sm.DT)   # 30 h of lags on the 30 s tick grid


def nn_views(batch: Path, seed: int, base: str, sats=None):
    """Per vehicle: the detector's own and multi-satellite inputs at its samples, the targets,
    the sample ticks, the tick grid and the regimes."""
    from expand3.detect.mcdnn import MCDN
    d = SeedData(batch / f"seed_{seed:05d}")
    own, sw = MCDN[base](CFG, PARAMS_DIR), MCDN[f"{base}_sig"](CFG, PARAMS_DIR)
    out = {}
    for sat in sats or d.sat_ids:
        s = own.samples(d, sat)
        m = d.measurements(sat)
        reg = sm.regimes(m, sunlit(m, CFG))
        out[sat] = dict(t=s.t, tick=s.tick, own=own.x(d, sat, s), sw=sw.x(d, sat, s),
                        y=s.y, n_ticks=len(m["t_s"]), reg=reg)
    return seed, out


def nn_fit(base: str, ncols: int, cols):
    """One ridge per (kind, target column), pooled over all vehicles as the shared MLP is, the
    penalty chosen on VAL."""
    accs, val = {}, {}
    with ProcessPoolExecutor(6) as ex:
        for f in as_completed([ex.submit(nn_views, NONE, s, base) for s in [*FIT, *VAL]]):
            seed, vs = f.result()
            for v in vs.values():
                for kind in ("own", "sw"):
                    x = np.nan_to_num(v[kind]).astype(np.float64)
                    for j in cols:
                        y = v["y"][:, [j]]
                        if seed in VAL:
                            val.setdefault((kind, j), []).append((x, y))
                        else:
                            accs.setdefault((kind, j), Acc()).add(x, y)
    fits = {}
    for key, acc in accs.items():
        rf = RidgeFit(acc)
        errs = [sum(np.nansum((y - rf.predict(x, rf.coef(a))) ** 2) for x, y in val[key])
                for a in ALPHAS]
        best = ALPHAS[int(np.argmin(errs))]
        full = Acc()
        full += acc
        for x, y in val[key]:
            full.add(x, y)
        rf = RidgeFit(full)
        fits[key] = (rf, rf.coef(best))
        print("ridge", base, key, "alpha", best, flush=True)
    return fits


def nn_resid(v, fits, cols):
    """{kind: (n_ticks, K)} residuals on the tick grid, NaN where there is no sample."""
    out = {}
    for kind in ("own", "sw"):
        x = np.nan_to_num(v[kind]).astype(np.float64)
        grid = np.full((v["n_ticks"], len(cols)), np.nan)
        for k, j in enumerate(cols):
            rf, beta = fits[(kind, j)]
            grid[v["tick"], k] = v["y"][:, j] - rf.predict(x, beta)[:, 0]
        out[kind] = grid
    return out


def nn_pair(args):
    base, batch, seed = args
    fd = SeedData(BATCHES / batch / f"seed_{seed:05d}")
    if fd.vehicle is None or fd.t_arm_s is None:
        return seed, None
    _, vf = nn_views(BATCHES / batch, seed, base, [fd.vehicle])
    _, vn = nn_views(NONE, seed, base, [fd.vehicle])
    return seed, dict(vehicle=fd.vehicle, t_arm=fd.t_arm_s, f=vf[fd.vehicle], n=vn[fd.vehicle],
                      t_grid=SeedData(NONE / f"seed_{seed:05d}").measurements(fd.vehicle)["t_s"])


def stage_nn(out: Path, faults: list[str]):
    result = json.loads(out.read_text()) if out.is_file() else {}
    result["_H_y_bits"] = float(sm.h2(PI))
    hy = float(sm.h2(PI))
    for fault in faults:
        base, cols, fits, nmods, veh, forced = prepare_nn(fault)
        result[fault] = {"vehicle": veh, "detector": base, "cols": cols}
        _stage_nn_fault(result, fault, base, cols, fits, nmods, forced, hy, out)


def prepare_nn(fault: str):
    """Ridge fits for the detector's inputs and the noise models on EVAL, faulted vehicle."""
    base, sel_cols, forced, _, _ = NN[fault]
    _, probe = nn_views(NONE, 0, base, ["SAT-1"])
    ncols = probe["SAT-1"]["y"].shape[1]
    cols = sel_cols or list(range(ncols))
    fits = nn_fit(base, ncols, cols)
    first = next(iter(forced.values()))
    veh = SeedData(next((BATCHES / first).glob("seed_*"))).vehicle
    res = {"own": [], "sw": []}
    regs = []
    with ProcessPoolExecutor(6) as ex:
        for f in as_completed([ex.submit(nn_views, NONE, s, base, [veh]) for s in EVAL]):
            _, vs = f.result()
            r = nn_resid(vs[veh], fits, cols)
            for kind in r:
                res[kind].append(r[kind])
            regs.append(vs[veh]["reg"])
    nmods = {kind: noise_model(res[kind], regs, NN_LMAX) for kind in res}
    return base, cols, fits, nmods, veh, forced


def _stage_nn_fault(result, fault, base, cols, fits, nmods, forced, hy, out):
    for prof, batch in forced.items():
        seeds = sorted(int(p.name.split("_")[1]) for p in (BATCHES / batch).glob("seed_*")
                       if (p / "manifest.json").is_file() and (NONE / p.name).is_dir())
        rows = []
        with ProcessPoolExecutor(4) as ex:
            for fu in as_completed([ex.submit(nn_pair, (base, batch, s))
                                    for s in seeds[:NN_SEEDS]]):
                seed, pr = fu.result()
                if pr is None:
                    continue
                rf, rn = nn_resid(pr["f"], fits, cols), nn_resid(pr["n"], fits, cols)
                n = pr["n"]["n_ticks"]
                i_arm = int(np.searchsorted(pr["t_grid"], pr["t_arm"]))
                hab = [min(i_arm + h, n) for h in NN_HP]
                valid = [i_arm + h <= n for h in NN_HP]
                idx = np.arange(max(0, i_arm - NN_PRE), hab[-1])
                row = {"seed": seed}
                for kind in ("own", "sw"):
                    mu = (rf[kind] - rn[kind])
                    ii = idx[np.any(np.isfinite(mu[idx]), axis=1)]
                    if len(ii) < 2:
                        row[kind] = [0.0 if v else None for v in valid]
                        continue
                    # keep every finite (tick, column) entry, time-major
                    keep = np.isfinite(mu[ii]).reshape(-1)
                    cum = np.concatenate([[0], np.cumsum(np.isfinite(mu[ii]).sum(axis=1))])
                    hp = [int(cum[np.searchsorted(ii, p)]) for p in hab]
                    cov = cov_window(nmods[kind], pr["n"]["reg"], ii)[np.ix_(keep, keep)]
                    d2 = sm.d2_curve(mu[ii].reshape(-1)[keep], cov, hp)
                    row[kind] = [float(x) if v else None
                                 for x, v in zip(d2, valid, strict=True)]
                rows.append(row)
                print("pair", fault, prof, seed, flush=True)
        summ = {}
        for j, hh in enumerate(sm.HORIZONS_H):
            ok = [r for r in rows if r["own"][j] is not None]
            if not ok:
                continue
            io = [hy - sm.h_gauss(PI, r["own"][j]) for r in ok]
            isw = [hy - sm.h_gauss(PI, r["sw"][j]) for r in ok]
            summ[hh] = dict(n_seeds=len(ok), Ix=float(np.mean(io)), Ixs=float(np.mean(isw)),
                            d2x=float(np.median([r["own"][j] for r in ok])),
                            d2e=float(np.median([r["sw"][j] for r in ok])))
        result[fault][prof] = summ
        print(fault, prof, json.dumps(summ), flush=True)
        out.write_text(json.dumps(result, indent=1, default=float))


def stage_nn_achieved(out: Path, faults: list[str]):
    """The MC detectors' information from their saved posteriors, per profile."""
    result = json.loads(out.read_text()) if out.is_file() else {}
    for fault in faults:
        _, _, forced, posts, mix = NN[fault]
        batch = BATCHES / mix
        for form, sub in posts.items():
            path = batch / "detect" / sub / "posterior.csv"
            if not path.is_file():
                continue
            post = pd.read_csv(path, usecols=["seed", "sat_id", "t_s", "fault_id", "p"])
            post = post[post.fault_id == fault]
            seeds = sorted(post.seed.unique())
            lab = {s: labels(s, batch) for s in seeds}
            veh = next(lab[s]["vehicle"] for s in seeds if lab[s].get("fault") == fault)
            post = post[post.sat_id == veh]
            series = {s: g.sort_values("t_s") for s, g in post.groupby("seed")}
            neg = [s for s in seeds if lab[s].get("vehicle") != veh]
            for prof in forced:
                pos = [s for s in seeds if lab[s].get("fault") == fault
                       and lab[s].get("profile") == prof and lab[s].get("t_arm_s") is not None]
                rows = achieved_rows(series, lab, pos, neg, batch, veh)
                result.setdefault(fault, {}).setdefault(form, {})[prof] = rows
                print(fault, form, prof, json.dumps(rows), flush=True)
                out.write_text(json.dumps(result, indent=1, default=float))


if __name__ == "__main__":
    stage = sys.argv[1]
    if stage == "bound":
        stage_bound(Path(sys.argv[2]))
    elif stage == "achieved":
        stage_achieved(Path(sys.argv[2]))
    elif stage == "nn":
        stage_nn(Path(sys.argv[2]), sys.argv[3].split(","))
    elif stage == "nn_achieved":
        stage_nn_achieved(Path(sys.argv[2]), sys.argv[3].split(","))
    else:
        raise SystemExit(__doc__)
