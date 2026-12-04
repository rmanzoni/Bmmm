#!/usr/bin/env python3
"""Tests T0a, T0b, T1-T5 of the note "Per-candidate mass uncertainty sigma(m_KKpi)".

Usage
    python3 sigma_m_tests.py --config config.json --list-branches SAMPLE   # print branches of a sample
    python3 sigma_m_tests.py --config config.json --check-config            # load 1000 entries per sample, verify all branches
    python3 sigma_m_tests.py --config config.json --tests T0a,T0b,T1,T2,T3,T4,T5

Outputs (in config "outdir"): results.json, summary.md, one PNG per test.
Requires: numpy, scipy, matplotlib, uproot (+ fsspec-xrootd to read root:// URLs).

Conventions (see the note, Sections 1, 2 and 6):
  * track parameters x = (q/p, lambda, phi); lambda = arcsin(tanh eta)
  * sigma^2(m) = sum_i J_i C_i J_i^T, J_i from the note Eq. (2)
  * calibration term: C[q/p,q/p] += (sigma_cal |q/p|)^2, sigma_cal = sqrt(a(|eta|)^2 + (c pT)^2)
  * mc_uncal: reported covariance only. mc_cal and data: reported covariance + calibration term.
  * mc_cal: if "mc_cal_cov_is_of_uncorrected_track", the q/p row and column are divided by f.
Pass criteria printed in summary.md are the proposals of the note; they are not established thresholds.
"""
import argparse
import glob
import json
import os
import re
import sys

import numpy as np

K_PER_TESLA = 0.299792458  # GeV / (T m)
ID_RE = re.compile(r"[A-Za-z_][A-Za-z0-9_]*")
COV_KEYS = ("qp_qp", "qp_lam", "qp_phi", "lam_lam", "lam_phi", "phi_phi")
COV_IDX = {"qp_qp": (0, 0), "qp_lam": (0, 1), "qp_phi": (0, 2), "lam_lam": (1, 1), "lam_phi": (1, 2), "phi_phi": (2, 2)}


# =============================================================================== utilities
def core_width(x):
    x = np.asarray(x)
    if len(x) < 20:
        return float("nan")
    q = np.percentile(x, [25, 75])
    return float((q[1] - q[0]) / 1.349)


def width_err(n):
    """Statistical precision of core_width for a unit Gaussian of n entries (note, Sec. 3)."""
    return 1.17 / np.sqrt(max(n, 1))


def wrap(dphi):
    return (dphi + np.pi) % (2 * np.pi) - np.pi


def expand_files(spec):
    if isinstance(spec, str) and spec.endswith(".txt") and os.path.exists(spec):
        with open(spec) as f:
            spec = [l.strip() for l in f if l.strip() and not l.startswith("#")]
    if isinstance(spec, str):
        spec = [spec]
    out = []
    for s in spec:
        if "://" in s:
            out.append(s)
        else:
            g = sorted(glob.glob(s))
            if not g:
                raise FileNotFoundError(f"no file matches {s}")
            out += g
    return out


# =============================================================================== config
class Config:
    def __init__(self, path):
        with open(path) as f:
            self.c = json.load(f)
        self.tracks = self.c["tracks"]
        self.mhyp = self.c["mass_hypotheses"]
        self.br = self.c["branches"]
        self.outdir = self.c.get("outdir", "sigma_m_results")
        cal = self.c["calibration"]
        self.cal_edges = np.array(cal["eta_edges"], float)
        self.cal_a = np.array(cal["a"], float)
        self.cal_c = float(cal["c"])
        self.bfield = float(self.c.get("bfield_tesla", 3.8))

    def tb(self, key, t):
        """Branch name for track t from a template."""
        v = self.br[key]
        return v.format(t=t) if v else None

    def track_branches(self, sample):
        names = []
        for t in self.tracks:
            names += [self.br["pt"].format(t=t), self.br["eta"].format(t=t), self.br["phi"].format(t=t),
                      self.br["charge"].format(t=t)]
            names += [self.br["cov"][k].format(t=t) for k in COV_KEYS]
            if sample != "data" and self.br.get("gen"):
                names += [self.br["gen"][k].format(t=t) for k in ("pt", "eta", "phi")]
            if self.br.get("vertex_momenta"):
                names += [self.br["vertex_momenta"][k].format(t=t) for k in ("pt", "eta", "phi")]
            if sample.startswith("mc_cal") and self.br.get("calib_factor"):
                names.append(self.br["calib_factor"].format(t=t))
            if sample != "data" and self.br.get("gen_vertex"):
                names += [self.br["gen_vertex"][k].format(t=t) for k in ("x", "y")]
        for k in ("ref_point",):
            if self.br.get(k):
                names += [self.br[k]["x"], self.br[k]["y"]]
        for k in ("analysis_mass",) + (("gen_flight_lxy",) if sample != "data" else ()):
            if self.br.get(k):
                names.append(self.br[k])
        return names

    def sigma_cal_rel(self, pt, eta):
        ae = np.abs(eta)
        r = np.searchsorted(self.cal_edges, ae, side="right")
        r = np.clip(r, 0, len(self.cal_a) - 1)
        return np.sqrt(self.cal_a[r] ** 2 + (self.cal_c * pt) ** 2)


# =============================================================================== loading
def tree_keys(cfg, sample):
    import uproot
    s = cfg.c["samples"][sample]
    f0 = expand_files(s["files"])[0]
    with uproot.open(f0) as f:
        return set(f[s["tree"]].keys())


def load(cfg, sample, max_override=None):
    """Load the needed branches of a sample after its selection (and truth matching for MC)."""
    import uproot
    s = cfg.c["samples"][sample]
    files = expand_files(s["files"])
    keys = tree_keys(cfg, sample)
    need = set(cfg.track_branches(sample))
    exprs = [s.get("selection") or "", s.get("truth") or ""]
    for e in exprs:
        need |= set(ID_RE.findall(e)) & keys
    missing = sorted(b for b in need if b not in keys)
    if missing:
        raise KeyError(f"[{sample}] branches not in tree: {missing}")
    maxn = max_override or int(s.get("max_candidates", 3_000_000))
    out = {b: [] for b in need}
    n = 0
    for chunk in uproot.iterate([f"{f}:{s['tree']}" for f in files], sorted(need), step_size="300 MB",
                                library="np"):
        mask = np.ones(len(next(iter(chunk.values()))), bool)
        env = {"np": np, **chunk}
        for e in exprs:
            if e:
                mask &= np.asarray(eval(e, {"__builtins__": {}}, env), bool)
        for b in need:
            out[b].append(np.asarray(chunk[b])[mask].astype(np.float64))
        n += int(mask.sum())
        if n >= maxn:
            break
    arr = {b: np.concatenate(v)[:maxn] if v else np.array([]) for b, v in out.items()}
    arr["_n"] = min(n, maxn)
    print(f"[{sample}] {arr['_n']} candidates after selection" + (" and truth matching" if s.get("truth") else ""))
    return arr


# =============================================================================== physics
def helix(pt, eta, phi, q):
    p = pt * np.cosh(eta)
    return q / p, np.arcsin(np.tanh(eta)), phi


def p3_from_helix(qp, lam, phi):
    p = 1.0 / np.abs(qp)
    return np.stack([p * np.cos(lam) * np.cos(phi), p * np.cos(lam) * np.sin(phi), p * np.sin(lam)], -1)


def mass_helix(tracks, masses):
    E, P = 0.0, 0.0
    for (qp, lam, phi), m in zip(tracks, masses):
        p3 = p3_from_helix(qp, lam, phi)
        E = E + np.sqrt(np.sum(p3 ** 2, -1) + m * m)
        P = P + p3
    return np.sqrt(np.maximum(E ** 2 - np.sum(P ** 2, -1), 0.0))


def jacobians(tracks, masses):
    p3s, Es = [], []
    for (qp, lam, phi), m in zip(tracks, masses):
        p3 = p3_from_helix(qp, lam, phi)
        p3s.append(p3)
        Es.append(np.sqrt(np.sum(p3 ** 2, -1) + m * m))
    E, P = sum(Es), sum(p3s)
    M = np.sqrt(np.maximum(E ** 2 - np.sum(P ** 2, -1), 0.0))
    Js = []
    for (qp, lam, phi), p3, Ei in zip(tracks, p3s, Es):
        g = (E[:, None] * p3 / Ei[:, None] - P) / M[:, None]
        p, q = 1.0 / np.abs(qp), np.sign(qp)
        e_lam = np.stack([-np.sin(lam) * np.cos(phi), -np.sin(lam) * np.sin(phi), np.cos(lam)], -1)
        e_phi = np.stack([-np.sin(phi), np.cos(phi), np.zeros_like(phi)], -1)
        Js.append(np.stack([-q * p * np.sum(g * p3, -1), p * np.sum(g * e_lam, -1),
                            p * np.cos(lam) * np.sum(g * e_phi, -1)], -1))
    return M, Js


def sigma_m(tracks, masses, covs):
    M, Js = jacobians(tracks, masses)
    var = sum(np.einsum("ni,nij,nj->n", J, C, J) for J, C in zip(Js, covs))
    return M, np.sqrt(np.maximum(var, 0.0))


def build(cfg, arr, sample, momenta="reference", with_cal=None):
    """Return tracks (helix params), masses, covariance matrices for the chosen momenta.
    momenta: 'reference' (track parameters as stored) or 'vertex' (vertex_momenta branches)."""
    if with_cal is None:
        with_cal = sample in ("mc_cal", "data")
    tracks, masses, covs = [], [], []
    for t in cfg.tracks:
        if momenta == "vertex":
            vm = cfg.br["vertex_momenta"]
            pt, eta, phi = (arr[vm[k].format(t=t)] for k in ("pt", "eta", "phi"))
        else:
            pt, eta, phi = (arr[cfg.tb(k, t)] for k in ("pt", "eta", "phi"))
        q = np.sign(arr[cfg.tb("charge", t)])
        h = helix(pt, eta, phi, q)
        C = np.zeros((len(pt), 3, 3))
        for k, (a, b) in COV_IDX.items():
            C[:, a, b] = C[:, b, a] = arr[cfg.br["cov"][k].format(t=t)]
        if sample == "mc_cal" and cfg.c.get("mc_cal_cov_is_of_uncorrected_track") and cfg.br.get("calib_factor"):
            f = arr[cfg.br["calib_factor"].format(t=t)]
            C[:, 0, :] /= f[:, None]
            C[:, :, 0] /= f[:, None]
        if with_cal:
            C[:, 0, 0] += (cfg.sigma_cal_rel(pt, eta) * np.abs(h[0])) ** 2
        tracks.append(h)
        masses.append(cfg.mhyp[t])
        covs.append(C)
    return tracks, masses, covs


def gen_tracks(cfg, arr):
    out = []
    for t in cfg.tracks:
        g = cfg.br["gen"]
        pt, eta, phi = (arr[g[k].format(t=t)] for k in ("pt", "eta", "phi"))
        q = np.sign(arr[cfg.tb("charge", t)])
        out.append(helix(pt, eta, phi, q))
    return out


# =============================================================================== plotting
def plt_():
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    plt.rcParams.update({"font.size": 9, "axes.spines.top": False, "axes.spines.right": False})
    return plt


# =============================================================================== tests
def t1_jacobian(cfg, data, R):
    res = {}
    for sample, arr in data.items():
        n = min(2000, arr["_n"])
        sub = {k: (v[:n] if isinstance(v, np.ndarray) else v) for k, v in arr.items()}
        tracks, masses, _ = build(cfg, sub, sample)
        _, Js = jacobians(tracks, masses)
        worst = 0.0
        for i in range(len(tracks)):
            for j in range(3):
                h = 1e-5 * (np.abs(tracks[i][0]) if j == 0 else np.ones(n))

                def shifted(s):
                    tr = [list(t) for t in tracks]
                    tr[i][j] = tr[i][j] + s
                    return mass_helix([tuple(t) for t in tr], masses)

                fd = (shifted(h) - shifted(-h)) / (2 * h)
                scale = max(np.max(np.abs(Js[i][:, j])), 1e-12)
                worst = max(worst, float(np.max(np.abs(fd - Js[i][:, j])) / scale))
        res[sample] = dict(max_rel_err=worst, n=n, passed=worst < 1e-6)
    R["T1"] = res


def t0a_track_pulls(cfg, arr, R):
    """A1, track by track: (reco - gen)/sigma_rep for q/p, lambda, phi in bins of (pT, |eta|). MC uncalibrated."""
    pt_edges = cfg.c.get("t0a_pt_edges", [0.7, 1.5, 3, 6, 20])
    eta_edges = cfg.c.get("t0a_eta_edges", [0, 0.7, 1.2, 2.5])
    K = K_PER_TESLA * cfg.bfield
    groups = cfg.c.get("track_groups", {"kaons": [t for t in cfg.tracks if cfg.mhyp[t] > 0.3],
                                        "pions": [t for t in cfg.tracks if cfg.mhyp[t] < 0.3]})
    has_vtx = bool(cfg.br.get("gen_vertex"))
    res = dict(pt_edges=pt_edges, eta_edges=eta_edges, groups={})
    # per-track residuals
    per = {}
    for t in cfg.tracks:
        pt, eta, phi = (arr[cfg.tb(k, t)] for k in ("pt", "eta", "phi"))
        q = np.sign(arr[cfg.tb("charge", t)])
        qp, lam, _ = helix(pt, eta, phi, q)
        g = cfg.br["gen"]
        gpt, geta, gphi = (arr[g[k].format(t=t)] for k in ("pt", "eta", "phi"))
        gqp, glam, _ = helix(gpt, geta, gphi, q)
        c = {k: arr[cfg.br["cov"][k].format(t=t)] for k in ("qp_qp", "lam_lam", "phi_phi")}
        d = dict(pt=pt, aeta=np.abs(eta),
                 qp=(qp - gqp) / np.sqrt(c["qp_qp"]),
                 lam=(lam - glam) / np.sqrt(c["lam_lam"]),
                 phi_raw=wrap(phi - gphi) / np.sqrt(c["phi_phi"]))
        if has_vtx:
            gv = cfg.br["gen_vertex"]
            vx, vy = arr[gv["x"].format(t=t)], arr[gv["y"].format(t=t)]
            rx = arr[cfg.br["ref_point"]["x"]] if cfg.br.get("ref_point") else 0.0
            ry = arr[cfg.br["ref_point"]["y"]] if cfg.br.get("ref_point") else 0.0
            L = ((vx - rx) * np.cos(gphi) + (vy - ry) * np.sin(gphi)) * cfg.c.get("vertex_unit_to_m", 0.01)
            d["phi_s+"] = wrap(phi - (gphi + q * K * L / gpt)) / np.sqrt(c["phi_phi"])
            d["phi_s-"] = wrap(phi - (gphi - q * K * L / gpt)) / np.sqrt(c["phi_phi"])
        per[t] = d
    if has_vtx:
        low = np.concatenate([per[t]["pt"] < 1.5 for t in cfg.tracks])
        wp = core_width(np.concatenate([per[t]["phi_s+"] for t in cfg.tracks])[low])
        wm = core_width(np.concatenate([per[t]["phi_s-"] for t in cfg.tracks])[low])
        sign = "+" if wp <= wm else "-"
        res["phi_bending_sign"] = sign
        res["phi_bending_low_pt_width"] = {"+": wp, "-": wm}
        for t in cfg.tracks:
            per[t]["phi"] = per[t]["phi_s" + sign]
    params = ["qp", "lam", "phi_raw"] + (["phi"] if has_vtx else [])
    worst = 0.0
    for gname, members in groups.items():
        if not members:
            continue
        cat = {k: np.concatenate([per[t][k] for t in members]) for k in ["pt", "aeta"] + params}
        tab = {}
        for p in params:
            rows = []
            for i in range(len(eta_edges) - 1):
                row = []
                for j in range(len(pt_edges) - 1):
                    s = ((cat["aeta"] >= eta_edges[i]) & (cat["aeta"] < eta_edges[i + 1]) &
                         (cat["pt"] >= pt_edges[j]) & (cat["pt"] < pt_edges[j + 1]))
                    n = int(s.sum())
                    w = core_width(cat[p][s])
                    row.append(dict(width=w, n=n, err=width_err(n), median=float(np.median(cat[p][s])) if n else None))
                    if p in (("qp", "lam", "phi") if has_vtx else ("qp", "lam")) and n > 500 and np.isfinite(w):
                        worst = max(worst, abs(w - 1))
                rows.append(row)
            tab[p] = rows
        res["groups"][gname] = tab
    res["max_abs_deviation_bins_n_gt_500"] = worst
    res["tested_parameters"] = ["qp", "lam", "phi"] if has_vtx else ["qp", "lam"]
    res["passed"] = worst < 0.05
    R["T0a"] = res
    # plot
    plt = plt_()
    fig, axes = plt.subplots(len(res["groups"]), len(params), figsize=(3.4 * len(params), 2.8 * len(res["groups"])),
                             squeeze=False)
    xc = 0.5 * (np.array(pt_edges[1:]) + np.array(pt_edges[:-1]))
    for r, (gname, tab) in enumerate(res["groups"].items()):
        for c_, p in enumerate(params):
            ax = axes[r][c_]
            for i in range(len(eta_edges) - 1):
                w = [b["width"] for b in tab[p][i]]
                e = [b["err"] for b in tab[p][i]]
                ax.errorbar(xc, w, e, marker="o", ms=3, label=f"|eta| {eta_edges[i]}-{eta_edges[i + 1]}")
            ax.axhline(1, color="0.5", ls="--", lw=0.8)
            ax.set_xscale("log")
            ax.set_title(f"{gname}: {p}")
            ax.set_xlabel("pT [GeV]")
            ax.set_ylabel("pull core width")
            if r == 0 and c_ == 0:
                ax.legend(frameon=False, fontsize=7)
    plt.tight_layout()
    plt.savefig(os.path.join(cfg.outdir, "T0a_track_pulls.png"), dpi=130)
    plt.close()


def t0b_reported_widths(cfg, data_arr, mc_arr, R):
    """A2: reported widths in data vs MC (uncalibrated), medians in bins of (pT, |eta|)."""
    pt_edges = cfg.c.get("t0b_pt_edges", [0.7, 1.0, 1.5, 2, 3, 4, 6, 10, 20])
    eta_edges = cfg.c.get("t0a_eta_edges", [0, 0.7, 1.2, 2.5])

    def widths(arr):
        out = dict(pt=[], aeta=[], rel_qp=[], lam=[], phi=[])
        for t in cfg.tracks:
            pt, eta = arr[cfg.tb("pt", t)], arr[cfg.tb("eta", t)]
            p = pt * np.cosh(eta)
            out["pt"].append(pt)
            out["aeta"].append(np.abs(eta))
            out["rel_qp"].append(p * np.sqrt(arr[cfg.br["cov"]["qp_qp"].format(t=t)]))
            out["lam"].append(np.sqrt(arr[cfg.br["cov"]["lam_lam"].format(t=t)]))
            out["phi"].append(np.sqrt(arr[cfg.br["cov"]["phi_phi"].format(t=t)]))
        return {k: np.concatenate(v) for k, v in out.items()}

    D, M = widths(data_arr), widths(mc_arr)
    res = dict(pt_edges=pt_edges, eta_edges=eta_edges, ratio={})
    worst = 0.0
    for p in ("rel_qp", "lam", "phi"):
        rows = []
        for i in range(len(eta_edges) - 1):
            row = []
            for j in range(len(pt_edges) - 1):
                def sel(X):
                    return ((X["aeta"] >= eta_edges[i]) & (X["aeta"] < eta_edges[i + 1]) &
                            (X["pt"] >= pt_edges[j]) & (X["pt"] < pt_edges[j + 1]))
                sd, sm = sel(D), sel(M)
                nd, nm = int(sd.sum()), int(sm.sum())
                r = float(np.median(D[p][sd]) / np.median(M[p][sm])) if nd > 50 and nm > 50 else None
                row.append(dict(ratio=r, n_data=nd, n_mc=nm))
                if r is not None and nd > 500 and nm > 500:
                    worst = max(worst, abs(r - 1))
            rows.append(row)
        res["ratio"][p] = rows
    res["max_abs_deviation_bins_n_gt_500"] = worst
    res["passed"] = worst < 0.03
    R["T0b"] = res
    plt = plt_()
    fig, axes = plt.subplots(1, 3, figsize=(11, 3.2))
    xc = 0.5 * (np.array(pt_edges[1:]) + np.array(pt_edges[:-1]))
    for ax, p in zip(axes, ("rel_qp", "lam", "phi")):
        for i in range(len(eta_edges) - 1):
            ax.plot(xc, [b["ratio"] if b["ratio"] else np.nan for b in res["ratio"][p][i]], "o-", ms=3,
                    label=f"|eta| {eta_edges[i]}-{eta_edges[i + 1]}")
        ax.axhline(1, color="0.5", ls="--", lw=0.8)
        ax.set_xscale("log")
        ax.set_title(f"reported {p}: data / MC (medians)")
        ax.set_xlabel("pT [GeV]")
    axes[0].legend(frameon=False, fontsize=7)
    plt.tight_layout()
    plt.savefig(os.path.join(cfg.outdir, "T0b_reported_widths.png"), dpi=130)
    plt.close()


def mass_pull_test(cfg, arr, sample, R, key):
    """T2 (mc_uncal) and T3 (mc_cal): pull (m - m_gen)/sigma(m), truth-matched MC."""
    res = {}
    masses = [cfg.mhyp[t] for t in cfg.tracks]
    m_gen = mass_helix(gen_tracks(cfg, arr), masses)
    variants = ["reference"] + (["vertex"] if cfg.br.get("vertex_momenta") else [])
    pion = [t for t in cfg.tracks if cfg.mhyp[t] < 0.3][0]
    aeta_pi = np.abs(arr[cfg.tb("eta", pion)])
    lxy = arr.get(cfg.br.get("gen_flight_lxy")) if cfg.br.get("gen_flight_lxy") else None
    plot = {}
    for v in variants:
        tracks, _, covs = build(cfg, arr, sample, momenta=v)
        m, s = sigma_m(tracks, masses, covs)
        pull = (m - m_gen) / s
        n = len(pull)
        r = dict(n=n, pull_width=core_width(pull), err=width_err(n), median_pull=float(np.median(pull)),
                 mass_residual_width_MeV=1e3 * core_width(m - m_gen), median_sigma_MeV=1e3 * float(np.median(s)))
        edges = np.quantile(s, np.linspace(0, 1, 11))
        idx = np.clip(np.digitize(s, edges[1:-1]), 0, 9)
        r["deciles"] = [dict(mean_sigma_MeV=1e3 * float(np.mean(s[idx == k])), width=core_width(pull[idx == k]),
                             n=int(np.sum(idx == k))) for k in range(10)]
        r["pion_eta_bins"] = []
        for lo, hi in ((0, 0.7), (0.7, 1.2), (1.2, 2.5)):
            sel = (aeta_pi >= lo) & (aeta_pi < hi)
            r["pion_eta_bins"].append(dict(range=[lo, hi], width=core_width(pull[sel]), n=int(sel.sum())))
        if lxy is not None:
            le = cfg.c.get("lxy_edges", [0, 0.05, 0.1, 0.2, 0.4, 1.0])
            r["lxy_bins"] = []
            for lo, hi in zip(le[:-1], le[1:]):
                sel = (lxy >= lo) & (lxy < hi)
                r["lxy_bins"].append(dict(range=[lo, hi], width=core_width(pull[sel]), n=int(sel.sum())))
        dev = max(abs(d["width"] - 1) for d in r["deciles"])
        r["max_decile_deviation"] = dev
        r["passed"] = abs(r["pull_width"] - 1) < max(3 * r["err"], 0.02) and dev < 0.05
        res[v] = r
        plot[v] = (pull, r)
    if cfg.br.get("analysis_mass"):
        tracks, _, _ = build(cfg, arr, sample, momenta="reference")
        m_ref = mass_helix(tracks, masses)
        dm = np.abs(m_ref - arr[cfg.br["analysis_mass"]])
        res["analysis_mass_check"] = dict(median_abs_diff_MeV=1e3 * float(np.median(dm)),
                                          frac_above_0p1MeV=float(np.mean(dm > 1e-4)))
    R[key] = res
    plt = plt_()
    ncol = 2 + (1 if lxy is not None else 0)
    fig, axes = plt.subplots(1, ncol, figsize=(4.2 * ncol, 3.3))
    for v, (pull, r) in plot.items():
        axes[0].hist(np.clip(pull, -5, 5), 100, range=(-5, 5), histtype="step", density=True,
                     label=f"{v}: width {r['pull_width']:.3f}")
        axes[1].plot(range(1, 11), [d["width"] for d in r["deciles"]], "o-", ms=3, label=v)
        if lxy is not None:
            xs = [0.5 * sum(b["range"]) for b in r["lxy_bins"]]
            axes[2].plot(xs, [b["width"] for b in r["lxy_bins"]], "o-", ms=3, label=v)
    x = np.linspace(-5, 5, 200)
    axes[0].plot(x, np.exp(-x * x / 2) / np.sqrt(2 * np.pi), "k--", lw=0.8)
    axes[0].set_xlabel("pull (m - m_gen) / sigma(m)")
    axes[1].set_xlabel("sigma(m) decile")
    axes[1].set_ylabel("pull core width")
    axes[1].axhline(1, color="0.5", ls="--", lw=0.8)
    if lxy is not None:
        axes[2].set_xlabel("gen Ds transverse flight from PV [branch units]")
        axes[2].set_ylabel("pull core width")
        axes[2].axhline(1, color="0.5", ls="--", lw=0.8)
    for a in axes:
        a.legend(frameon=False, fontsize=7)
    fig.suptitle(f"{key} ({sample})")
    plt.tight_layout()
    plt.savefig(os.path.join(cfg.outdir, f"{key}_mass_pull.png"), dpi=130)
    plt.close()


# ------------------------------------------------------------------- T4 and T5: the Ds peak per sigma(m) decile
def t45_settings(cfg):
    c = cfg.c.get("t4", {})
    return dict(window=c.get("window", [1.91, 2.028]), binw=c.get("bin_width", 0.0005),
                order=c.get("background_order", 2), sr=c.get("signal_region", [1.935, 2.002]),
                sbs=c.get("sidebands", [[1.91, 1.93], [2.007, 2.028]]))


def peak_in_slice(m, s, st):
    """Background: polynomial fitted to this slice's own sideband bins, subtracted in the signal region.
    Returns signal yield, core width (IQR/1.349) of the subtracted peak, and the signal mean of sigma^2."""
    lo, hi = st["window"]
    edges = np.arange(lo, hi + 0.5 * st["binw"], st["binw"])
    xc = 0.5 * (edges[1:] + edges[:-1])
    h, _ = np.histogram(m, edges)
    h2, _ = np.histogram(m, edges, weights=s ** 2)
    insb = np.zeros(len(xc), bool)
    for a_, b_ in st["sbs"]:
        insb |= (xc >= a_) & (xc < b_)
    insr = (xc >= st["sr"][0]) & (xc < st["sr"][1])
    u = (xc - 0.5 * (lo + hi)) / (0.5 * (hi - lo))
    w = 1.0 / np.sqrt(np.maximum(h[insb], 1))
    cb, ccov = np.polyfit(u[insb], h[insb], st["order"], w=w, cov="unscaled")
    c2 = np.polyfit(u[insb], h2[insb], st["order"], w=w)
    bkg = np.maximum(np.polyval(cb, u), 0)
    bkg2 = np.polyval(c2, u)
    sig = (h - bkg)[insr]
    n_sr, b_sr = h[insr].sum(), bkg[insr].sum()
    S = float(sig.sum())
    if S <= 50:
        return dict(n_signal=S, n_signal_err=float("nan"), width=float("nan"), width_err=float("nan"),
                    mean_sigma2=float("nan"), mu=float("nan"))
    cum = np.maximum.accumulate(np.cumsum(np.maximum(sig, 0)))
    cum = cum / cum[-1]
    xr = edges[1:][insr]
    q25, q50, q75 = (float(np.interp(f, cum, xr)) for f in (0.25, 0.5, 0.75))
    width = (q75 - q25) / 1.349
    vk = np.array([np.sum(u[insr] ** k) for k in range(st["order"], -1, -1)])  # polyfit order: highest first
    var_b = float(vk @ ccov @ vk)  # uncertainty of the background extrapolated under the peak
    neff = S ** 2 / max(n_sr + var_b, 1)
    ms2 = float((h2[insr].sum() - bkg2[insr].sum()) / S)
    return dict(n_signal=S, n_signal_err=float(np.sqrt(n_sr + var_b)), width=width,
                width_err=width * 1.17 / np.sqrt(neff), mean_sigma2=ms2, mu=q50,
                _h=h.tolist(), _bkg=bkg.tolist(), _edges=edges.tolist())


def by_decile(m, s, edges, st):
    sel = (m >= st["window"][0]) & (m < st["window"][1])
    m, s = m[sel], s[sel]
    idx = np.clip(np.digitize(s, edges[1:-1]), 0, len(edges) - 2)
    return [peak_in_slice(m[idx == k], s[idx == k], st) for k in range(len(edges) - 1)]


def mass_sigma(cfg, arr, sample):
    tracks, masses, covs = build(cfg, arr, sample)
    return sigma_m(tracks, masses, covs)


def t4_width_vs_prediction(cfg, data_arr, mc_arr, R):
    """A3 and everything else, on data: measured core width of the Ds peak / predicted, per sigma(m) decile.
    The same procedure on calibrated MC (all candidates, like data) gives the reference; the double ratio is the test."""
    st = t45_settings(cfg)
    md, sd = mass_sigma(cfg, data_arr, "data")
    mm, sm = mass_sigma(cfg, mc_arr, "mc_cal")
    inw = (md >= st["window"][0]) & (md < st["window"][1])
    edges = np.quantile(sd[inw], np.linspace(0, 1, 11))
    out, plots = {}, {}
    for name, (m, s) in (("data", (md, sd)), ("mc_cal", (mm, sm))):
        rows = []
        plots[name] = []
        for k, r in enumerate(by_decile(m, s, edges, st)):
            pred = np.sqrt(r["mean_sigma2"]) if r["mean_sigma2"] > 0 else float("nan")
            rows.append(dict(decile=k + 1, n_signal=r["n_signal"], width_MeV=1e3 * r["width"],
                             width_err_MeV=1e3 * r["width_err"], predicted_MeV=1e3 * pred,
                             ratio=r["width"] / pred, ratio_err=r["width_err"] / pred, median_MeV=1e3 * r["mu"]))
            plots[name].append((r.get("_h"), r.get("_bkg"), r.get("_edges")))
        out[name] = rows
    dr = []
    for a_, b_ in zip(out["data"], out["mc_cal"]):
        r = a_["ratio"] / b_["ratio"]
        e = r * np.hypot(a_["ratio_err"] / a_["ratio"], b_["ratio_err"] / b_["ratio"])
        dr.append(dict(decile=a_["decile"], double_ratio=r, err=e))
    pulls = [(d["double_ratio"] - 1) / d["err"] for d in dr if np.isfinite(d["err"]) and d["err"] > 0]
    res = dict(decile_edges_MeV=(1e3 * edges).tolist(), data=out["data"], mc_cal=out["mc_cal"], double_ratio=dr,
               chi2_double_ratio_eq_1=float(np.sum(np.square(pulls))), ndf=len(pulls), settings=st)
    ok = [d for d in dr if np.isfinite(d["err"]) and d["err"] > 0]
    wts = np.array([1 / d["err"] ** 2 for d in ok])
    mean = float(np.sum(wts * np.array([d["double_ratio"] for d in ok])) / np.sum(wts))
    res["mean_double_ratio"] = mean
    res["mean_double_ratio_err"] = float(1 / np.sqrt(np.sum(wts)))
    res["passed_per_decile"] = all(abs(d["double_ratio"] - 1) < max(3 * d["err"], 0.03) for d in dr)
    res["passed_mean"] = abs(mean - 1) < max(3 * res["mean_double_ratio_err"], 0.01)
    res["passed"] = res["passed_per_decile"] and res["passed_mean"]
    R["T4"] = res
    plt = plt_()
    fig, ax = plt.subplots(1, 2, figsize=(10, 3.4))
    for name in ("data", "mc_cal"):
        rows = out[name]
        ax[0].errorbar([r["predicted_MeV"] for r in rows], [r["ratio"] for r in rows],
                       [r["ratio_err"] for r in rows], marker="o", ms=3, label=name)
    ax[0].axhline(1, color="0.5", ls="--", lw=0.8)
    ax[0].set_xlabel("predicted sigma(m), signal mean [MeV]")
    ax[0].set_ylabel("measured core width / predicted")
    ax[0].legend(frameon=False)
    ax[1].errorbar([d["decile"] for d in dr], [d["double_ratio"] for d in dr], [d["err"] for d in dr], marker="o",
                   ms=3)
    ax[1].axhline(1, color="0.5", ls="--", lw=0.8)
    ax[1].set_xlabel("sigma(m) decile (edges from data)")
    ax[1].set_ylabel("ratio data / ratio MC")
    plt.tight_layout()
    plt.savefig(os.path.join(cfg.outdir, "T4_width_vs_prediction.png"), dpi=130)
    plt.close()
    fig, axes = plt.subplots(4, 5, figsize=(16, 10))
    for r_, name in enumerate(("data", "mc_cal")):
        for k in range(10):
            a_ = axes[2 * r_ + k // 5][k % 5]
            h, bk, e = plots[name][k]
            if h is None:
                continue
            e = np.array(e)
            xc = 0.5 * (e[1:] + e[:-1])
            a_.step(xc, h, where="mid", color="k", lw=0.7)
            a_.plot(xc, bk, "r-", lw=1)
            for lo_, hi_ in st["sbs"]:
                a_.axvspan(lo_, hi_, color="0.9")
            a_.set_title(f"{name} decile {k + 1}", fontsize=8)
    plt.tight_layout()
    plt.savefig(os.path.join(cfg.outdir, "T4_peaks.png"), dpi=110)
    plt.close()


def t5_population(cfg, data_arr, mc_arr, R):
    """Categories: signal fraction per sigma(m) decile, data (background-subtracted per decile) vs calibrated MC
    (truth-matched). Decile edges from MC."""
    st = t45_settings(cfg)
    md, sd = mass_sigma(cfg, data_arr, "data")
    mm, sm = mass_sigma(cfg, mc_arr, "mc_cal")
    insr = (mm >= st["sr"][0]) & (mm < st["sr"][1])
    edges = np.quantile(sm[insr], np.linspace(0, 1, 11))
    edges[0], edges[-1] = 0.0, np.inf
    wexpr = cfg.c["samples"]["mc_cal"].get("t5_weight")
    w = np.ones(len(mm)) if not wexpr else np.asarray(eval(wexpr, {"__builtins__": {}}, {"np": np, **mc_arr}))
    hm, _ = np.histogram(sm[insr], edges, weights=w[insr])
    hm2, _ = np.histogram(sm[insr], edges, weights=w[insr] ** 2)
    rows = by_decile(md, sd, edges, st)
    hd = np.array([r["n_signal"] for r in rows])
    ed = np.array([r["n_signal_err"] for r in rows])
    fd, fm = hd / hd.sum(), hm / hm.sum()
    efd, efm = ed / hd.sum(), np.sqrt(hm2) / hm.sum()
    chi2 = float(np.sum((fd - fm) ** 2 / (efd ** 2 + efm ** 2)))
    from scipy.stats import chi2 as chi2d
    pval = float(chi2d.sf(chi2, len(fd) - 1))
    R["T5"] = dict(edges_MeV=(1e3 * edges[1:-1]).tolist(), frac_data=fd.tolist(), frac_data_err=efd.tolist(),
                   frac_mc=fm.tolist(), frac_mc_err=efm.tolist(), chi2=chi2, ndf=len(fd) - 1, p_value=pval,
                   passed=pval > 0.01)
    plt = plt_()
    fig, ax = plt.subplots(figsize=(5.5, 3.4))
    x = np.arange(1, 11)
    ax.errorbar(x - 0.1, fd, efd, fmt="o", ms=3, label="data (background-subtracted per decile)")
    ax.errorbar(x + 0.1, fm, efm, fmt="s", ms=3, label="calibrated MC")
    ax.axhline(0.1, color="0.5", ls="--", lw=0.8)
    ax.set_xlabel("sigma(m) decile (edges from MC)")
    ax.set_ylabel("signal fraction")
    ax.set_title(f"chi2/ndf = {chi2:.1f}/{len(fd) - 1}, p = {pval:.2g}")
    ax.legend(frameon=False, fontsize=8)
    plt.tight_layout()
    plt.savefig(os.path.join(cfg.outdir, "T5_population.png"), dpi=130)
    plt.close()


# =============================================================================== summary
def summary(cfg, R):
    L = ["# sigma(m_KKpi) tests: summary", "",
         "Pass criteria are the proposals of the note, not established thresholds.", "",
         "| test | assumption / purpose | key numbers | pass |", "|---|---|---|---|"]

    def yn(x):
        return "yes" if x else "**NO**"

    if "T0a" in R:
        r = R["T0a"]
        extra = (f"; phi bending sign {r['phi_bending_sign']}" if "phi_bending_sign" in r
                 else "; phi NOT tested (no gen vertex: raw phi pulls include bending)")
        L.append(f"| T0a | A1, track pulls (MC) | max abs(width-1) over bins with N>500: "
                 f"{r['max_abs_deviation_bins_n_gt_500']:.3f}{extra} | {yn(r['passed'])} |")
    if "T0b" in R:
        r = R["T0b"]
        L.append(f"| T0b | A2, reported widths data/MC | max abs(ratio-1): {r['max_abs_deviation_bins_n_gt_500']:.3f}"
                 f" | {yn(r['passed'])} |")
    if "T1" in R:
        for s, r in R["T1"].items():
            L.append(f"| T1 ({s}) | Jacobian | max rel err {r['max_rel_err']:.1e} | {yn(r['passed'])} |")
    for key, lab in (("T2", "A1, mass pull, uncalibrated MC"), ("T3", "calibration term, calibrated MC")):
        if key in R:
            for v in ("reference", "vertex"):
                if v in R[key]:
                    r = R[key][v]
                    L.append(f"| {key} ({v} momenta) | {lab} | pull width {r['pull_width']:.3f} +- {r['err']:.3f}, "
                             f"max decile dev {r['max_decile_deviation']:.3f}, N={r['n']} | {yn(r['passed'])} |")
    if "T4" in R:
        r = R["T4"]
        drs = ", ".join(f"{d['double_ratio']:.3f}" for d in r["double_ratio"])
        L.append(f"| T4 | A2, A3, all: data | mean double ratio {r['mean_double_ratio']:.3f} +- "
                 f"{r['mean_double_ratio_err']:.3f}; per decile: {drs}; chi2 {r['chi2_double_ratio_eq_1']:.1f}/"
                 f"{r['ndf']} | {yn(r['passed'])} |")
    if "T5" in R:
        r = R["T5"]
        L.append(f"| T5 | categories, data vs MC | chi2 {r['chi2']:.1f}/{r['ndf']}, p={r['p_value']:.2g} | {yn(r['passed'])} |")
    L += ["", "How to read it:",
          "- T2/T3 fail with reference momenta but pass with vertex momenta, and the pull grows with the Ds flight "
          "(results.json, lxy_bins): track bending between the decay vertex and the reference point, not covariance.",
          "- T0a/T2/T3 fail but T4/T5 pass: A1 (MC covariance not honest). T4/T5 cannot see A1, because data and MC "
          "share the error.",
          "- T0b fails, T4 mean double ratio below 1: A2 (data reports a different covariance than MC).",
          "- T4 mean double ratio above 1 with T0a, T0b, T3 passing: A3 (data angular or other resolution not in "
          "sigma_cal).",
          "", "Details: results.json. Plots: *.png in this folder."]
    with open(os.path.join(cfg.outdir, "summary.md"), "w") as f:
        f.write("\n".join(L) + "\n")
    print("\n".join(L))


# =============================================================================== main
def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--config", required=True)
    ap.add_argument("--tests", default="T0a,T0b,T1,T2,T3,T4,T5")
    ap.add_argument("--list-branches", metavar="SAMPLE")
    ap.add_argument("--check-config", action="store_true")
    ap.add_argument("--max", type=int, default=None, help="override max_candidates for all samples")
    a = ap.parse_args()
    cfg = Config(a.config)
    if a.list_branches:
        for k in sorted(tree_keys(cfg, a.list_branches)):
            print(k)
        return
    if a.check_config:
        for s in cfg.c["samples"]:
            arr = load(cfg, s, max_override=1000)
            print(f"[{s}] OK, {len(cfg.track_branches(s))} track-level branches found")
        return
    os.makedirs(cfg.outdir, exist_ok=True)
    tests = a.tests.split(",")
    need = set()
    for t in tests:
        need |= {"T0a": {"mc_uncal"}, "T0b": {"mc_uncal", "data"}, "T1": {"mc_uncal"}, "T2": {"mc_uncal"},
                 "T3": {"mc_cal"}, "T4": {"mc_cal_all", "data"}, "T5": {"mc_cal", "data"}}[t]
    data = {}
    for s in sorted(need):
        if s == "mc_cal_all":
            continue
        data[s] = load(cfg, s, a.max)
    if "mc_cal_all" in need:
        # T4 uses calibrated MC without truth matching, to treat it like data
        sc = dict(cfg.c["samples"]["mc_cal"])
        cfg.c["samples"]["mc_cal_all"] = {**sc, "truth": ""}
        data["mc_cal_all"] = load(cfg, "mc_cal_all", a.max)
    R = {"config": cfg.c}
    if "T1" in tests:
        t1_jacobian(cfg, {s: data[s] for s in data if s in ("mc_uncal", "data")}, R)
    if "T0a" in tests:
        t0a_track_pulls(cfg, data["mc_uncal"], R)
    if "T0b" in tests:
        t0b_reported_widths(cfg, data["data"], data["mc_uncal"], R)
    if "T2" in tests:
        mass_pull_test(cfg, data["mc_uncal"], "mc_uncal", R, "T2")
    if "T3" in tests:
        mass_pull_test(cfg, data["mc_cal"], "mc_cal", R, "T3")
    if "T4" in tests:
        mc = data["mc_cal_all"]
        t4_width_vs_prediction(cfg, data["data"], mc, R)
    if "T5" in tests:
        t5_population(cfg, data["data"], data["mc_cal"], R)
    R.pop("config")
    with open(os.path.join(cfg.outdir, "results.json"), "w") as f:
        json.dump(R, f, indent=1, default=float)
    summary(cfg, R)


if __name__ == "__main__":
    main()
