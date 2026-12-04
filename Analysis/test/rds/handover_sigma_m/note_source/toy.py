"""Toy study for the per-candidate mass uncertainty sigma(m_KKpi).

Every number and figure in the note is produced by this script. Run:
    python3 toy.py OUTDIR
Writes OUTDIR/numbers.json, OUTDIR/fig*.png, OUTDIR/test_vectors.csv.

Model (all toy values; see the note, Sec. 2):
  * Ds -> phi pi, phi -> K K, exact two-body decays at the PDG masses.
  * Track parameters x = (q/p, lambda, phi). Reported covariance C_r(x) is a toy model.
  * Calibration term: relative momentum width sigma_cal = sqrt(a^2 + (c pT)^2), with the
    v3 values of the R(Ds) track calibration (a per |eta| region, c shared).
  * "Data" (equivalently: calibrated MC) is smeared with C_t = C_r + sigma_cal term.
    Uncalibrated MC is smeared with C_r.
"""
import json
import os
import sys

import numpy as np
import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt

OUT = sys.argv[1] if len(sys.argv) > 1 else "."
os.makedirs(OUT, exist_ok=True)
NUM = {}

MDS, MPHI, MK, MPI = 1.96835, 1.019461, 0.493677, 0.13957039
MASSES = (MK, MK, MPI)
NAMES = ("K1", "K2", "pi")
rng = np.random.default_rng(20261105)

# ------------------------------------------------------------------ models
ETA_EDGES = (0.7, 1.2)
A_R = np.array([7.0e-3, 9.0e-3, 12.0e-3])   # toy reported relative width, per |eta| region
C_R = 1.5e-4                                # toy, GeV^-1
ANG0, ANG1 = 0.3e-3, 1.5e-3                 # toy angular widths: sqrt(ANG0^2 + (ANG1/p)^2) rad
RHO_QPHI = 0.4                              # toy correlation between q/p and phi
A_CAL = np.array([np.sqrt(9.8e-6), np.sqrt(10.6e-6), 0.0])  # v3 calibration, per region
C_CAL = np.sqrt(8.6e-8)                                      # v3 calibration, GeV^-1
NUM["model"] = dict(a_r=A_R.tolist(), c_r=C_R, ang0=ANG0, ang1=ANG1, rho_qphi=RHO_QPHI,
                    a_cal=A_CAL.tolist(), c_cal=C_CAL)


def region(eta):
    ae = np.abs(eta)
    return np.where(ae < ETA_EDGES[0], 0, np.where(ae < ETA_EDGES[1], 1, 2))


def rel_rep(pt, eta):
    return np.sqrt(A_R[region(eta)] ** 2 + (C_R * pt) ** 2)


def rel_cal(pt, eta, k=1.0):
    return k * np.sqrt(A_CAL[region(eta)] ** 2 + (C_CAL * pt) ** 2)


def cov_reported(qp, lam, phi):
    """Toy reported 3x3 covariance in (q/p, lambda, phi), shape (N,3,3)."""
    p = 1.0 / np.abs(qp)
    pt = p * np.cos(lam)
    eta = np.arcsinh(np.tan(lam))
    s_qp = rel_rep(pt, eta) * np.abs(qp)
    s_ang = np.sqrt(ANG0 ** 2 + (ANG1 / p) ** 2)
    C = np.zeros((len(qp), 3, 3))
    C[:, 0, 0] = s_qp ** 2
    C[:, 1, 1] = s_ang ** 2
    C[:, 2, 2] = s_ang ** 2
    C[:, 0, 2] = C[:, 2, 0] = RHO_QPHI * s_qp * s_ang
    return C


def add_cal(C, qp, lam, k=1.0):
    """Add the calibration term to the (q/p, q/p) element: (sigma_cal_rel * |q/p|)^2."""
    p = 1.0 / np.abs(qp)
    pt = p * np.cos(lam)
    eta = np.arcsinh(np.tan(lam))
    C = C.copy()
    C[:, 0, 0] += (rel_cal(pt, eta, k) * np.abs(qp)) ** 2
    return C


# ------------------------------------------------------------------ kinematics
def p3_from_helix(qp, lam, phi):
    p = 1.0 / np.abs(qp)
    return np.stack([p * np.cos(lam) * np.cos(phi), p * np.cos(lam) * np.sin(phi), p * np.sin(lam)], -1)


def helix_from_p3(p3, q):
    p = np.linalg.norm(p3, axis=-1)
    return q / p, np.arcsin(p3[..., 2] / p), np.arctan2(p3[..., 1], p3[..., 0])


def mass(tracks):
    """tracks: list of (qp, lam, phi) arrays; masses from MASSES."""
    E = 0.0
    P = 0.0
    for (qp, lam, phi), m in zip(tracks, MASSES):
        p3 = p3_from_helix(qp, lam, phi)
        E = E + np.sqrt(np.sum(p3 ** 2, -1) + m * m)
        P = P + p3
    return np.sqrt(np.maximum(E ** 2 - np.sum(P ** 2, -1), 0.0))


def jacobians(tracks):
    """Analytic J_i = dm/d(q/p, lambda, phi) for each track, shape (N,3) each. Note Eq. (4)."""
    p3s, Es = [], []
    for (qp, lam, phi), m in zip(tracks, MASSES):
        p3 = p3_from_helix(qp, lam, phi)
        p3s.append(p3)
        Es.append(np.sqrt(np.sum(p3 ** 2, -1) + m * m))
    E = sum(Es)
    P = sum(p3s)
    M = np.sqrt(np.maximum(E ** 2 - np.sum(P ** 2, -1), 0.0))
    Js = []
    for (qp, lam, phi), p3, Ei in zip(tracks, p3s, Es):
        g = (E[:, None] * p3 / Ei[:, None] - P) / M[:, None]
        p = 1.0 / np.abs(qp)
        q = np.sign(qp)
        e_lam = np.stack([-np.sin(lam) * np.cos(phi), -np.sin(lam) * np.sin(phi), np.cos(lam)], -1)
        e_phi = np.stack([-np.sin(phi), np.cos(phi), np.zeros_like(phi)], -1)
        Js.append(np.stack([-q * p * np.sum(g * p3, -1),
                            p * np.sum(g * e_lam, -1),
                            p * np.cos(lam) * np.sum(g * e_phi, -1)], -1))
    return M, Js


def sigma_m(tracks, covs):
    M, Js = jacobians(tracks)
    var = sum(np.einsum("ni,nij,nj->n", J, C, J) for J, C in zip(Js, covs))
    return M, np.sqrt(var)


def boost(p4, P4):
    M = np.sqrt(P4[:, 0] ** 2 - np.sum(P4[:, 1:] ** 2, 1))
    b = P4[:, 1:] / P4[:, [0]]
    b2 = np.sum(b ** 2, 1)
    g = P4[:, 0] / M
    bp = np.sum(p4[:, 1:] * b, 1)
    f = np.where(b2 > 0, (g - 1) / np.where(b2 > 0, b2, 1), 0)
    return np.column_stack([g * (p4[:, 0] + bp), p4[:, 1:] + (f * bp)[:, None] * b + (g * p4[:, 0])[:, None] * b])


def two_body(P4, m1, m2):
    M = np.sqrt(P4[:, 0] ** 2 - np.sum(P4[:, 1:] ** 2, 1))
    ps = np.sqrt((M ** 2 - (m1 + m2) ** 2) * (M ** 2 - (m1 - m2) ** 2)) / (2 * M)
    cz = rng.uniform(-1, 1, len(M))
    ph = rng.uniform(0, 2 * np.pi, len(M))
    u = np.column_stack([np.sqrt(1 - cz ** 2) * np.cos(ph), np.sqrt(1 - cz ** 2) * np.sin(ph), cz])
    d1 = np.column_stack([np.sqrt(ps ** 2 + m1 ** 2), ps[:, None] * u])
    d2 = np.column_stack([np.sqrt(ps ** 2 + m2 ** 2), -ps[:, None] * u])
    return boost(d1, P4), boost(d2, P4)


def generate(n):
    pt = 3.0 + rng.exponential(5.0, n)
    eta = rng.uniform(-2.0, 2.0, n)
    phi = rng.uniform(-np.pi, np.pi, n)
    p3 = np.column_stack([pt * np.cos(phi), pt * np.sin(phi), pt * np.sinh(eta)])
    Ds = np.column_stack([np.sqrt(np.sum(p3 ** 2, 1) + MDS ** 2), p3])
    ph4, pi4 = two_body(Ds, MPHI, MPI)
    k1, k2 = two_body(ph4, MK, MK)
    qds = rng.choice([-1.0, 1.0], n)
    charges = (qds, -qds, qds)
    trk = [helix_from_p3(t[:, 1:], q) for t, q in zip((k1, k2, pi4), charges)]
    # acceptance as in the ntuplizer: pT > 0.7 GeV, |eta| < 2.4 for all tracks
    ok = np.ones(n, bool)
    for qp, lam, ph in trk:
        p = 1 / np.abs(qp)
        ok &= (p * np.cos(lam) > 0.7) & (np.abs(np.arcsinh(np.tan(lam))) < 2.4)
    return [tuple(x[ok] for x in t) for t in trk]


def smear(truth, cov_fn):
    out = []
    for qp, lam, phi in truth:
        C = cov_fn(qp, lam, phi)
        L = np.linalg.cholesky(C)
        d = np.einsum("nij,nj->ni", L, rng.standard_normal((len(qp), 3)))
        out.append((qp + d[:, 0], lam + d[:, 1], phi + d[:, 2]))
    return out


def width(x):
    q = np.percentile(x, [25, 75])
    return (q[1] - q[0]) / 1.349


def deciles(key, nb=10, edges=None):
    if edges is None:
        edges = np.quantile(key, np.linspace(0, 1, nb + 1))
    return np.clip(np.digitize(key, edges[1:-1]), 0, nb - 1), edges


# ------------------------------------------------------------------ samples
truth = generate(400_000)
N = len(truth[0][0])
NUM["n_candidates"] = int(N)
m_true = mass(truth)
NUM["max_truth_mass_deviation_GeV"] = float(np.max(np.abs(m_true - MDS)))


def cov_true(qp, lam, phi, k=1.0):
    return add_cal(cov_reported(qp, lam, phi), qp, lam, k)


mc = smear(truth, cov_reported)                 # uncalibrated MC
data = smear(truth, cov_true)                   # data, or calibrated MC
cov_mc = [cov_reported(*t) for t in mc]
cov_data_r = [cov_reported(*t) for t in data]
cov_data_c = [add_cal(C, t[0], t[1]) for C, t in zip(cov_data_r, data)]

m_mc, s_mc = sigma_m(mc, cov_mc)
m_d, s_d_r = sigma_m(data, cov_data_r)
_, s_d_c = sigma_m(data, cov_data_c)

NUM["mass_width_MeV"] = dict(mc=1e3 * width(m_mc - MDS), data=1e3 * width(m_d - MDS))
NUM["median_sigma_MeV"] = dict(mc=1e3 * float(np.median(s_mc)), data_reported=1e3 * float(np.median(s_d_r)),
                               data_with_cal=1e3 * float(np.median(s_d_c)))
NUM["sigma_range_MeV_5_95"] = [1e3 * float(x) for x in np.percentile(s_d_c, [5, 95])]

# ------------------------------------------------------------------ 1. Jacobian check
sub = [tuple(x[:2000] for x in t) for t in data]
_, Jan = jacobians(sub)
worst = 0.0
for i in range(3):
    for j in range(3):
        h = 1e-5 * (np.abs(sub[i][0]) if j == 0 else np.ones(2000))

        def shifted(s):
            tr = [list(t) for t in sub]
            tr[i][j] = tr[i][j] + s
            return mass([tuple(t) for t in tr])

        fd = (shifted(h) - shifted(-h)) / (2 * h)
        worst = max(worst, float(np.max(np.abs(fd - Jan[i][:, j]) / np.max(np.abs(Jan[i][:, j])))))
NUM["jacobian_max_rel_err"] = worst

# ------------------------------------------------------------------ 2. linearity
nlin, nrep = 1000, 4000
ratios = []
for c in range(nlin):
    t1 = [tuple(np.full(nrep, x[c]) for x in t) for t in data]
    C1 = [np.repeat(C[c][None], nrep, 0) for C in cov_data_c]
    m_c, s_c = sigma_m([tuple(x[:1] for x in t) for t in t1], [C[:1] for C in C1])
    toys = []
    for (qp, lam, phi), C in zip(t1, C1):
        L = np.linalg.cholesky(C)
        d = np.einsum("nij,nj->ni", L, rng.standard_normal((nrep, 3)))
        toys.append((qp + d[:, 0], lam + d[:, 1], phi + d[:, 2]))
    ratios.append(np.std(mass(toys)) / s_c[0])
ratios = np.array(ratios)
NUM["linearity"] = dict(n_candidates=nlin, n_resamples=nrep, mean_ratio=float(np.mean(ratios)),
                        std_ratio=float(np.std(ratios)), expected_stat_spread=float(1 / np.sqrt(2 * nrep)),
                        max_abs_dev=float(np.max(np.abs(ratios - 1))))

# ------------------------------------------------------------------ 3. contributions
_, Jd = jacobians(data)
contrib = {}
for name, J, C in zip(NAMES, Jd, cov_data_c):
    contrib[name] = dict(qp=J[:, 0] ** 2 * C[:, 0, 0], lam=J[:, 1] ** 2 * C[:, 1, 1],
                         phi=J[:, 2] ** 2 * C[:, 2, 2], corr=2 * J[:, 0] * J[:, 2] * C[:, 0, 2])
tot = s_d_c ** 2
NUM["variance_fractions"] = {n: {k: float(np.mean(v / tot)) for k, v in d.items()} for n, d in contrib.items()}
NUM["variance_fraction_qp_total"] = float(sum(np.mean(contrib[n]["qp"] / tot) for n in NAMES))
NUM["variance_fraction_angles_total"] = float(sum(np.mean((contrib[n]["lam"] + contrib[n]["phi"]) / tot) for n in NAMES))
NUM["variance_fraction_corr_total"] = float(sum(np.mean(contrib[n]["corr"] / tot) for n in NAMES))

# ------------------------------------------------------------------ 4. pulls
pull = dict(A=(m_mc - MDS) / s_mc, B=(m_d - MDS) / s_d_r, C=(m_d - MDS) / s_d_c)
cov_diag = []
for C in cov_data_c:
    D = C.copy()
    D[:, 0, 2] = D[:, 2, 0] = 0.0
    cov_diag.append(D)
_, s_d_diag = sigma_m(data, cov_diag)
pull["D"] = (m_d - MDS) / s_d_diag
NUM["pull_width"] = {k: width(v) for k, v in pull.items()}
dec = {}
for k, key in (("A", s_mc), ("B", s_d_r), ("C", s_d_c), ("D", s_d_diag)):
    idx, _ = deciles(key)
    dec[k] = [width(pull[k][idx == b]) for b in range(10)]
NUM["pull_width_deciles"] = dec

# statistical precision of the IQR width estimator
for nsub in (1_000, 10_000, 100_000):
    w = [width(rng.standard_normal(nsub)) for _ in range(400)]
    NUM.setdefault("width_stat_precision", {})[str(nsub)] = float(np.std(w))
NUM["width_stat_precision_coeff"] = float(NUM["width_stat_precision"]["10000"] * np.sqrt(10_000))

# ------------------------------------------------------------------ 5. scan of the calibration size
ks = [0.0, 0.5, 1.0, 1.5, 2.0, 3.0]
scan_r, scan_c = [], []
truth_s = [tuple(x[:100_000] for x in t) for t in truth]
for k in ks:
    d_k = smear(truth_s, lambda a, b, c: cov_true(a, b, c, k))
    Cr = [cov_reported(*t) for t in d_k]
    Cc = [add_cal(C, t[0], t[1], k) for C, t in zip(Cr, d_k)]
    mk, sr = sigma_m(d_k, Cr)
    _, sc = sigma_m(d_k, Cc)
    scan_r.append(width((mk - MDS) / sr))
    scan_c.append(width((mk - MDS) / sc))
NUM["scan"] = dict(k=ks, pull_without_cal=scan_r, pull_with_cal=scan_c)

# ------------------------------------------------------------------ 6. width vs predicted sigma
def width_vs_sigma(res, key):
    idx, _ = deciles(key)
    x = np.array([np.mean(key[idx == b]) for b in range(10)])
    y = np.array([width(res[idx == b]) for b in range(10)])
    return x, y, float(np.sum(x * y) / np.sum(x * x))


x_r, y_r, slope_r = width_vs_sigma(m_d - MDS, s_d_r)
x_c, y_c, slope_c = width_vs_sigma(m_d - MDS, s_d_c)
NUM["width_vs_sigma_slope"] = dict(without_cal=slope_r, with_cal=slope_c)

# ------------------------------------------------------------------ 7. category migration
idx_c, edges_c = deciles(s_d_c)
idx_r, _ = deciles(s_d_r, edges=edges_c)
NUM["migration"] = dict(fraction_changing_decile=float(np.mean(idx_c != idx_r)),
                        median_ratio_sigma_cal_over_reported=float(np.median(s_d_c / s_d_r)))

# ------------------------------------------------------------------ 8. worked example
central = np.ones(len(s_d_c), bool)
for qp_, lam_, phi_ in data:
    central &= np.abs(np.arcsinh(np.tan(lam_))) < 0.7
cand = np.where(central)[0]
c0 = int(cand[np.argmin(np.abs(s_d_c[cand] - np.median(s_d_c[cand])))])
ex = dict(index=c0, tracks=[])
_, J0 = jacobians([tuple(x[c0:c0 + 1] for x in t) for t in data])
for name, t, J, Cr, Cc, m in zip(NAMES, data, J0, cov_data_r, cov_data_c, MASSES):
    qp, lam, phi = (float(x[c0]) for x in t)
    p = 1 / abs(qp)
    ex["tracks"].append(dict(name=name, q=int(np.sign(qp)), p=p, pt=p * np.cos(lam), eta=float(np.arcsinh(np.tan(lam))),
                             phi=phi, J=J[0].tolist(), sig_qp_rel_rep=float(np.sqrt(Cr[c0, 0, 0]) * p),
                             sig_qp_rel_tot=float(np.sqrt(Cc[c0, 0, 0]) * p),
                             sig_lam=float(np.sqrt(Cr[c0, 1, 1])), sig_phi=float(np.sqrt(Cr[c0, 2, 2])),
                             var_contrib_cal=float(J[0] @ Cc[c0] @ J[0])))
ex["m"] = float(m_d[c0])
ex["sigma_reported"] = float(s_d_r[c0])
ex["sigma_with_cal"] = float(s_d_c[c0])
NUM["worked_example"] = ex


# ------------------------------------------------------------------ 9. pion |eta| composition of the sigma deciles
etapi = np.abs(np.arcsinh(np.tan(data[2][1])))
idx_b, _ = deciles(s_d_r)
comp = []
for b_ in range(10):
    s_ = idx_b == b_
    comp.append(dict(decile=b_ + 1, frac_pion_forward=float(np.mean(etapi[s_] > 1.2)),
                     frac_pion_central=float(np.mean(etapi[s_] < 0.7)), mean_sigma_MeV=1e3 * float(np.mean(s_d_r[s_]))))
with open(os.path.join(OUT, "decile_composition.json"), "w") as f:
    json.dump(comp, f, indent=1)

# ------------------------------------------------------------------ test vectors for implementations
rows = []
for c in range(1000):
    row = []
    for t, C, m in zip(data, cov_data_r, MASSES):
        qp, lam, phi = (float(x[c]) for x in t)
        p = 1 / abs(qp)
        row += [p * np.cos(lam), float(np.arcsinh(np.tan(lam))), phi, int(np.sign(qp)), m,
                C[c, 0, 0], C[c, 0, 1], C[c, 0, 2], C[c, 1, 1], C[c, 1, 2], C[c, 2, 2]]
    row += [float(m_d[c]), float(s_d_r[c]), float(s_d_c[c])]
    rows.append(row)
hdr = []
for n in ("k1", "k2", "pi"):
    hdr += [f"{n}_{v}" for v in ("pt", "eta", "phi", "charge", "mass", "cov_qp_qp", "cov_qp_lam", "cov_qp_phi",
                                  "cov_lam_lam", "cov_lam_phi", "cov_phi_phi")]
hdr += ["m_expected", "sigma_reported_expected", "sigma_with_cal_expected"]
np.savetxt(os.path.join(OUT, "test_vectors.csv"), np.array(rows), delimiter=",", header=",".join(hdr),
           comments="", fmt="%.17g")

# ------------------------------------------------------------------ 10. what each assumption failing does
# Placed after everything else so it does not change the random numbers of the sections above.
def scaled(C, s_qp=1.0, s_ang=1.0):
    S = np.array([s_qp, s_ang, s_ang])
    return C * S[None, :, None] * S[None, None, :]


def pull_width_for(true_cov_fn, used_cov_fn, n=None):
    tr = [tuple(x[:n] for x in t) for t in truth]
    reco = smear(tr, true_cov_fn)
    covs = [used_cov_fn(*t) for t in reco]
    mm, ss = sigma_m(reco, covs)
    return width((mm - MDS) / ss)


sens = {}
# A1 fails: in MC the true q/p resolution is 10% larger than the reported one
sens["A1_mc_qp_10pc_larger"] = pull_width_for(lambda a, b, c: scaled(cov_reported(a, b, c), 1.1),
                                              lambda a, b, c: cov_reported(a, b, c))
# A2 fails: in data the reported q/p width is 10% larger than in MC for the same track
sens["A2_data_reported_qp_10pc_larger"] = pull_width_for(
    lambda a, b, c: cov_true(a, b, c),
    lambda a, b, c: add_cal(scaled(cov_reported(a, b, c), 1.1), a, b))
# A3 fails: in data the true angular resolution is 20% larger than reported
sens["A3_data_angles_20pc_larger"] = pull_width_for(
    lambda a, b, c: add_cal(scaled(cov_reported(a, b, c), 1.0, 1.2), a, b),
    lambda a, b, c: cov_true(a, b, c))
# reference: all assumptions hold
sens["all_hold"] = pull_width_for(lambda a, b, c: cov_true(a, b, c), lambda a, b, c: cov_true(a, b, c))
NUM["sensitivity"] = sens
# per-track size of the q/p shortfall in data, central track at pT = 2 and 5 GeV
NUM["qp_shortfall_central"] = {str(ptv): float(np.hypot(rel_rep(np.array([ptv]), np.array([0.3])),
                                                         rel_cal(np.array([ptv]), np.array([0.3])))[0]
                                                / rel_rep(np.array([ptv]), np.array([0.3]))[0])
                               for ptv in (2.0, 5.0)}

with open(os.path.join(OUT, "numbers.json"), "w") as f:
    json.dump(NUM, f, indent=1)

# ------------------------------------------------------------------ figures
TAG = dict(ha="right", va="bottom", fontsize=9, color="0.45")
plt.rcParams.update({"font.size": 10, "axes.spines.top": False, "axes.spines.right": False})
CA, CB, CC, CD = "#1f77b4", "#d62728", "#2ca02c", "#9467bd"

# Fig 1: the three resolutions
pts = np.linspace(0.7, 12, 200)
fig, ax = plt.subplots(1, 2, figsize=(11, 3.9))
for r, ls, lab in ((0, "-", r"$|\eta|<0.7$"), (2, "--", r"$|\eta|>1.2$")):
    e = np.full_like(pts, (0.3, 0.95, 1.6)[r])
    rr, cc = rel_rep(pts, e), rel_cal(pts, e)
    ax[0].plot(pts, 1e3 * rr, color=CA, ls=ls, label=f"reported {lab}")
    ax[0].plot(pts, 1e3 * cc, color=CD, ls=ls, label=f"calibration term {lab}")
    ax[0].plot(pts, 1e3 * np.hypot(rr, cc), color=CB, ls=ls, label=f"true = quadrature sum {lab}")
ax[0].set_xlabel(r"track $p_T$ [GeV]")
ax[0].set_ylabel(r"relative momentum width $\sigma_p/p$ [$10^{-3}$]")
ax[0].set_title("(a) momentum widths in the toy")
ax[0].set_ylim(0, 17)
ax[0].legend(frameon=False, fontsize=7, ncol=2, loc="upper left")
b = np.linspace(-45, 45, 91)
ax[1].hist(1e3 * (m_mc - MDS), b, histtype="step", density=True, lw=1.6, color=CA,
           label=f"uncalibrated MC (width {NUM['mass_width_MeV']['mc']:.1f} MeV)")
ax[1].hist(1e3 * (m_d - MDS), b, histtype="step", density=True, lw=1.6, color=CB,
           label=f"data / calibrated MC (width {NUM['mass_width_MeV']['data']:.1f} MeV)")
ax[1].set_xlabel(r"$m_{KK\pi}-m_{D_s}$ [MeV]")
ax[1].set_title(r"(b) $m_{KK\pi}$ peak")
ax[1].set_ylim(0, 0.072)
ax[1].legend(frameon=False, fontsize=8, loc="upper left")
for a in ax:
    a.text(0.99, 0.01, "toy", transform=a.transAxes, **TAG)
plt.tight_layout()
plt.savefig(os.path.join(OUT, "fig1_resolutions.png"), dpi=160)
plt.close()

# Fig 2: contributions and linearity
fig, ax = plt.subplots(1, 2, figsize=(11, 3.9))
keys = ("qp", "lam", "phi", "corr")
labels = (r"$q/p$", r"$\lambda$", r"$\phi$", r"$2J_{q/p}J_\phi C_{q/p,\phi}$")
cols = (CB, CA, CC, CD)
bottom = np.zeros(3)
for k, lab, col in zip(keys, labels, cols):
    v = np.array([NUM["variance_fractions"][n][k] for n in NAMES])
    ax[0].bar(NAMES, v, bottom=bottom, color=col, label=lab, width=0.6)
    bottom += v
ax[0].set_ylabel(r"mean fraction of $\sigma^2(m)$")
ax[0].set_title(r"(a) where $\sigma^2(m)$ comes from")
ax[0].legend(frameon=False, fontsize=8)
ax[1].hist(ratios, bins=40, color="0.5", histtype="stepfilled", alpha=0.6)
ax[1].axvline(1, color="k", lw=1)
ax[1].set_xlabel(r"$\sigma(m)$ from 4000 resamples / linear $\sigma(m)$")
ax[1].set_ylabel("candidates")
ax[1].set_title(f"(b) linear propagation: mean ratio {NUM['linearity']['mean_ratio']:.4f}")
for a in ax:
    a.text(0.99, 0.01, "toy", transform=a.transAxes, **TAG)
plt.tight_layout()
plt.savefig(os.path.join(OUT, "fig2_terms_linearity.png"), dpi=160)
plt.close()

# Fig 3: pulls
fig, ax = plt.subplots(1, 2, figsize=(11, 3.9))
xr = np.linspace(-5, 5, 300)
lab = dict(A="A: uncal. MC, reported cov.", B="B: data, reported cov.",
           C=r"C: data, reported cov. + $\sigma_{cal}$", D=r"D: as C, $C_{q/p,\phi}$ dropped")
col = dict(A=CA, B=CB, C=CC, D=CD)
for k in "ABC":
    ax[0].hist(np.clip(pull[k], -5, 5), 100, range=(-5, 5), histtype="step", density=True, lw=1.5, color=col[k],
               label=f"{lab[k]} ({NUM['pull_width'][k]:.3f})")
ax[0].plot(xr, np.exp(-xr ** 2 / 2) / np.sqrt(2 * np.pi), "k--", lw=0.8, label="N(0,1)")
ax[0].set_xlabel(r"pull $(m-m_{D_s})/\sigma(m)$")
ax[0].set_title("(a) pulls; core width in brackets")
ax[0].legend(frameon=False, fontsize=7.5, loc="upper left")
for k in "ABCD":
    ax[1].plot(range(1, 11), dec[k], "o-", ms=4, color=col[k], label=lab[k])
ax[1].axhline(1, color="0.5", lw=0.8, ls="--")
ax[1].set_xlabel(r"decile of $\sigma(m)$ (1 = best resolution)")
ax[1].set_ylabel("pull core width")
ax[1].set_title(r"(b) pull width per $\sigma(m)$ decile")
ax[1].legend(frameon=False, fontsize=7.5)
for a in ax:
    a.text(0.99, 0.01, "toy", transform=a.transAxes, **TAG)
plt.tight_layout()
plt.savefig(os.path.join(OUT, "fig3_pulls.png"), dpi=160)
plt.close()

# Fig 4: scan and data check
fig, ax = plt.subplots(1, 2, figsize=(11, 3.9))
ax[0].plot(ks, scan_r, "o-", color=CB, label=r"without $\sigma_{cal}$")
ax[0].plot(ks, scan_c, "^-", color=CC, label=r"with $\sigma_{cal}$")
ax[0].axhline(1, color="0.5", lw=0.8, ls="--")
ax[0].set_xlabel(r"size of the missing resolution, in units of the v3 $\sigma_{cal}$")
ax[0].set_ylabel("pull core width")
ax[0].set_title("(a) pull width vs size of the missing term")
ax[0].legend(frameon=False, fontsize=8)
ax[1].plot(1e3 * x_r, y_r / x_r, "o-", color=CB, label=fr"without $\sigma_{{cal}}$ (slope through origin {slope_r:.3f})")
ax[1].plot(1e3 * x_c, y_c / x_c, "^-", color=CC, label=fr"with $\sigma_{{cal}}$ (slope through origin {slope_c:.3f})")
ax[1].axhline(1, color="0.5", ls="--", lw=0.8)
ax[1].set_xlabel(r"mean predicted $\sigma(m)$ in decile [MeV]")
ax[1].set_ylabel("measured mass width / predicted $\\sigma(m)$")
ax[1].set_title("(b) the data check: measured / predicted width")
ax[1].legend(frameon=False, fontsize=8)
for a in ax:
    a.text(0.99, 0.01, "toy", transform=a.transAxes, **TAG)
plt.tight_layout()
plt.savefig(os.path.join(OUT, "fig4_scan_datacheck.png"), dpi=160)
plt.close()

print(json.dumps({k: v for k, v in NUM.items() if k not in ("worked_example", "pull_width_deciles")}, indent=1))
