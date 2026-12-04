#!/usr/bin/env python3
"""Fake R(Ds)-like ntuples from the toy of the note, for a dry run of sigma_m_tests.py.

    python3 make_fake_ntuples.py OUTDIR [--fail A1|A2|A3] [--n 300000]

Writes OUTDIR/{mc_uncal,mc_cal,data}.root (tree "rds"), with the branch names of config_fake.json.
Physics: Ds -> phi pi -> K K pi at a displaced vertex (Bs + Ds flight); tracks smeared in (q/p, lambda, phi)
with the toy covariance; track parameters quoted at the point of closest approach to the PV (0,0), so phi
includes the bending between the decay vertex and that point. Vertex momenta (no bending) are stored too.
Data = signal + background (parent mass flat in 1.89-2.05 GeV).
--fail injects one assumption failure: A1 (MC q/p resolution 10% larger than reported),
A2 (data reported q/p width 10% larger than in MC), A3 (data angular resolution 20% worse).
"""
import argparse
import os

import numpy as np

ap = argparse.ArgumentParser()
ap.add_argument("outdir")
ap.add_argument("--fail", default=None, choices=[None, "A1", "A2", "A3"])
ap.add_argument("--n", type=int, default=300_000)
ap.add_argument("--seed", type=int, default=7)
a = ap.parse_args()
os.makedirs(a.outdir, exist_ok=True)
rng = np.random.default_rng(a.seed)

MDS, MPHI, MK, MPI = 1.96835, 1.019461, 0.493677, 0.13957039
A_R, C_R = np.array([7e-3, 9e-3, 12e-3]), 1.5e-4
ANG0, ANG1, RHO = 0.3e-3, 1.5e-3, 0.4
A_CAL, C_CAL = np.array([np.sqrt(9.8e-6), np.sqrt(10.6e-6), 0.0]), np.sqrt(8.6e-8)
KB = 0.299792458 * 3.8


def region(eta):
    ae = np.abs(eta)
    return np.where(ae < 0.7, 0, np.where(ae < 1.2, 1, 2))


def cov_rep(pt, eta, scale_qp=1.0, scale_ang=1.0):
    p = pt * np.cosh(eta)
    s_qp = scale_qp * np.sqrt(A_R[region(eta)] ** 2 + (C_R * pt) ** 2) / p
    s_an = scale_ang * np.sqrt(ANG0 ** 2 + (ANG1 / p) ** 2)
    C = np.zeros((len(pt), 3, 3))
    C[:, 0, 0] = s_qp ** 2
    C[:, 1, 1] = C[:, 2, 2] = s_an ** 2
    C[:, 0, 2] = C[:, 2, 0] = RHO * s_qp * s_an
    return C


def cal_rel(pt, eta):
    return np.sqrt(A_CAL[region(eta)] ** 2 + (C_CAL * pt) ** 2)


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
    ps = np.sqrt(np.maximum((M ** 2 - (m1 + m2) ** 2) * (M ** 2 - (m1 - m2) ** 2), 0)) / (2 * M)
    cz = rng.uniform(-1, 1, len(M))
    ph = rng.uniform(0, 2 * np.pi, len(M))
    u = np.column_stack([np.sqrt(1 - cz ** 2) * np.cos(ph), np.sqrt(1 - cz ** 2) * np.sin(ph), cz])
    d1 = np.column_stack([np.sqrt(ps ** 2 + m1 ** 2), ps[:, None] * u])
    d2 = np.column_stack([np.sqrt(ps ** 2 + m2 ** 2), -ps[:, None] * u])
    return boost(d1, P4), boost(d2, P4)


def kin(p3):
    pt = np.hypot(p3[:, 0], p3[:, 1])
    return pt, np.arcsinh(p3[:, 2] / pt), np.arctan2(p3[:, 1], p3[:, 0])


def generate(n, parent_mass=None):
    pt = 3.0 + rng.exponential(5.0, n)
    eta = rng.uniform(-2.0, 2.0, n)
    phi = rng.uniform(-np.pi, np.pi, n)
    M = np.full(n, MDS) if parent_mass is None else parent_mass
    p3 = np.column_stack([pt * np.cos(phi), pt * np.sin(phi), pt * np.sinh(eta)])
    P = np.column_stack([np.sqrt(np.sum(p3 ** 2, 1) + M ** 2), p3])
    ph4, pi4 = two_body(P, MPHI, MPI)
    k1, k2 = two_body(ph4, MK, MK)
    q = rng.choice([-1.0, 1.0], n)
    lt = rng.exponential(455e-6 * 1.4 * pt / 5.367) + rng.exponential(151e-6 * pt / 1.968)  # metres
    vx, vy = lt * np.cos(phi), lt * np.sin(phi)
    return [(k1[:, 1:], q), (k2[:, 1:], -q), (pi4[:, 1:], q)], vx, vy, lt


def reco(tracks, vx, vy, smear_cov_fn, rep_cov_fn, calib=False):
    """Smear at the vertex, then quote phi at the PCA to (0,0). Returns per-track dict."""
    out = []
    for p3, q in tracks:
        pt, eta, phi = kin(p3)
        Ct = smear_cov_fn(pt, eta)
        L = np.linalg.cholesky(Ct)
        d = np.einsum("nij,nj->ni", L, rng.standard_normal((len(pt), 3)))
        p = pt * np.cosh(eta)
        qp = q / p + d[:, 0]
        lam = np.arcsin(np.tanh(eta)) + d[:, 1]
        ph_v = phi + d[:, 2]
        p_r = 1 / np.abs(qp)
        pt_r, eta_r = p_r * np.cos(lam), np.arcsinh(np.tan(lam))
        f = np.ones(len(pt))
        if calib:  # calibration smear on top of the uncalibrated reco
            f = 1 + cal_rel(pt_r, eta_r) * rng.standard_normal(len(pt))
        cov = rep_cov_fn(pt_r, eta_r)  # covariance of the (uncorrected) track
        Ltr = (vx * np.cos(ph_v) + vy * np.sin(ph_v))
        ph_ref = ph_v + q * KB * Ltr / pt_r  # backwards from the vertex to the PCA
        out.append(dict(pt=pt_r * f, eta=eta_r, phi=(ph_ref + np.pi) % (2 * np.pi) - np.pi, charge=q, cov=cov,
                        rf_pt=pt_r * f, rf_eta=eta_r, rf_phi=(ph_v + np.pi) % (2 * np.pi) - np.pi, f=f,
                        gen_pt=pt, gen_eta=eta, gen_phi=phi))
    return out


def mass(trk):
    ms = (MK, MK, MPI)
    E = P = 0
    for t, m in zip(trk, ms):
        p3 = np.column_stack([t["pt"] * np.cos(t["phi"]), t["pt"] * np.sin(t["phi"]), t["pt"] * np.sinh(t["eta"])])
        E = E + np.sqrt(np.sum(p3 ** 2, 1) + m * m)
        P = P + p3
    return np.sqrt(np.maximum(E ** 2 - np.sum(P ** 2, 1), 0))


def write(path, trk, vx, vy, lt, is_mc, extra=None):
    import uproot
    names = ("k1", "k2", "pi")
    cols = {}
    for n_, t in zip(names, trk):
        for k in ("pt", "eta", "phi", "charge", "rf_pt", "rf_eta", "rf_phi"):
            cols[f"{n_}_{k}"] = t[k]
        for k, (i, j) in {"qoverp_qoverp": (0, 0), "qoverp_lambda": (0, 1), "qoverp_phi": (0, 2),
                          "lambda_lambda": (1, 1), "lambda_phi": (1, 2), "phi_phi": (2, 2)}.items():
            cols[f"{n_}_cov_{k}"] = t["cov"][:, i, j]
        if is_mc:
            for k in ("gen_pt", "gen_eta", "gen_phi"):
                cols[f"{n_}_{k}"] = t[k]
            cols[f"{n_}_gen_vx"] = vx * 100
            cols[f"{n_}_gen_vy"] = vy * 100
            cols[f"{n_}_calib_f"] = t["f"]
    cols["pv_x"] = np.zeros(len(vx))
    cols["pv_y"] = np.zeros(len(vx))
    cols["kkpi_mass"] = mass(trk)
    if is_mc:
        cols["gen_ds_lxy"] = lt * 100
    if extra:
        cols.update(extra)
    with uproot.recreate(path) as f:
        f["rds"] = {k: np.asarray(v, dtype=np.float64) for k, v in cols.items()}


n = a.n
sm_mc = (lambda pt, eta: cov_rep(pt, eta, 1.1)) if a.fail == "A1" else cov_rep
rep_data = (lambda pt, eta: cov_rep(pt, eta, 1.1)) if a.fail == "A2" else cov_rep


def sm_data(pt, eta):
    C = cov_rep(pt, eta, 1.1 if a.fail == "A1" else 1.0, 1.2 if a.fail == "A3" else 1.0)
    p = pt * np.cosh(eta)
    C[:, 0, 0] += (cal_rel(pt, eta) / p) ** 2
    return C


# MC uncalibrated (truth-matched signal only)
trk, vx, vy, lt = generate(n)
write(os.path.join(a.outdir, "mc_uncal.root"), reco(trk, vx, vy, sm_mc, cov_rep), vx, vy, lt, True,
      extra={"is_signal": np.ones(n)})
# MC calibrated: uncalibrated reco, then the calibration smear f
trk, vx, vy, lt = generate(n)
write(os.path.join(a.outdir, "mc_cal.root"), reco(trk, vx, vy, sm_mc, cov_rep, calib=True), vx, vy, lt, True,
      extra={"is_signal": np.ones(n)})
# data: signal with the true resolution + background with flat parent mass
ns, nb = n, int(0.8 * n)
trk_s, vx_s, vy_s, _ = generate(ns)
trk_b, vx_b, vy_b, _ = generate(nb, parent_mass=rng.uniform(1.89, 2.05, nb))
rs = reco(trk_s, vx_s, vy_s, sm_data, rep_data)
rb = reco(trk_b, vx_b, vy_b, sm_data, rep_data)
merged = [{k: (np.concatenate([x[k], y[k]]) if k != "cov" else np.concatenate([x[k], y[k]])) for k in x} for x, y in
          zip(rs, rb)]
write(os.path.join(a.outdir, "data.root"), merged, np.concatenate([vx_s, vx_b]), np.concatenate([vy_s, vy_b]),
      None, False)
print("written", a.outdir, "fail =", a.fail)
