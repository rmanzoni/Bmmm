"""cmsplot sample configuration for the R(Ds) data/MC stacks (AN-24-173 v4).

    RDS_SKIMS=/work/manzoni/rds/plots_rds/skims/v1 RDS_NORM=<norm.json> RDS_REGION=presel \
        python3 plot.py --config samples_rds.py --label v1_presel

Inputs are the skims of skim.py (trigger HLT_Mu7_IP4 + muon match, AN offline
selection without Lxy(Ds) and Iso cuts, all candidates, MC truth-matched,
veto flags stored; no veto applied unless RDS_VETO=dp). Components, as AN Fig. 11:

  signals   signal MC, gen_cand 0-3 (Ds mu, Ds* mu, Ds tau, Ds* tau), at the
            generated fractions
  Hb        Hb MC, gen_cand 10-15 (Bs feed-down, Bs double charm, B0, B+,
            Lb, other b), weighted by lambda_Hb (AN eq. 15)
  comb.     data, mu-pi wrong sign (charge_class 1), no sign-flip weights
  data      charge_class 0

Normalisation (norm_fit.py): s_mc for signals + Hb, s_comb for comb., from
the m(KKpi) fit. No pileup, trigger-SF, form-factor or other corrections.
"""
import os
import glob
import json
import numpy as np
import sys as _sysp
from cmsplot import Sample
# helper modules (skimio, signflip, bdt, rds_selection, ../mass_resolution) from the
# source tree: submit_slurm snapshots only this config, and /work is mounted on the WNs
_SRC = "/work/manzoni/rds/CMSSW_16_0_8/src/Bmmm/Analysis/test/rds"
for _d in ("plots", "mass_resolution"):
    if os.path.join(_SRC, _d) not in _sysp.path:
        _sysp.path.append(os.path.join(_SRC, _d))

SKIMS = os.environ.get("RDS_SKIMS", "/work/manzoni/rds/plots_rds/skims/v1")
NORM = os.environ.get("RDS_NORM", os.path.join(SKIMS, "norm", "norm.json"))
REGION = os.environ.get("RDS_REGION", "presel")

COM = 13
LUMI = None                     # normalised to data, no luminosity (AN Sec. 4)
EXTRA = "Private Work"

M_DS, M_BS = 1.96835, 5.36692
# D+ reflection veto: off by default (5 Nov 2026, until the reflection
# question is understood); RDS_VETO=dp applies it
VETO = "(pass_veto_dp > 0)" if os.environ.get("RDS_VETO", "") == "dp" else "(kkpi_mass > 0)"
# RDS_VETO=dp,lc (2 Dec 2026): D+ and Lambda_c reflection vetoes
if os.environ.get("RDS_VETO", "") == "dp,lc":
    VETO = "(pass_veto_dp > 0) & (pass_veto_lc > 0)"
DSWIN = "(np.abs(kkpi_mass - %.5f) < 0.060)" % M_DS
REGIONS = {
    # name: numpy selection on the skim columns
    "presel":   "%s & %s" % (VETO, DSWIN),
    "peak":     "%s & (np.abs(kkpi_mass - %.5f) < 0.030)" % (VETO, M_DS),
    "sb":       "%s & %s & (np.abs(kkpi_mass - %.5f) > 0.035)" % (VETO, DSWIN, M_DS),
    "highmass": "%s & %s & (mass > %.5f)" % (VETO, DSWIN, M_BS),
    "lowmass":  "%s & %s & (mass < %.5f)" % (VETO, DSWIN, M_BS),
    "kkpi_all": VETO,
    # BDT regions: need the score columns (bdt_score5) in the skims
    "bdt":      "%s & %s & (bdt_score5 < 0.1)" % (VETO, DSWIN),
    "bdt_tight": "%s & %s & (bdt_score5 < 0.01)" % (VETO, DSWIN),
    "bdt_peak": "%s & (np.abs(kkpi_mass - %.5f) < 0.030) & (bdt_score5 < 0.1)" % (VETO, M_DS),
    # m(KKpi) sidebands after the BDT cuts (35-60 MeV, ~no Ds): direct test of the comb. template
    "bdt_sb":   "%s & %s & (np.abs(kkpi_mass - %.5f) > 0.035) & (bdt_score5 < 0.1)" % (VETO, DSWIN, M_DS),
    "bdt_tight_sb": "%s & %s & (np.abs(kkpi_mass - %.5f) > 0.035) & (bdt_score5 < 0.01)" % (VETO, DSWIN, M_DS),
}
SEL = REGIONS[REGION]

norm = json.load(open(NORM)) if os.path.exists(NORM) else {}
S_MC = norm.get("s_mc", 1.0)
S_COMB = norm.get("s_comb", 1.0)
LAMBDA_HB = norm.get("lambda_hb") or 1.0


def files(sample):
    # /pnfs skim files of the DONE tasks; plot.py --xrootd-prefix rewrites
    # them for the worker nodes
    from skimio import skim_files
    return skim_files(SKIMS, sample)


# AN Fig. 11 palette order
C = ["#3f90da", "#ffa90e", "#bd1f01", "#94a4a2", "#832db6", "#a96b59", "#e76300", "#b9ac70",
     "#717581", "#92dadd"]
SIG_MAP = {
    1: (r"$B_s\to D_s^{*}\mu\nu$", C[0], False),
    0: (r"$B_s\to D_s\mu\nu$", C[1], False),
    3: (r"$B_s\to D_s^{*}\tau\nu$", C[2], True),
    2: (r"$B_s\to D_s\tau\nu$", "#e42536", True),
}
HB_MAP = {
    10: (r"$B_s\to D_s+\mu$ (fd)", C[4], False),
    11: (r"$B_s\to D_s+\mu$ (cc)", C[5], False),
    12: (r"$B^0\to D_s+\mu$", C[6], False),
    13: (r"$B^\pm\to D_s+\mu$", C[7], False),
    14: (r"$\Lambda_b\to D_s+\mu$", C[8], False),
    15: (r"other b $\to D_s+\mu$", C[9], False),
}

# sign-flip weights on the wrong-sign template (signflip.py), RDS_SIGNFLIP=<work dir>
SIGNFLIP = os.environ.get("RDS_SIGNFLIP", "")
_comb_wf = {}
if SIGNFLIP:
    import sys as _s0
    _s0.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
    import signflip as _SF
    _comb_wf = {"signflip": _SF.weight_factor(SIGNFLIP)}

# KK S-wave amplitude weight on the phi-pi-only MC (signal, Hb): RDS_SWAVE=<fit json> (swave_weight.py);
# use it with a norm json from norm_fit.py --swave (same json). RDS_SWAVE_SMC: extra s_mc factor, default 1
SWAVE = os.environ.get("RDS_SWAVE", "")
_mc_wf = {}
if SWAVE:
    import swave_weight as _SW
    _mc_wf = {"swave": _SW.weight_factor(SWAVE)}
    S_MC *= float(os.environ.get("RDS_SWAVE_SMC", "1"))
# SVS -> D_DALITZ GEN weight on the phi-pi-only MC (signal, Hb): RDS_DALITZ=<map json> (dalitz_weight.py),
# baseline Ds decay-model correction (the data-fit RDS_SWAVE becomes its systematic; don't use both).
# Use it with a norm json from norm_fit.py --dalitz (same json).
if os.environ.get("RDS_DALITZ", ""):
    assert not SWAVE, "RDS_DALITZ and RDS_SWAVE are alternatives"
    import dalitz_weight as _DW
    _mc_wf = {"dalitz": _DW.weight_factor(os.environ["RDS_DALITZ"])}
# pion momentum-sharing correction on the MC (signal, Hb): RDS_PIW=<json> (pion_weight.py). Off by default.
if os.environ.get("RDS_PIW", ""):
    import pion_weight as _PW
    _mc_wf = dict(_mc_wf, pion=_PW.weight_factor(os.environ["RDS_PIW"]))
# b-hadron kinematics (gen Bs pT) data/MC weight on the MC (signal, Hb gen_cand 0-3): RDS_BKIN=<json>
# (bkin_weight.py; Hb backgrounds have no gen b kinematics -> w = 1). Use with norm_fit.py --bkin. Off by default.
if os.environ.get("RDS_BKIN", ""):
    import bkin_weight as _BK
    _mc_wf = dict(_mc_wf, bkin=_BK.weight_factor(os.environ["RDS_BKIN"]))
# nPV weight on the MC as a whole (signal, Hb): RDS_NPVW=<json>, may contain '{region}' (npv_weight.py;
# w = (data - comb) / MC per nPV bin, derived from the stacks with the same norm json -> keep that norm json,
# the comb. template is unchanged). Off by default.
if os.environ.get("RDS_NPVW", ""):
    import npv_weight as _NW
    _mc_wf = dict(_mc_wf, npv=_NW.weight_factor(os.environ["RDS_NPVW"].replace("{region}", REGION)))

# muon trigger scale factors on the MC (signal, Hb): RDS_TRIGSF=<json>[:<map>] (trigsf_weight.py; 4 Dec 2026,
# HLT_Mu7_IP4 2018D map). Use with a norm json from norm_fit.py --trigsf (same spec). Off by default.
if os.environ.get("RDS_TRIGSF", ""):
    import trigsf_weight as _TS
    _mc_wf = dict(_mc_wf, trigsf=_TS.weight_factor(os.environ["RDS_TRIGSF"]))
# muon medium-ID scale factors on the MC (signal, Hb): RDS_MUIDSF=<dir>[:nominal|systup|systdown] or "1" for the default
# payload (muid_weight.py; Muon POG UL2018, JPsi < 30 GeV, Z above). Use with norm_fit.py --muidsf. Off by default.
if os.environ.get("RDS_MUIDSF", ""):
    import muid_weight as _MI
    _mc_wf = dict(_mc_wf, muidsf=_MI.weight_factor("" if os.environ["RDS_MUIDSF"] == "1" else os.environ["RDS_MUIDSF"]))

samples = [
    Sample("comb", files("data"), label="Comb. + fakes" + (" (sign-flip w.)" if SIGNFLIP else ""),
           color="#bdbdbd", scale=S_COMB, weight_factors=_comb_wf,
           selection="(charge_class == 1) & %s" % SEL),
    Sample("hb", files("hb"), scale=S_MC * LAMBDA_HB, split_by="gen_cand", split_map=HB_MAP, weight_factors=_mc_wf,
           selection="(charge_class == 0) & (gen_cand >= 10) & (gen_cand <= 15) & %s" % SEL),
    Sample("signal", files("signal"), scale=S_MC, split_by="gen_cand", split_map=SIG_MAP, weight_factors=_mc_wf,
           selection="(charge_class == 0) & (gen_cand >= 0) & (gen_cand <= 3) & %s" % SEL),
    Sample("data", files("data"), label="Data", is_data=True,
           selection="(charge_class == 0) & %s" % SEL),
]
samples = [s for s in samples if s.files]

BINNING = {
    "kkpi_mass": (48, M_DS - 0.06, M_DS + 0.06) if REGION != "kkpi_all" else (80, 1.75, 2.15),
    "kk_mass": (40, 1.0, 1.04),
    "mass": (40, 2.0, 8.0),
    "free_coll_q2": (24, 0, 12), "free_xyz_bs_q2": (24, 0, 12),
    "free_math1_bs_q2": (24, 0, 12), "free_math2_bs_q2": (24, 0, 12),
    "free_coll_m_miss2": (30, -2, 10), "free_xyz_bs_m_miss2": (30, -2, 10),
    "free_math1_bs_m_miss2": (30, -2, 10), "free_math2_bs_m_miss2": (30, -2, 10),
    "free_coll_e_star_mu": (30, 0, 3), "free_xyz_bs_e_star_mu": (30, 0, 3),
    "refl_k1_as_pi": (60, 1.6, 2.2), "refl_k2_as_pi": (60, 1.6, 2.2),
    "refl_k1_as_p": (60, 2.0, 2.6), "refl_k2_as_p": (60, 2.0, 2.6),
}

# ----------------------------------------------------------------------------
# Mass uncertainties and pulls (5 Nov 2026). sigma(m_KKpi) as in the working
# note sigma_m_kkpi (mass_resolution/sigma_m_validation.py): raw track
# covariance, q/p row+col / calib_f, + the calibration term sigma_cal from the
# applier on the track's (p, pT, eta, q), no z -- computed here for data AND MC
# (the ntuple's kkpi_mass_err_cal is NaN in data). kkpi_mass_err / kk_mass_err:
# the ntuple branches, without sigma_cal. Pulls w.r.t. the PDG masses, so in
# data they include the combinatorial background like everything else.
import sys as _sys
_sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", "mass_resolution"))
from cmsplot.derived import Derived                                   # noqa: E402

M_PHI = 1.019461
_TRK = ("k1", "k2", "pi")
_SIGM_IN = tuple("%s_%s" % (t, c) for t in _TRK for c in
                 ("pt", "eta", "phi", "charge", "calib_f", "cov_qoverp_qoverp", "cov_qoverp_lambda",
                  "cov_qoverp_phi", "cov_lambda_lambda", "cov_lambda_phi", "cov_phi_phi"))


def _sigma_m_cal(a):
    import sigma_m_validation as V
    d = {k: np.asarray(a[k], dtype=np.float64) for k in _SIGM_IN}
    return V.sigma_m(d, "pt", True, V.sigma_cal(d, "pt"))[1]


def _ratio(num, den):
    num, den = np.asarray(num, np.float64), np.asarray(den, np.float64)
    return np.divide(num, den, out=np.full(len(num), np.nan), where=den > 0)


DERIVED = {
    "kkpi_mass_err_calnote": Derived(func=_sigma_m_cal, inputs=_SIGM_IN),
    "pull_kkpi": Derived(func=lambda a: _ratio(a["kkpi_mass"] - M_DS, a["kkpi_mass_err"]),
                         inputs=("kkpi_mass", "kkpi_mass_err")),
    "pull_kkpi_cal": Derived(func=lambda a: _ratio(a["kkpi_mass"] - M_DS, a["kkpi_mass_err_calnote"]),
                             inputs=("kkpi_mass", "kkpi_mass_err_calnote")),
    "pull_kk": Derived(func=lambda a: _ratio(a["kk_mass"] - M_PHI, a["kk_mass_err"]),
                       inputs=("kk_mass", "kk_mass_err")),
    "rel_kkpi_mass_err": Derived(func=lambda a: _ratio(a["kkpi_mass_err_calnote"], a["kkpi_mass"]),
                                 inputs=("kkpi_mass_err_calnote", "kkpi_mass")),
}
BINNING.update({
    "kkpi_mass_err": (50, 0.0, 0.025), "kkpi_mass_err_calnote": (50, 0.0, 0.025),
    "kk_mass_err": (50, 0.0, 0.004), "rel_kkpi_mass_err": (50, 0.0, 0.0125),
    "pull_kkpi": (60, -6, 6), "pull_kkpi_cal": (60, -6, 6), "pull_kk": (50, -25, 25),
})
AXIS_TITLES = {
    "mass": r"$m(KK\pi\mu)$ [GeV]",
    "kkpi_mass_err": r"$\sigma(m_{KK\pi})$, no $\sigma_{cal}$ [GeV]",
    "kkpi_mass_err_calnote": r"$\sigma(m_{KK\pi})$ with $\sigma_{cal}$ [GeV]",
    "kk_mass_err": r"$\sigma(m_{KK})$ [GeV]",
    "rel_kkpi_mass_err": r"$\sigma(m_{KK\pi}) / m_{KK\pi}$",
    "pull_kkpi": r"$(m_{KK\pi} - m_{D_s}) / \sigma(m_{KK\pi})$, no $\sigma_{cal}$",
    "pull_kkpi_cal": r"$(m_{KK\pi} - m_{D_s}) / \sigma(m_{KK\pi})$ with $\sigma_{cal}$",
    "pull_kk": r"$(m_{KK} - m_{\phi}) / \sigma(m_{KK})$",
}

# reflection masses of the kaon with the SAME charge as the pion (the one the
# vetoes act on); refl_k1/k2_* are per kaon and mix the two assignments
import rds_selection as _RS                                       # noqa: E402
_REFL_IN = ("k1_charge", "k2_charge", "pi_charge", "refl_k1_as_pi", "refl_k2_as_pi", "refl_k1_as_p", "refl_k2_as_p")
DERIVED.update({
    "refl_dp_mass": Derived(func=lambda a: _RS.same_charge_kaon(a, "as_pi"), inputs=_REFL_IN),
    "refl_lc_mass": Derived(func=lambda a: _RS.same_charge_kaon(a, "as_p"), inputs=_REFL_IN),
})
BINNING.update({"refl_dp_mass": (60, 1.6, 2.2), "refl_lc_mass": (70, 1.95, 2.65)})
AXIS_TITLES.update({"refl_dp_mass": r"$m(KK\pi)$, same-charge $K\to\pi$ [GeV]",
                    "refl_lc_mass": r"$m(KK\pi)$, same-charge $K\to p$ [GeV]"})

# K pi invariant masses from the reco 3-momenta (PDG masses): OS = kaon with charge OPPOSITE to the pion
# (the Kbar*0 -> K- pi+ channel of Ds+ -> K+ K- pi+), SS = same-charge kaon (no resonance, control).
# For m(KK) in [1.00, 1.04] the Dalitz limits give m(K pi) in [1.10, 1.44] GeV.
M_K, M_PI = 0.493677, 0.13957
_KPI_IN = tuple("%s_%s" % (t, c) for t in _TRK for c in ("px", "py", "pz")) + ("k1_charge", "pi_charge")


def _m_kpi(a, k):
    p = {c: np.asarray(a["%s_%s" % (k, c)], np.float64) + np.asarray(a["pi_%s" % c], np.float64) for c in ("px", "py", "pz")}
    ek = np.sqrt(M_K ** 2 + sum(np.asarray(a["%s_%s" % (k, c)], np.float64) ** 2 for c in ("px", "py", "pz")))
    ep = np.sqrt(M_PI ** 2 + sum(np.asarray(a["pi_%s" % c], np.float64) ** 2 for c in ("px", "py", "pz")))
    return np.sqrt(np.clip((ek + ep) ** 2 - p["px"] ** 2 - p["py"] ** 2 - p["pz"] ** 2, 0, None))


def _kpi(a, os_):
    k1_same = np.asarray(a["k1_charge"]) == np.asarray(a["pi_charge"])
    m1, m2 = _m_kpi(a, "k1"), _m_kpi(a, "k2")
    return np.where(k1_same, m2, m1) if os_ else np.where(k1_same, m1, m2)


def _kpi_dp(a):
    """D+ -> K- pi+ pi+ hypothesis: the kaon with the pion's charge taken as a pion; m(K_opp, that 'pion')."""
    k1_same = np.asarray(a["k1_charge"]) == np.asarray(a["pi_charge"])
    ko = {c: np.where(k1_same, a["k2_%s" % c], a["k1_%s" % c]).astype(np.float64) for c in ("px", "py", "pz")}
    ks = {c: np.where(k1_same, a["k1_%s" % c], a["k2_%s" % c]).astype(np.float64) for c in ("px", "py", "pz")}
    e = np.sqrt(M_K ** 2 + sum(ko[c] ** 2 for c in ko)) + np.sqrt(M_PI ** 2 + sum(ks[c] ** 2 for c in ks))
    return np.sqrt(np.clip(e ** 2 - sum((ko[c] + ks[c]) ** 2 for c in ko), 0, None))


DERIVED.update({
    "kpi_os_dp_mass": Derived(func=_kpi_dp, inputs=_KPI_IN),
    "kpi_os_mass": Derived(func=lambda a: _kpi(a, True), inputs=_KPI_IN),
    "kpi_ss_mass": Derived(func=lambda a: _kpi(a, False), inputs=_KPI_IN),
})
BINNING.update({"kpi_os_dp_mass": (60, 0.62, 0.92), "kpi_os_mass": (70, 0.95, 1.65), "kpi_ss_mass": (70, 0.95, 1.65)})
AXIS_TITLES.update({"kpi_os_dp_mass": r"$m(K^{\mp}\pi^{\pm})$, $D^+\to K\pi\pi$ hyp. (same-sign $K\to\pi$) [GeV]",
                    "kpi_os_mass": r"$m(K\pi)$, opposite-sign $K$ [GeV]",
                    "kpi_ss_mass": r"$m(K\pi)$, same-sign $K$ [GeV]"})
# Ds rest-frame geometry (dsframe.py): orientation (cos theta*_pi, psi), Dalitz angle, boost
try:
    import dsframe as _DF
except ImportError:          # SLURM code snapshots without dsframe.py: use the live plots/ copy
    import sys as _sysdf
    _sysdf.path.append("/work/manzoni/rds/CMSSW_16_0_8/src/Bmmm/Analysis/test/rds/plots")
    import dsframe as _DF
_DF_KEYS = {"ds_rf_cos_pi": "cos_pi", "ds_rf_psi": "psi", "ds_rf_cos_k": "cos_k", "ds_rf_p": "p_ds", "ds_rf_eta": "eta_ds"}
DERIVED.update({n: Derived(func=(lambda k: lambda a: _DF.reco(a)[k])(k), inputs=_DF.RECO_IN) for n, k in _DF_KEYS.items()})
BINNING.update({"ds_rf_cos_pi": (40, -1, 1), "ds_rf_psi": (36, -np.pi, np.pi), "ds_rf_cos_k": (40, -1, 1),
                "ds_rf_p": (60, 0, 60), "ds_rf_eta": (50, -2.5, 2.5)})
AXIS_TITLES.update({"ds_rf_cos_pi": r"$\cos\theta^*_\pi$ ($\pi$ vs $D_s$ flight, $D_s$ frame)",
                    "ds_rf_psi": r"$\psi$ ($K_{ss}$ azimuth about $\pi$, $D_s$ frame) [rad]",
                    "ds_rf_cos_k": r"$\cos\theta_K$ ($K_{ss}$ vs $\pi$, $KK$ frame)",
                    "ds_rf_p": r"$p(D_s)$, 3 tracks [GeV]", "ds_rf_eta": r"$\eta(D_s)$, 3 tracks"})
# lab momentum sharing (tilt-study T4c, T4a, T4d, T1c) from dsframe.share
_SH_KEYS = ("ptfrac_pi", "ptfrac_kss", "efrac_kss_kk", "m_kos_kss2pi")
DERIVED.update({n: Derived(func=(lambda k: lambda a: _DF.share(a)[k])(n), inputs=_DF.RECO_IN) for n in _SH_KEYS})
BINNING.update({"ptfrac_pi": (50, 0, 1), "ptfrac_kss": (50, 0, 1), "efrac_kss_kk": (50, 0, 1), "m_kos_kss2pi": (60, 0.62, 0.92)})
AXIS_TITLES.update({"ptfrac_pi": r"$p_T(\pi)/p_T(D_s)$", "ptfrac_kss": r"$p_T(K_{ss})/p_T(D_s)$",
                    "efrac_kss_kk": r"$E(K_{ss})/E(KK)$", "m_kos_kss2pi": r"$m(K_{os}, K_{ss}\to\pi)$, lab [GeV]"})
