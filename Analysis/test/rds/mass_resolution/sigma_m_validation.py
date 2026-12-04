#!/usr/bin/env python3
'''
Validation of the per-candidate sigma(m_KKpi), working note "sigma_m_kkpi"
(3 Nov 2026, Sec. 6; v2 of 5 Nov 2026, Sec. 5), checks 1-5, on the skims v1
(04nov26 CRAB ntuples: HLT_Mu7_IP4 + AN offline selection, all candidates,
MC truth-matched).

    python3 sigma_m_validation.py --skims /work/manzoni/rds/plots_rds/skims/v1 \
        --out /work/manzoni/rds/plots_rds/sigma_m_validation [--data-files 150] [--jobs 24]

Definition (unchanged from the note): sigma^2(m) = sum_i J_i C_i J_i^T over
K1, K2, pi; C_i the 3x3 (q/p, lambda, phi) block of the RAW track covariance
(<trk>_cov_*, as reconstruction stored it); J_i from the momenta and the
measured m(KKpi). sigma_cal_i = |f(z=-1) - f(z=+1)| / (2 f(0)) from the
calibration applier, evaluated on the track's (p, pT, eta, q), no z, added
to C_i[q/p, q/p] as (sigma_cal q/p)^2, in data and MC alike.

Samples / variants:
  uncal MC   momenta pt_raw (before the calibration), raw C, no sigma_cal   (check 2)
  cal MC     momenta pt (calibrated), C q/p row+col / f, + sigma_cal         (check 3)
  data       measured momenta, raw C, + sigma_cal                           (checks 4, 5)
m_gen: the generator momenta matched to each reco track (<trk>_gen_pt/eta/phi)
with the reco mass hypotheses; the gen_vis_{kp,km,pi} mapping is checked
against it. No generator information enters sigma(m).

Check 4 fits m(KKpi) in each sigma decile: Gaussian + exponential, binned
Poisson likelihood, 1.91-2.03 GeV (D+ peak outside); the same fit for data and
calibrated MC. Check 5: sideband-subtracted sigma distribution of data in the
deciles of calibrated MC.
'''

import os
import sys
import json
import glob
import argparse
import numpy as np
import uproot
from multiprocessing import Pool

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, os.path.join(HERE, '..', '..', '..', 'python'))       # Bmmm/Analysis/python
sys.path.insert(0, os.path.join(HERE, '..', 'plots'))

M_DS = 1.96835
MASS = {'k1': 0.493677, 'k2': 0.493677, 'pi': 0.13957039}
PARS = ('qoverp', 'lambda', 'phi')
CALIB_JSON = ('/work/manzoni/rds/CMSSW_16_0_8/src/Bmmm/Analysis/data/trkcalib/'
              'RDs_2018BParking_trkcalib_v4b_base_laptop/'
              'rds_trkcalib_RDs_2018BParking_trkcalib_v4b_base_laptop.json')
WIN = (1.91, 2.03)

TRK_COLS = ['pt', 'pt_raw', 'eta', 'phi', 'charge', 'calib_f', 'calib_sigma', 'cov_pos_def'] + \
           ['cov_%s_%s' % (PARS[a], PARS[b]) for a in range(3) for b in range(a, 3)]
COLS = ['kkpi_mass', 'kkpi_mass_err', 'kkpi_mass_err_cal', 'charge_class', 'kk_mass'] + \
       ['%s_%s' % (t, c) for t in MASS for c in TRK_COLS]
GEN_COLS = ['gen_cand'] + ['%s_gen_%s' % (t, c) for t in MASS for c in ('pt', 'eta', 'phi')] + \
           ['gen_vis_%s_%s' % (g, c) for g in ('kp', 'km', 'pi') for c in ('pt', 'eta', 'phi')]


# ----------------------------------------------------------------------------- the definition
def p3_of(pt, eta, phi):
    return np.stack([pt * np.cos(phi), pt * np.sin(phi), pt * np.sinh(eta)], 1)


def mass_of(tracks):
    '''tracks: {t: p3}; reco mass hypotheses.'''
    P = sum(tracks.values())
    E = sum(np.sqrt(np.sum(p ** 2, 1) + MASS[t] ** 2) for t, p in tracks.items())
    return np.sqrt(np.maximum(E ** 2 - np.sum(P ** 2, 1), 0.))


def sigma_m(d, ptkey='pt', scale_f=True, s_cal=None):
    '''Note Sec. 7, vectorised. ptkey: 'pt' (calibrated in MC, measured in
    data) or 'pt_raw'. scale_f: q/p row and column of C / f (calibrated MC;
    f = 1 in data). s_cal: {t: relative width} or None.
    Returns (m, sigma(m), {t: per-track variance}).'''
    trk = {}
    for t in MASS:
        pt, eta, phi = d['%s_%s' % (t, ptkey)].astype(float), d[t + '_eta'].astype(float), d[t + '_phi'].astype(float)
        trk[t] = (p3_of(pt, eta, phi), pt, eta, phi)
    P = sum(v[0] for v in trk.values())
    E = sum(np.sqrt(np.sum(v[0] ** 2, 1) + MASS[t] ** 2) for t, v in trk.items())
    m = np.sqrt(np.maximum(E ** 2 - np.sum(P ** 2, 1), 0.))
    var = np.zeros(len(m))
    parts = {}
    for t, (p3, pt, eta, phi) in trk.items():
        Ei = np.sqrt(np.sum(p3 ** 2, 1) + MASS[t] ** 2)
        p = pt * np.cosh(eta)
        g = (E[:, None] * p3 / Ei[:, None] - P) / m[:, None]
        q = d[t + '_charge'].astype(float)
        sl, cl = np.tanh(eta), 1. / np.cosh(eta)
        e_lam = np.stack([-sl * np.cos(phi), -sl * np.sin(phi), cl], 1)
        e_phi = np.stack([-np.sin(phi), np.cos(phi), np.zeros_like(phi)], 1)
        J = np.stack([-q * p * np.sum(g * p3, 1), p * np.sum(g * e_lam, 1), pt * np.sum(g * e_phi, 1)], 1)
        C = np.empty((len(m), 3, 3))
        for a in range(3):
            for b in range(a, 3):
                C[:, a, b] = C[:, b, a] = d['%s_cov_%s_%s' % (t, PARS[a], PARS[b])]
        if scale_f:
            f = np.nan_to_num(d[t + '_calib_f'].astype(float), nan=1.0)
            C[:, 0, :] /= f[:, None]
            C[:, :, 0] /= f[:, None]
        if s_cal is not None:
            C[:, 0, 0] += (s_cal[t] / p) ** 2
        v = np.einsum('ni,nij,nj->n', J, C, J)
        parts[t] = v
        var += v
    return m, np.sqrt(np.maximum(var, 0.)), parts


_CAL = None


def sigma_cal(d, ptkey='pt'):
    '''{t: |f(-1) - f(+1)| / (2 f(0))} from the applier, same as
    TrackMomentumCalib.sigma_rel, on the track's own (p, pT, eta, q).'''
    global _CAL
    if _CAL is None:
        from TrackMomentumCalib import TrackMomentumCalib
        _CAL = TrackMomentumCalib(CALIB_JSON, verbose=False)
    out = {}
    for t in MASS:
        pt, eta, q = d['%s_%s' % (t, ptkey)].astype(float), d[t + '_eta'].astype(float), d[t + '_charge'].astype(float)
        p = pt * np.cosh(eta)
        kw = dict(kind='hadron') if _CAL.has_kind else {}
        fp, f0, fm = (np.asarray(_CAL.cal.factor(p, pt, eta, q, z, 'nominal', **kw), float) for z in (1., 0., -1.))
        out[t] = np.abs(fm - fp) / (2. * f0)
    return out


def pd3(d):
    '''3x3 (q/p, lambda, phi) block positive definite for all three tracks.'''
    ok = np.ones(len(d['kkpi_mass']), bool)
    for t in MASS:
        C = np.empty((len(ok), 3, 3))
        for a in range(3):
            for b in range(a, 3):
                C[:, a, b] = C[:, b, a] = d['%s_cov_%s_%s' % (t, PARS[a], PARS[b])]
        try:
            ev = np.linalg.eigvalsh(C)
            ok &= ev[:, 0] > 0
        except np.linalg.LinAlgError:
            ok &= False
    return ok


# ----------------------------------------------------------------------------- IO
def read_one(args):
    f, mc = args
    cols = COLS + (GEN_COLS if mc else [])
    with uproot.open(f) as fi:
        if 'tree' not in fi:
            return None
        a = fi['tree'].arrays(cols, library='np')
    sel = a['charge_class'] == 0
    if mc:
        sel &= (a['gen_cand'] >= 0) & (a['gen_cand'] <= 3)
    sel &= (a['kkpi_mass'] > WIN[0]) & (a['kkpi_mass'] < WIN[1])
    return {k: (v[sel].astype(np.float32) if v.dtype == np.float64 else v[sel]) for k, v in a.items()}


def read(files, mc, jobs):
    with Pool(jobs) as p:
        parts = [r for r in p.imap_unordered(read_one, [(f, mc) for f in files]) if r]
    return {k: np.concatenate([r[k] for r in parts]) for k in parts[0]}


# ----------------------------------------------------------------------------- statistics
def core_width(x):
    q = np.percentile(x, [25, 75])
    return (q[1] - q[0]) / 1.349


def core_width_err(x):
    return 1.17 * core_width(x) / np.sqrt(len(x))     # IQR estimator, Gaussian


def gauss_core(x, n_iter=5, k=2.0):
    '''Gaussian core width: iterate sigma = std of |x - mu| < k sigma, corrected
    for the truncation (k=2: std of a truncated unit Gaussian is 0.8796).'''
    mu, s = np.median(x), core_width(x)
    corr = {2.0: 0.87963, 2.5: 0.94048}[k]
    for _ in range(n_iter):
        y = x[np.abs(x - mu) < k * s]
        mu, s = np.mean(y), np.std(y) / corr
    return s


def decile_edges(x, n=10):
    return np.quantile(x, np.linspace(0, 1, n + 1))


def digit(x, edges):
    return np.clip(np.digitize(x, edges[1:-1]), 0, len(edges) - 2)


def fit_peak(m, nb=60, s0=0.008):
    '''Binned Poisson fit in WIN: Gaussian + exp(l1 x + l2 x^2) background,
    x = (m - mDs) / 60 MeV. Returns dict (mu, sigma, errors, n_sig, ...).'''
    from iminuit import Minuit
    edges = np.linspace(*WIN, nb + 1)
    y = np.histogram(m, edges)[0].astype(float)
    c = 0.5 * (edges[1:] + edges[:-1])
    w = edges[1] - edges[0]
    x0 = (c - M_DS) / 0.06

    def model(ns, mu, s, nb_, l1, l2):
        g = ns * w * np.exp(-0.5 * ((c - mu) / s) ** 2) / (np.sqrt(2 * np.pi) * s)
        bx = np.exp(l1 * x0 + l2 * x0 ** 2)
        b = nb_ * bx / bx.sum()
        return g + b

    def nll(ns, mu, s, nb_, l1, l2):
        mu_ = np.clip(model(ns, mu, s, nb_, l1, l2), 1e-9, None)
        return float(np.sum(mu_ - y * np.log(mu_)))
    side = y[(np.abs(c - M_DS) > 0.035)].mean() * nb
    m0 = Minuit(nll, ns=max(y.sum() - side, 10), mu=M_DS, s=s0, nb_=max(side, 1), l1=0., l2=0.)
    m0.errordef = Minuit.LIKELIHOOD
    m0.limits['s'] = (0.002, 0.035)
    m0.limits['ns'] = (0, None)
    m0.limits['nb_'] = (0, None)
    m0.limits['mu'] = (1.958, 1.978)
    m0.limits['l1'] = (-10, 10)
    m0.limits['l2'] = (-10, 10)
    m0.migrad()
    m0.migrad()
    m0.hesse()
    pred = model(*m0.values)
    chi2 = float(np.sum((y - pred) ** 2 / np.clip(pred, 1, None)))
    return {'mu': m0.values['mu'], 'sigma': m0.values['s'], 'sigma_err': m0.errors['s'],
            'n_sig': m0.values['ns'], 'n_bkg': m0.values['nb_'], 'valid': bool(m0.valid),
            'chi2': chi2, 'ndf': nb - 6, 'x': c.tolist(), 'y': y.tolist(), 'pred': pred.tolist()}


def slope0(x, y, ey):
    w = 1. / ey ** 2
    s = np.sum(w * x * y) / np.sum(w * x * x)
    es = 1. / np.sqrt(np.sum(w * x * x))
    chi2 = float(np.sum(w * (y - s * x) ** 2))
    return s, es, chi2


# ----------------------------------------------------------------------------- main
def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--skims', default='/work/manzoni/rds/plots_rds/skims/v1')
    ap.add_argument('--out', default='/work/manzoni/rds/plots_rds/sigma_m_validation')
    ap.add_argument('--data-files', type=int, default=0, help='0 = all')
    ap.add_argument('--mc-files', type=int, default=0, help='0 = all')
    ap.add_argument('--jobs', type=int, default=24)
    a = ap.parse_args()
    os.makedirs(a.out, exist_ok=True)
    from skimio import skim_files
    fs_mc = skim_files(a.skims, 'signal')
    fs_da = skim_files(a.skims, 'data')
    if a.mc_files:
        fs_mc = fs_mc[:a.mc_files]
    if a.data_files:
        fs_da = fs_da[:a.data_files]
    R = {'inputs': {'signal_files': len(fs_mc), 'data_files': len(fs_da), 'calib_json': CALIB_JSON}}

    mc = read(fs_mc, True, a.jobs)
    da = read(fs_da, False, a.jobs)
    print('MC %d, data %d candidates in 1.91-2.03 GeV' % (len(mc['kkpi_mass']), len(da['kkpi_mass'])), flush=True)

    # ---------------- branch / input sanity
    S = {}
    for name, d in (('mc', mc), ('data', da)):
        S[name] = {
            'n': int(len(d['kkpi_mass'])),
            'cov_pos_def_5x5_all3': float(np.mean((d['k1_cov_pos_def'] > 0) & (d['k2_cov_pos_def'] > 0) & (d['pi_cov_pos_def'] > 0))),
            'pd3_all3': float(np.mean(pd3(d))),
            'calib_f_ne_1': {t: float(np.mean(np.abs(d[t + '_calib_f'] - 1) > 1e-9)) for t in MASS},
            'calib_sigma_finite': {t: float(np.mean(np.isfinite(d[t + '_calib_sigma']))) for t in MASS},
            'kkpi_mass_err_cal_finite': float(np.mean(np.isfinite(d['kkpi_mass_err_cal']))),
        }
    R['inputs_check'] = S
    print(json.dumps(S, indent=1), flush=True)

    # cleaning: 3x3 blocks positive definite (the 5x5 cov_pos_def flag fails often; note Sec. 7)
    for d in (mc, da):
        ok = pd3(d)
        for k in list(d):
            d[k] = d[k][ok]

    # ---------------- check 1: Jacobian on ntuple candidates
    sys.path.insert(0, os.path.join(HERE, '..', 'handover_sigma_m'))
    import validate_sigma_m as V
    import io
    import contextlib
    buf = io.StringIO()
    with contextlib.redirect_stdout(buf):
        ok1 = V.check1_jacobian({k: mc[k][:500] for k in mc}, n=500)
    R['check1'] = {'text': buf.getvalue().strip(), 'pass': bool(ok1)}
    # also: our sigma_m vs the ntuplizer kkpi_mass_err (same definition, written in production)
    m_c, s_c, _ = sigma_m(mc, 'pt', True, None)
    rel = np.abs(s_c / mc['kkpi_mass_err'] - 1)
    R['check1']['vs_ntuple_kkpi_mass_err'] = {'median_rel_diff': float(np.nanmedian(rel)),
                                             'p99_rel_diff': float(np.nanpercentile(rel, 99)),
                                             'm_vs_kkpi_mass_max_abs_MeV': float(1e3 * np.nanmax(np.abs(m_c - mc['kkpi_mass'])))}
    print('check 1', R['check1'], flush=True)

    # ---------------- generator mass and mapping check
    gen = {t: p3_of(*(mc['%s_gen_%s' % (t, c)].astype(float) for c in ('pt', 'eta', 'phi'))) for t in MASS}
    mgen = mass_of(gen)
    good_gen = np.isfinite(mgen) & (np.abs(mgen - M_DS) < 0.02)
    # gen_vis mapping: kaon with the same charge as k1 -> kp if q>0
    def vis(g):
        return p3_of(*(mc['gen_vis_%s_%s' % (g, c)].astype(float) for c in ('pt', 'eta', 'phi')))
    vkp, vkm, vpi = vis('kp'), vis('km'), vis('pi')
    q1 = mc['k1_charge'][:, None] > 0
    vk1 = np.where(q1, vkp, vkm)
    vk2 = np.where(q1, vkm, vkp)
    mvis = mass_of({'k1': vk1, 'k2': vk2, 'pi': vpi})
    fixed_map = mass_of({'k1': vkp, 'k2': vkm, 'pi': vpi})
    dm = np.abs(mvis - mgen)
    R['gen'] = {'mgen_in_20MeV_of_mDs': float(np.mean(good_gen)),
                'mgen_median_MeV': float(1e3 * np.nanmedian(mgen)),
                'gen_vis_charge_mapped_vs_trackgen_agree_1MeV': float(np.nanmean(dm < 1e-3)),
                'gen_vis_fixed_k1kp_k2km_vs_trackgen_agree_1MeV': float(np.nanmean(np.abs(fixed_map - mgen) < 1e-3)),
                'frac_k1_positive': float(np.mean(q1))}
    print('gen', R['gen'], flush=True)

    # ---------------- check 2: uncalibrated MC, no sigma_cal
    m_u, s_u, parts_u = sigma_m(mc, 'pt_raw', False, None)
    sel = good_gen & np.isfinite(s_u) & (s_u > 0)
    pull_u = ((m_u - mgen) / s_u)[sel]
    R['check2'] = pull_table(pull_u, s_u[sel], mc, sel, 'uncal MC, no sigma_cal')

    # ---------------- check 3: calibrated MC, with sigma_cal (offline, applier)
    sc_mc = sigma_cal(mc, 'pt')
    agree = {t: float(np.nanmedian(np.abs(sc_mc[t] / mc[t + '_calib_sigma'] - 1))) for t in MASS}
    m_c, s_cc, _ = sigma_m(mc, 'pt', True, sc_mc)
    _, s_c0, _ = sigma_m(mc, 'pt', True, None)
    sel3 = good_gen & np.isfinite(s_cc)
    pull_c = ((m_c - mgen) / s_cc)[sel3]
    pull_c0 = ((m_c - mgen) / s_c0)[sel3]
    R['check3'] = pull_table(pull_c, s_cc[sel3], mc, sel3, 'cal MC, with sigma_cal')
    R['check3']['without_sigma_cal'] = {'core_iqr': core_width(pull_c0), 'core_gauss': gauss_core(pull_c0)}
    R['check3']['sigma_cal_offline_vs_ntuple_calib_sigma_median_rel_diff'] = agree
    R['check3']['sigma_cal_median'] = {t: float(np.median(sc_mc[t])) for t in MASS}
    R['check3']['sigma_cal_share_of_sigma2_median'] = float(np.median(1 - s_c0[sel3] ** 2 / s_cc[sel3] ** 2))
    # vs the ntuplizer's own kkpi_mass_err_cal
    R['check3']['vs_ntuple_kkpi_mass_err_cal_median_rel_diff'] = float(
        np.nanmedian(np.abs(s_cc / mc['kkpi_mass_err_cal'] - 1)))

    # ---------------- checks 4, 5: data and calibrated MC, with sigma_cal
    sc_da = sigma_cal(da, 'pt')
    m_d, s_d, _ = sigma_m(da, 'pt', True, sc_da)          # calib_f = 1 in data
    edges = decile_edges(s_cc)                              # deciles of calibrated MC
    R['decile_edges_MeV'] = (1e3 * edges).tolist()
    rows = []
    bd, bm = digit(s_d, edges), digit(s_cc, edges)
    for k in range(10):
        sd = (bd == k) & (m_d > WIN[0]) & (m_d < WIN[1])
        sm = (bm == k) & (m_c > WIN[0]) & (m_c < WIN[1])
        fm = fit_peak(m_c[sm])
        fd = fit_peak(m_d[sd], s0=fm['sigma'])
        # mean predicted sigma: of signal-like candidates (data: peak window, minus sidebands)
        rows.append({'decile': k,
                     'mean_sigma_mc_MeV': 1e3 * float(np.mean(s_cc[sm])),
                     'mean_sigma_data_MeV': 1e3 * sb_mean(m_d[bd == k], s_d[bd == k]),
                     'fit_data': {x: fd[x] for x in ('mu', 'sigma', 'sigma_err', 'n_sig', 'n_bkg', 'valid', 'chi2', 'ndf')},
                     'fit_mc': {x: fm[x] for x in ('mu', 'sigma', 'sigma_err', 'n_sig', 'valid', 'chi2', 'ndf')},
                     'mc_resid_core_gauss_MeV': 1e3 * gauss_core((m_c - mgen)[sm & good_gen])})
        rows[-1]['_hist_data'] = (fd['x'], fd['y'], fd['pred'])
        rows[-1]['_hist_mc'] = (fm['x'], fm['y'], fm['pred'])
        print('decile %d: <s> MC %.2f data %.2f MeV | fit sigma MC %.2f data %.2f MeV' % (
            k, rows[-1]['mean_sigma_mc_MeV'], rows[-1]['mean_sigma_data_MeV'], 1e3 * fm['sigma'], 1e3 * fd['sigma']), flush=True)
    xs_m = np.array([r['mean_sigma_mc_MeV'] for r in rows])
    xs_d = np.array([r['mean_sigma_data_MeV'] for r in rows])
    ys_m = np.array([1e3 * r['fit_mc']['sigma'] for r in rows]); es_m = np.array([1e3 * r['fit_mc']['sigma_err'] for r in rows])
    ys_d = np.array([1e3 * r['fit_data']['sigma'] for r in rows]); es_d = np.array([1e3 * r['fit_data']['sigma_err'] for r in rows])
    sm_, esm_, c2m = slope0(xs_m, ys_m, es_m)
    sd_, esd_, c2d = slope0(xs_d, ys_d, es_d)
    ratio = ys_d / ys_m
    eratio = ratio * np.sqrt((es_d / ys_d) ** 2 + (es_m / ys_m) ** 2)
    R['check4'] = {'slope_mc': sm_, 'slope_mc_err': esm_, 'chi2_mc': c2m,
                   'slope_data': sd_, 'slope_data_err': esd_, 'chi2_data': c2d, 'ndf': 9,
                   'ratio_data_mc': ratio.tolist(), 'ratio_err': eratio.tolist(),
                   'rows': [{k: v for k, v in r.items() if not k.startswith('_')} for r in rows]}
    # check 4 without sigma_cal (same deciles of the no-cal sigma), for reference
    R['check4_nocal'] = check4_variant(mc, da, m_c, m_d, s_c0, sigma_m(da, 'pt', True, None)[1])

    # check 5: population
    R['check5'] = population(m_d, s_d, s_cc[(m_c > WIN[0]) & (m_c < WIN[1])], edges)

    json.dump(R, open(os.path.join(a.out, 'results.json'), 'w'), indent=1, default=float)
    plots(a.out, R, rows, pull_u, pull_c, s_u[sel], s_cc[sel3])
    print('wrote', a.out)


def sb_mean(m, s):
    '''<sigma> of the Ds signal: peak window |m - mDs| < 20 MeV minus the
    sidebands 30-50 MeV on both sides (same total width, linear background).'''
    pk = np.abs(m - M_DS) < 0.020
    sb = (np.abs(m - M_DS) > 0.030) & (np.abs(m - M_DS) < 0.050)
    n = pk.sum() - sb.sum()
    return float((s[pk].sum() - s[sb].sum()) / n) if n > 0 else float('nan')


def population(m_d, s_d, s_mc, edges):
    pk = np.abs(m_d - M_DS) < 0.020
    sb = (np.abs(m_d - M_DS) > 0.030) & (np.abs(m_d - M_DS) < 0.050)
    hp = np.histogram(s_d[pk], edges)[0].astype(float)
    hs = np.histogram(s_d[sb], edges)[0].astype(float)
    sig = hp - hs
    esig = np.sqrt(hp + hs)
    fd = sig / sig.sum()
    efd = esig / sig.sum()
    hm = np.histogram(s_mc, edges)[0].astype(float)
    fm = hm / hm.sum()
    chi2 = float(np.sum((fd - fm) ** 2 / (efd ** 2 + fm / hm.sum())))
    return {'frac_data': fd.tolist(), 'frac_data_err': efd.tolist(), 'frac_mc': fm.tolist(),
            'chi2': chi2, 'ndf': 9, 'n_signal_data': float(sig.sum())}


def check4_variant(mc, da, m_c, m_d, s_mc, s_da):
    edges = decile_edges(s_mc)
    bd, bm = digit(s_da, edges), digit(s_mc, edges)
    xs_m, ys_m, es_m, xs_d, ys_d, es_d = [], [], [], [], [], []
    for k in range(10):
        sd = (bd == k) & (m_d > WIN[0]) & (m_d < WIN[1])
        sm = (bm == k) & (m_c > WIN[0]) & (m_c < WIN[1])
        fm = fit_peak(m_c[sm])
        fd = fit_peak(m_d[sd], s0=fm['sigma'])
        xs_m.append(1e3 * np.mean(s_mc[sm])); ys_m.append(1e3 * fm['sigma']); es_m.append(1e3 * fm['sigma_err'])
        xs_d.append(1e3 * sb_mean(m_d[bd == k], s_da[bd == k])); ys_d.append(1e3 * fd['sigma']); es_d.append(1e3 * fd['sigma_err'])
    sm_, esm_, c2m = slope0(np.array(xs_m), np.array(ys_m), np.array(es_m))
    sd_, esd_, c2d = slope0(np.array(xs_d), np.array(ys_d), np.array(es_d))
    return {'slope_mc': sm_, 'slope_mc_err': esm_, 'chi2_mc': c2m, 'slope_data': sd_, 'slope_data_err': esd_,
            'chi2_data': c2d, 'x_mc': xs_m, 'y_mc': ys_m, 'x_data': xs_d, 'y_data': ys_d}


def pull_table(pull, s, d, sel, label):
    out = {'label': label, 'n': int(len(pull)), 'core_iqr': core_width(pull), 'core_iqr_err': core_width_err(pull),
           'core_gauss': gauss_core(pull), 'frac_abs_gt_5': float(np.mean(np.abs(pull) > 5)),
           'median': float(np.median(pull))}
    rows = []
    e = decile_edges(s)
    b = digit(s, e)
    for k in range(10):
        p = pull[b == k]
        rows.append({'decile': k, 'mean_sigma_MeV': 1e3 * float(np.mean(s[b == k])),
                     'core_iqr': core_width(p), 'core_gauss': gauss_core(p)})
    out['sigma_deciles'] = rows
    eta = np.max(np.abs(np.stack([d[t + '_eta'][sel] for t in MASS], 1)), 1)
    out['max_abs_eta'] = []
    for lo, hi in ((0, 0.7), (0.7, 1.2), (1.2, 1.8), (1.8, 2.5)):
        m = (eta >= lo) & (eta < hi)
        if m.sum() > 100:
            out['max_abs_eta'].append({'range': [lo, hi], 'n': int(m.sum()), 'core_iqr': core_width(pull[m]),
                                       'core_gauss': gauss_core(pull[m])})
    pmin = np.min(np.stack([d[t + '_pt'][sel] * np.cosh(d[t + '_eta'][sel]) for t in MASS], 1), 1)
    out['min_p'] = []
    e = np.quantile(pmin, [0, .25, .5, .75, 1])
    b = digit(pmin, e)
    for k in range(4):
        out['min_p'].append({'range_GeV': [float(e[k]), float(e[k + 1])], 'core_iqr': core_width(pull[b == k]),
                             'core_gauss': gauss_core(pull[b == k])})
    print('[%s] core width IQR %.3f, gauss-core %.3f' % (label, out['core_iqr'], out['core_gauss']), flush=True)
    return out


def plots(out, R, rows, pull_u, pull_c, s_u, s_c):
    import matplotlib
    matplotlib.use('Agg')
    import matplotlib.pyplot as plt
    # pulls
    fig, ax = plt.subplots(1, 2, figsize=(12, 4.5))
    xb = np.linspace(-6, 6, 121)
    for p, lab in ((pull_u, 'uncalibrated MC, no $\\sigma_{cal}$ (check 2)'), (pull_c, 'calibrated MC, with $\\sigma_{cal}$ (check 3)')):
        ax[0].hist(np.clip(p, -6, 6), xb, density=True, histtype='step', lw=1.5,
                   label='%s: core %.3f' % (lab, gauss_core(p)))
    xx = np.linspace(-6, 6, 300)
    ax[0].plot(xx, np.exp(-xx ** 2 / 2) / np.sqrt(2 * np.pi), 'k--', lw=1, label='N(0,1)')
    ax[0].set_yscale('log'); ax[0].set_ylim(1e-4, 1); ax[0].set_xlabel('pull $(m-m_{gen})/\\sigma_m$'); ax[0].legend(fontsize=8)
    for key, lab, mk in (('check2', 'check 2', 'o'), ('check3', 'check 3', 's')):
        r = R[key]['sigma_deciles']
        ax[1].plot([x['mean_sigma_MeV'] for x in r], [x['core_gauss'] for x in r], mk + '-', label=lab + ' (Gaussian core)')
        ax[1].plot([x['mean_sigma_MeV'] for x in r], [x['core_iqr'] for x in r], mk + ':', alpha=0.5, label=lab + ' (IQR/1.349)')
    ax[1].axhline(1, color='gray', ls='--'); ax[1].set_xlabel('mean $\\sigma_m$ in decile (MeV)'); ax[1].set_ylabel('pull width')
    ax[1].legend(fontsize=8)
    fig.tight_layout(); fig.savefig(os.path.join(out, 'pulls.png'), dpi=130); fig.savefig(os.path.join(out, 'pulls.pdf'))
    # check 4
    c4 = R['check4']
    fig, ax = plt.subplots(1, 2, figsize=(12, 4.5))
    xm = [r['mean_sigma_mc_MeV'] for r in c4['rows']]; xd = [r['mean_sigma_data_MeV'] for r in c4['rows']]
    ym = [1e3 * r['fit_mc']['sigma'] for r in c4['rows']]; yd = [1e3 * r['fit_data']['sigma'] for r in c4['rows']]
    em = [1e3 * r['fit_mc']['sigma_err'] for r in c4['rows']]; ed = [1e3 * r['fit_data']['sigma_err'] for r in c4['rows']]
    ax[0].errorbar(xm, ym, em, fmt='s', label='calibrated MC: slope %.3f' % c4['slope_mc'])
    ax[0].errorbar(xd, yd, ed, fmt='o', label='data: slope %.3f' % c4['slope_data'])
    n = R['check4_nocal']
    ax[0].plot(n['x_data'], n['y_data'], 'o', mfc='none', color='gray', label='data, no $\\sigma_{cal}$: slope %.3f' % n['slope_data'])
    hi = max(max(ym), max(yd)) * 1.15
    ax[0].plot([0, hi], [0, hi], 'k--', lw=1, label='y = x')
    ax[0].set_xlim(0, hi); ax[0].set_ylim(0, hi)
    ax[0].set_xlabel('mean predicted $\\sigma_m$ (MeV)'); ax[0].set_ylabel('fitted Ds width (MeV)'); ax[0].legend(fontsize=8)
    ax[1].errorbar(range(10), c4['ratio_data_mc'], c4['ratio_err'], fmt='o')
    ax[1].axhline(1, color='gray', ls='--'); ax[1].set_xlabel('decile of $\\sigma_m$'); ax[1].set_ylabel('fitted width data / MC')
    fig.tight_layout(); fig.savefig(os.path.join(out, 'check4.png'), dpi=130); fig.savefig(os.path.join(out, 'check4.pdf'))
    # check 5
    c5 = R['check5']
    fig, ax = plt.subplots(figsize=(6, 4.5))
    ax.errorbar(range(10), c5['frac_data'], c5['frac_data_err'], fmt='o', label='data, sideband-subtracted')
    ax.plot(range(10), c5['frac_mc'], 's', label='calibrated MC (truth-matched)')
    ax.set_xlabel('decile of $\\sigma_m$ (MC edges)'); ax.set_ylabel('fraction'); ax.legend(fontsize=8)
    fig.tight_layout(); fig.savefig(os.path.join(out, 'check5.png'), dpi=130); fig.savefig(os.path.join(out, 'check5.pdf'))
    # peak fits per decile
    fig, axs = plt.subplots(4, 5, figsize=(18, 12))
    for k, r in enumerate(rows):
        for j, (key, lab) in enumerate((('_hist_data', 'data'), ('_hist_mc', 'MC'))):
            x, y, p = r[key]
            a = axs[(k // 5) * 2 + j, k % 5]
            a.errorbar(x, y, np.sqrt(y), fmt='k.', ms=3); a.plot(x, p, 'r-')
            fr = r['fit_data'] if j == 0 else r['fit_mc']
            a.set_title('%s decile %d: $\\sigma$=%.2f MeV' % (lab, k, 1e3 * fr['sigma']), fontsize=9)
    fig.tight_layout(); fig.savefig(os.path.join(out, 'check4_fits.png'), dpi=100)


if __name__ == '__main__':
    main()
