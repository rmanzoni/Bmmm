#!/usr/bin/env python3
'''
Ds peak width / position: data vs calibrated MC, after BDT + D+ veto, with the
sign-flip-weighted wrong-sign data as combinatorial.

Model per category (binned Poisson, m(KKpi) 1.91-2.03 GeV, 2 MeV bins):
    data = N_sig * T(kappa, dm) + N_comb * W * (1 + a x)
T: truth-matched MC (signal gen 0-3 + Hb gen 10-15 with lambda_Hb), each
candidate moved to  m' = m_Ds + dm + (1 + kappa) (m - m_Ds)  -- kappa = relative
width change data/MC - 1 (negative allowed), dm = shift. W: sign-flip-weighted
wrong-sign data in the same category; x = (m - m_Ds)/60 MeV.

Categories: all; max |eta| of the three tracks (<0.7, 0.7-1.2, >1.2); run
quartiles of 2018D (data only; MC template the same).

    python3 ds_width.py --skims .../v1_bdt --signflip .../signflip_v1 --out <dir> [--cut "bdt_score5 < 0.1"]
'''
import os
import sys
import json
import argparse
import numpy as np
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import bdt as B                    # noqa: E402
import signflip as SF              # noqa: E402
from skimio import skim_files      # noqa: E402

M_DS = 1.96835
WIN = (1.91, 2.03)
EDGES = np.arange(WIN[0], WIN[1] + 1e-9, 0.002)


def maxeta(d):
    return np.max(np.abs(np.stack([d[t + '_eta'] for t in ('k1', 'k2', 'pi')], 1)), 1)


def fit(md, mw, ww, mm, wm):
    from iminuit import Minuit
    y = np.histogram(md, EDGES)[0].astype(float)
    W = np.histogram(mw, EDGES, weights=ww)[0]
    c = 0.5 * (EDGES[1:] + EDGES[:-1])
    x = (c - M_DS) / 0.06

    def T(k, dm):
        h = np.histogram(M_DS + dm + (1 + k) * (mm - M_DS), EDGES, weights=wm)[0]
        return h / max(h.sum(), 1e-9)

    def model(ns, nb, a, k, dm):
        return ns * T(k, dm) + nb * W / W.sum() * (1 + a * x)

    def nll(ns, nb, a, k, dm):
        mu = np.clip(model(ns, nb, a, k, dm), 1e-9, None)
        return float(np.sum(mu - y * np.log(mu)))
    side = y[np.abs(c - M_DS) > 0.04].mean() * len(y)
    m = Minuit(nll, ns=max(y.sum() - side, 100), nb=side, a=0., k=0., dm=0.)
    m.errordef = Minuit.LIKELIHOOD
    m.limits['k'] = (-0.5, 0.8)
    m.limits['dm'] = (-0.01, 0.01)
    m.limits['ns'] = (0, None)
    m.limits['nb'] = (0, None)
    m.migrad()
    m.hesse()
    pred = model(*m.values)
    chi2 = float(np.sum((y - pred) ** 2 / np.clip(pred, 1, None)))
    # chi2 with kappa = 0 and dm free (how much the width alone matters)
    m0 = Minuit(nll, **{k: m.values[k] for k in ('ns', 'nb', 'a', 'dm')}, k=0.)
    m0.errordef = Minuit.LIKELIHOOD
    m0.fixed['k'] = True
    m0.migrad()
    return {'kappa': m.values['k'], 'kappa_err': m.errors['k'], 'dm_MeV': 1e3 * m.values['dm'],
            'dm_err_MeV': 1e3 * m.errors['dm'], 'n_sig': m.values['ns'], 'chi2': chi2, 'ndf': len(y) - 5,
            'dnll_kappa0': float(m0.fval - m.fval), 'valid': bool(m.valid),
            'y': y.tolist(), 'pred': pred.tolist(), 'bkg': (m.values['nb'] * W / W.sum() * (1 + m.values['a'] * x)).tolist()}


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--skims', required=True)
    ap.add_argument('--signflip', required=True)
    ap.add_argument('--out', required=True)
    ap.add_argument('--cut', default='bdt_score5 < 0.1')
    a = ap.parse_args()
    os.makedirs(a.out, exist_ok=True)
    base = ['kkpi_mass', 'charge_class', 'pass_veto_dp', 'bdt_score5', 'k1_eta', 'k2_eta', 'pi_eta']

    def sel(x):
        return (x['kkpi_mass'] > WIN[0]) & (x['kkpi_mass'] < WIN[1]) & (x['pass_veto_dp'] > 0) & \
               eval(a.cut, {'np': np}, x)
    d = B.read_skims(skim_files(a.skims, 'data'), sorted(set(base + SF.FEATURES + ['event', 'run'])),
                     lambda x: sel(x) & (x['charge_class'] <= 1))
    s = B.read_skims(skim_files(a.skims, 'signal'), base + ['gen_cand'],
                     lambda x: sel(x) & (x['charge_class'] == 0) & np.isin(x['gen_cand'], (0, 1, 2, 3)))
    h = B.read_skims(skim_files(a.skims, 'hb'), base + ['gen_cand'],
                     lambda x: sel(x) & (x['charge_class'] == 0) & (x['gen_cand'] >= 10) & (x['gen_cand'] <= 15))
    norm = json.load(open(os.path.join(a.skims, 'norm', 'norm_bdt0.1_sf_vetoDp.json')))
    lam = norm['lambda_hb']
    rs = d['charge_class'] == 0
    ws = ~rs
    wsw = SF.weights_from_arrays(a.signflip, {k: v[ws] for k, v in d.items()})
    mm = np.concatenate([s['kkpi_mass'], h['kkpi_mass']]).astype(float)
    wm = np.concatenate([np.ones(len(s['kkpi_mass'])), np.full(len(h['kkpi_mass']), lam)])
    em = np.concatenate([maxeta(s), maxeta(h)])
    ed = maxeta(d)
    run = d['run']
    q = np.quantile(run[rs], [0, .25, .5, .75, 1])
    cats = {'all': (np.ones(len(rs), bool), np.ones(len(mm), bool))}
    for lo, hi in ((0, 0.7), (0.7, 1.2), (1.2, 2.6)):
        cats['maxeta_%.1f-%.1f' % (lo, hi)] = ((ed >= lo) & (ed < hi), (em >= lo) & (em < hi))
    for i in range(4):
        cats['run_%d-%d' % (q[i], q[i + 1])] = ((run >= q[i]) & (run <= q[i + 1]) if i == 3 else (run >= q[i]) & (run < q[i + 1]),
                                               np.ones(len(mm), bool))
    R = {}
    for name, (cd, cm) in cats.items():
        r = fit(d['kkpi_mass'][rs & cd], d['kkpi_mass'][ws & cd], wsw[cd[ws]], mm[cm], wm[cm])
        R[name] = r
        print('%-22s kappa %+.3f +- %.3f  dm %+.2f +- %.2f MeV  Nsig %7.0f  chi2 %.0f/%d  dNLL(kappa=0) %.1f' % (
            name, r['kappa'], r['kappa_err'], r['dm_MeV'], r['dm_err_MeV'], r['n_sig'], r['chi2'], r['ndf'],
            r['dnll_kappa0']), flush=True)
    json.dump(R, open(os.path.join(a.out, 'ds_width.json'), 'w'), indent=1)
    import matplotlib
    matplotlib.use('Agg')
    import matplotlib.pyplot as plt
    fig, axs = plt.subplots(2, 4, figsize=(22, 9))
    c = 0.5 * (EDGES[1:] + EDGES[:-1])
    for ax, (name, r) in zip(axs.flat, R.items()):
        y, p, b = map(np.array, (r['y'], r['pred'], r['bkg']))
        ax.errorbar(c, y, np.sqrt(y), fmt='k.', ms=3)
        ax.plot(c, p, 'r-')
        ax.plot(c, b, color='gray')
        ax.set_title('%s: width x%.3f, shift %+.2f MeV' % (name, 1 + r['kappa'], r['dm_MeV']), fontsize=10)
    fig.tight_layout()
    fig.savefig(os.path.join(a.out, 'ds_width.png'), dpi=100)


if __name__ == '__main__':
    main()
