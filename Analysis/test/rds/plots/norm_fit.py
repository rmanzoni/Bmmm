#!/usr/bin/env python3
'''
Normalisation of the R(Ds) stack, AN-24-173 v4 Sec. 6.1 and 6.2.2:

  1. Hb locked to the signal MC on the Ds mu nu events (AN eq. 15):
         lambda_Hb = N(Ds mu nu, signal MC) / N(Ds mu nu, Hb MC)
     counted after the same selection (gen_cand == 0, right sign, region,
     D+ veto only with --veto); every Hb event then weighs lambda_Hb.
  2. (signals + Hb) and comb. + fakes (data, mu-pi wrong sign) normalised to
     the data with a binned Poisson fit of m(KKpi) (AN eq. 17):
         data_i = s_mc * rest_i + s_comb * comb_i
     rest = signals (gen_cand 0-3) + lambda_Hb * Hb (gen_cand 10-15).

    python3 norm_fit.py --skims /work/manzoni/rds/plots_rds/skims/v1 --out norm.json \
                        [--region "<numpy expr>"] [--no-hb] [--veto]

No reflection veto by default (5 Nov 2026: dropped until the reflection
question is understood); --veto applies pass_veto_dp.

Writes norm.json (s_mc, s_comb, lambda_hb, yields, fit range, region) and the
fit plot next to it. Without Hb skims (--no-hb, or none found) step 1 is
skipped and rest = signals only.
'''

import os
import sys
import glob
import json
import argparse
import numpy as np
import uproot
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from skimio import skim_files

M_DS = 1.96835
COLS = ['kkpi_mass', 'charge_class', 'pass_veto_dp', 'pass_veto_lc', 'mass', 'mu_pt']
VETO_LC = False   # --veto-lc (2 Dec 2026): Lambda_c reflection veto, pass_veto_lc
MC_COLS = COLS + ['gen_cand']
SIG_CODES = (0, 1, 2, 3)
HB_CODES = (10, 11, 12, 13, 14, 15)


def read(files, cols, region, veto=False, window=None):
    '''Selected rows (veto, region, charge_class <= 1, m(KKpi) in window), cut file by
    file so memory scales with the fit window, not with the skims (7 Nov 2026: the
    unfiltered v2 data, ~3e8 rows, killed the fits). Also returns n_dsmu = selected
    right-sign gen_cand == 0 candidates over the FULL mass range (for lambda_Hb).'''
    out = {c: [] for c in cols}
    n_dsmu = 0
    for i, f in enumerate(files):
        with uproot.open(f) as fi:
            if 'tree' not in fi:
                continue
            a = fi['tree'].arrays(cols, library='np')
        base = a['charge_class'] <= 1
        if veto:
            base &= a['pass_veto_dp'] > 0
        if VETO_LC:
            base &= a['pass_veto_lc'] > 0
        if region:
            base &= eval(region, {'np': np}, a)
        if 'gen_cand' in a:
            n_dsmu += int((base & (a['charge_class'] == 0) & (a['gen_cand'] == 0)).sum())
        if window is not None:
            base &= (a['kkpi_mass'] >= window[0]) & (a['kkpi_mass'] < window[1])
        for c in cols:
            out[c].append(a[c][base])
        if (i + 1) % 50 == 0:
            print('  read %d/%d files' % (i + 1, len(files)), flush=True)
    a = {c: np.concatenate(v) if v else np.zeros(0) for c, v in out.items()}
    return a, np.ones(len(a['kkpi_mass']), bool), n_dsmu


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--skims', required=True)
    ap.add_argument('--out', required=True)
    ap.add_argument('--region', default='', help='extra numpy selection on the skim columns')
    ap.add_argument('--fit-range', nargs=2, type=float, default=[M_DS - 0.06, M_DS + 0.06])
    ap.add_argument('--bins', type=int, default=48)
    ap.add_argument('--no-hb', action='store_true')
    ap.add_argument('--signflip', default='', help='signflip.py work dir: weight the wrong-sign comb. template')
    ap.add_argument('--veto', action='store_true', help='apply the D+ reflection veto (pass_veto_dp)')
    ap.add_argument('--veto-lc', action='store_true', help='apply the Lambda_c reflection veto (pass_veto_lc)')
    ap.add_argument('--swave', default='', help='S-wave fit json: weight signal + Hb MC (swave_weight.py)')
    ap.add_argument('--dalitz', default='', help='SVS->Dalitz map json: weight signal + Hb MC (dalitz_weight.py)')
    ap.add_argument('--trigsf', default='', help='trigger SF json[:map]: weight signal + Hb MC (trigsf_weight.py)')
    ap.add_argument('--muidsf', default='', help='muon medium-ID SF: payload dir[:variation] or 1 for the default (muid_weight.py)')
    ap.add_argument('--bkin', default='', help='b-kinematics json: weight signal + Hb MC in gen B pT (bkin_weight.py)')
    a = ap.parse_args()

    files = {s: skim_files(a.skims, s) for s in ('data', 'signal', 'hb')}
    # columns used by --region (e.g. bdt_score5) are read too
    import re
    for c in sorted(set(re.findall(r'[A-Za-z_][A-Za-z0-9_]*', a.region)) - {'np', 'abs'} - set(COLS)):
        COLS.append(c)
        MC_COLS.append(c)
    use_hb = bool(files['hb']) and not a.no_hb
    print({s: len(v) for s, v in files.items()}, 'use Hb:', use_hb, flush=True)

    if a.signflip:
        import signflip as SF
        for c in SF.raw_inputs(SF.features(a.signflip)) + ['event']:
            if c not in COLS:
                COLS.append(c)
    if a.swave:
        import swave_weight as SW
        SWP = SW.load(a.swave)
        for c in SW.GEN_IN:
            if c not in MC_COLS:
                MC_COLS.append(c)
    if a.dalitz:
        assert not a.swave, '--swave and --dalitz are alternatives'
        import dalitz_weight as DW
        DWP = DW.load(a.dalitz)
        for c in DW.GEN_IN:
            if c not in MC_COLS:
                MC_COLS.append(c)
    if a.bkin:
        import bkin_weight as BK
        BKP = BK.load(a.bkin)
        for c in BK.GEN_IN:
            if c not in MC_COLS:
                MC_COLS.append(c)
    if a.trigsf:
        import trigsf_weight as TS
        TSP = TS.load(a.trigsf)
        for c in TSP['keys']:
            if c not in MC_COLS:
                MC_COLS.append(c)
    if a.muidsf:
        import muid_weight as MI
        MIP = MI.load('' if a.muidsf == '1' else a.muidsf)
        for c in MI.IN:
            if c not in MC_COLS:
                MC_COLS.append(c)
    global VETO_LC
    VETO_LC = a.veto_lc
    win = a.fit_range
    d, dsel, _ = read(files['data'], COLS, a.region, a.veto, win)
    s, ssel, n_sig_dsmu = read(files['signal'], MC_COLS, a.region, a.veto, win)
    lam = None
    if use_hb:
        h, hsel, n_hb_dsmu = read(files['hb'], MC_COLS, a.region, a.veto, win)
        lam = n_sig_dsmu / n_hb_dsmu
        print('lambda_Hb = %d / %d = %.4f' % (n_sig_dsmu, n_hb_dsmu, lam), flush=True)

    lo, hi = a.fit_range
    edges = np.linspace(lo, hi, a.bins + 1)
    H = lambda x, w=None: np.histogram(x, edges, weights=w)[0].astype(float)
    data = H(d['kkpi_mass'][dsel & (d['charge_class'] == 0)])
    mws = dsel & (d['charge_class'] == 1)
    wcomb = SF.weights_from_arrays(a.signflip, {k: v[mws] for k, v in d.items()}) if a.signflip else None
    comb = H(d['kkpi_mass'][mws], wcomb)
    sig_mask = ssel & (s['charge_class'] == 0) & np.isin(s['gen_cand'], SIG_CODES)
    sw = (lambda arr, mk: SW.weights({k: arr[k][mk] for k in SW.GEN_IN}, SWP)) if a.swave else (lambda arr, mk: None)
    if a.dalitz:
        sw = lambda arr, mk: DW.weights({k: arr[k][mk] for k in DW.GEN_IN}, DWP)
    if a.bkin:
        _sw0 = sw

        def sw(arr, mk):
            w0 = _sw0(arr, mk)
            wb = BK.weights({k: arr[k][mk] for k in BK.GEN_IN}, BKP)
            return wb if w0 is None else w0 * wb
    if a.trigsf:
        _sw1 = sw

        def sw(arr, mk):
            w0 = _sw1(arr, mk)
            wt = TS.weights({k: arr[k][mk] for k in TSP['keys']}, TSP)
            return wt if w0 is None else w0 * wt
    if a.muidsf:
        _sw2 = sw

        def sw(arr, mk):
            w0 = _sw2(arr, mk)
            wm = MI.weights({k: arr[k][mk] for k in MI.IN}, MIP)
            return wm if w0 is None else w0 * wm
    rest = H(s['kkpi_mass'][sig_mask], sw(s, sig_mask))
    hb = np.zeros_like(rest)
    if use_hb:
        hb_mask = hsel & (h['charge_class'] == 0) & np.isin(h['gen_cand'], HB_CODES)
        hb = lam * H(h['kkpi_mass'][hb_mask], sw(h, hb_mask))
    rest_tot = rest + hb

    from iminuit import Minuit

    def nll(s_mc, s_comb):
        mu = np.clip(s_mc * rest_tot + s_comb * comb, 1e-9, None)
        return float(np.sum(mu - data * np.log(mu)))
    s0 = max(data.sum() - comb.sum(), 1.) / max(rest_tot.sum(), 1.)
    m = Minuit(nll, s_mc=s0, s_comb=1.)
    m.errordef = Minuit.LIKELIHOOD
    m.limits = [(0, None), (0, None)]
    m.migrad()
    m.hesse()
    s_mc, s_comb = m.values['s_mc'], m.values['s_comb']
    pred = s_mc * rest_tot + s_comb * comb
    chi2 = float(np.sum((data - pred) ** 2 / np.clip(pred, 1, None)))
    frac_comb = s_comb * comb.sum() / pred.sum()
    res = {'s_mc': s_mc, 's_mc_err': m.errors['s_mc'], 's_comb': s_comb, 's_comb_err': m.errors['s_comb'],
           'lambda_hb': lam, 'use_hb': use_hb, 'fit_range': [lo, hi], 'bins': a.bins, 'region': a.region, 'veto': a.veto, 'veto_lc': a.veto_lc, 'signflip': a.signflip, 'swave': a.swave, 'dalitz': a.dalitz, 'bkin': a.bkin, 'trigsf': a.trigsf, 'muidsf': a.muidsf,
           'n_data': float(data.sum()), 'n_comb_raw': float(comb.sum()), 'n_sig_raw': float(rest.sum()),
           'n_hb_weighted': float(hb.sum()), 'comb_fraction': frac_comb, 'chi2': chi2, 'ndf': a.bins - 2,
           'valid': bool(m.valid), 'skims': os.path.abspath(a.skims),
           'n_files': {k: len(v) for k, v in files.items()}}
    json.dump(res, open(a.out, 'w'), indent=1)
    print(json.dumps(res, indent=1))

    import matplotlib
    matplotlib.use('Agg')
    import matplotlib.pyplot as plt
    import mplhep as hep
    plt.style.use(hep.style.CMS)
    fig, (ax, rx) = plt.subplots(2, 1, figsize=(10, 10), sharex=True,
                                 gridspec_kw={'height_ratios': [3, 1], 'hspace': 0.05})
    hep.histplot([s_comb * comb, s_mc * hb, s_mc * rest], edges, stack=True, histtype='fill', ax=ax,
                 label=['Comb. + fakes (data, $\\mu\\pi$ wrong sign)', 'H$_b$', 'Signals'],
                 color=['#bdbdbd', '#3f90da', '#ffa90e'])
    cen = 0.5 * (edges[1:] + edges[:-1])
    ax.errorbar(cen, data, np.sqrt(data), fmt='ko', ms=4, label='Data')
    ax.set_ylabel('Candidates / %.1f MeV' % (1000 * (edges[1] - edges[0])))
    ax.legend(fontsize=14, title='comb. frac. %.3f, $\\chi^2$/ndf %.0f/%d' % (frac_comb, chi2, a.bins - 2),
              title_fontsize=14)
    hep.cms.label('Private Work', data=True, com=13, ax=ax, loc=0, fontsize=16)
    r = np.divide(data, pred, out=np.ones_like(data), where=pred > 0)
    rx.errorbar(cen, r, np.sqrt(data) / np.clip(pred, 1, None), fmt='ko', ms=4)
    rx.axhline(1, color='gray', ls='--')
    rx.set_ylim(0.7, 1.3)
    rx.set_ylabel('Data / pred.')
    rx.set_xlabel('m(KK$\\pi$) (GeV)')
    for ext in ('png', 'pdf'):
        fig.savefig(os.path.splitext(a.out)[0] + '_fit.' + ext, bbox_inches='tight')


if __name__ == '__main__':
    main()
