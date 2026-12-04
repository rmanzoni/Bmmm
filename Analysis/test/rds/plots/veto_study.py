#!/usr/bin/env python3
'''
Reflection-veto study and cutflow summary for one skim version.

    python3 veto_study.py --skims /work/manzoni/rds/plots_rds/skims/v1 --out <dir>

For the kaon with the same charge as the pion:
  m(K->pi)  m(KKpi) with that kaon as a pion   (D+ -> K pi pi, veto +-50 MeV)
  m(K->p)   m(KKpi) with that kaon as a proton (Lc+ -> p K pi, veto +-20 MeV)
Plots data right sign (RS), data mu-pi wrong sign (comb.), truth-matched
signal and Hb (shapes), with the windows; tables of the fraction each veto
removes per category, and a peak test: data RS counts in the window vs a
straight-line fit to the neighbouring sidebands, which says whether there is
a reflection to veto at all. The cutflows of all skim jobs are summed into
cutflow.txt.
'''

import os
import sys
import glob
import json
import argparse
import collections
import numpy as np
import uproot
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from skimio import skim_files
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
import mplhep as hep

import rds_selection as S

COLS = ['kkpi_mass', 'charge_class', 'k1_charge', 'pi_charge', 'refl_k1_as_pi', 'refl_k2_as_pi',
        'refl_k1_as_p', 'refl_k2_as_p', 'pass_veto_dp', 'pass_veto_lc']
M_DS = S.M_DS


def read(files, mc):
    cols = COLS + (['gen_cand'] if mc else [])
    parts = collections.defaultdict(list)
    for f in files:
        with uproot.open(f) as fi:
            if 'tree' not in fi:
                continue
            a = fi['tree'].arrays(cols, library='np')
        for c in cols:
            parts[c].append(a[c])
    a = {c: np.concatenate(v) for c, v in parts.items()}
    a['m_k_as_pi'] = S.same_charge_kaon(a, 'as_pi')
    a['m_k_as_p'] = S.same_charge_kaon(a, 'as_p')
    return a


def sum_cutflows(sdir):
    tot = {}
    for f in glob.glob(os.path.join(sdir, 'cutflow_*.json')):
        d = json.load(open(f))
        for k, v in d.items():
            if isinstance(v, dict):
                tot.setdefault(k, collections.Counter()).update(v)
            elif isinstance(v, int):
                tot[k] = tot.get(k, 0) + v
    return tot


def peak_test(x, centre, window, side=(0.02, 0.06)):
    '''Counts within +-window of centre vs a linear fit to the sidebands
    window+side[0] .. window+side[1] on each side (scaled to the window).'''
    lo_in, hi_in = window + side[0], window + side[1]
    d = x - centre
    sb = ((np.abs(d) > lo_in) & (np.abs(d) < hi_in))
    sig = np.abs(d) < window
    edges = np.linspace(-hi_in, hi_in, 41)
    h, _ = np.histogram(d[sb], edges)
    cen = 0.5 * (edges[1:] + edges[:-1])
    use = (np.abs(cen) > lo_in) & (h > 0)
    if use.sum() < 3:
        return None
    p = np.polyfit(cen[use], h[use], 1, w=1 / np.sqrt(h[use]))
    bw = edges[1] - edges[0]
    expect = (np.polyval(p, 0.0) * 2 * window) / bw
    obs = int(sig.sum())
    return {'observed': obs, 'expected': float(expect), 'excess': obs - float(expect),
            'excess_sigma': (obs - expect) / np.sqrt(max(expect, 1.))}


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--skims', required=True)
    ap.add_argument('--out', required=True)
    a = ap.parse_args()
    os.makedirs(a.out, exist_ok=True)
    plt.style.use(hep.style.CMS)

    samples = {}
    for s, mc in (('data', False), ('signal', True), ('hb', True)):
        files = skim_files(a.skims, s)
        if files:
            samples[s] = read(files, mc)
    d = samples['data']
    cats = {'data RS': d, }
    cats_masks = {'data RS': d['charge_class'] == 0, 'data comb. (mu-pi WS)': d['charge_class'] == 1}
    cat_arrays = {'data RS': d, 'data comb. (mu-pi WS)': d}
    names = {0: 'Ds mu nu', 1: 'Ds* mu nu', 2: 'Ds tau nu', 3: 'Ds* tau nu'}
    for code, n in names.items():
        cat_arrays['signal ' + n] = samples['signal']
        cats_masks['signal ' + n] = samples['signal']['gen_cand'] == code
    if 'hb' in samples:
        cat_arrays['Hb (gen_cand 10-15)'] = samples['hb']
        cats_masks['Hb (gen_cand 10-15)'] = np.isin(samples['hb']['gen_cand'], (10, 11, 12, 13, 14, 15))

    lines = ['# reflection vetoes, skims %s' % a.skims,
             '# D+ window +-%.0f MeV, Lc window +-%.0f MeV (same-charge kaon)' % (1e3 * S.VETO_DP, 1e3 * S.VETO_LC), '',
             '%-28s %10s %12s %12s %12s' % ('category', 'cands', 'D+ veto rm', 'Lc veto rm', 'both rm')]
    win = np.abs(d['kkpi_mass'] - M_DS) < 0.06
    for cat, m in cats_masks.items():
        arr = cat_arrays[cat]
        mm = m & ((np.abs(arr['kkpi_mass'] - M_DS) < 0.06))
        n = mm.sum()
        rdp = 1 - arr['pass_veto_dp'][mm].mean() if n else np.nan
        rlc = 1 - arr['pass_veto_lc'][mm].mean() if n else np.nan
        rb = 1 - (arr['pass_veto_dp'][mm] & arr['pass_veto_lc'][mm]).mean() if n else np.nan
        lines.append('%-28s %10d %11.1f%% %11.1f%% %11.1f%%' % (cat, n, 100 * rdp, 100 * rlc, 100 * rb))
    lines.append('(within |m(KKpi) - m(Ds)| < 60 MeV)')

    # peak tests in data RS, in the Ds window and outside it
    rs = d['charge_class'] == 0
    lines += ['', '# peak test in data RS: counts in the veto window vs linear sidebands']
    for lab, m in (('|m(KKpi)-m(Ds)|<60 MeV', rs & win), ('all m(KKpi)', rs)):
        for what, centre, w in (('D+ (K->pi)', S.M_DP, S.VETO_DP), ('Lc (K->p)', S.M_LC, S.VETO_LC)):
            key = 'm_k_as_pi' if 'D+' in what else 'm_k_as_p'
            r = peak_test(d[key][m], centre, w)
            lines.append('%-24s %-12s %s' % (lab, what, json.dumps({k: round(v, 1) if isinstance(v, float) else v for k, v in r.items()}) if r else 'n/a'))

    # plots: reflection masses, shapes, windows
    for key, centre, w, xr, lab in (('m_k_as_pi', S.M_DP, S.VETO_DP, (1.6, 2.2), 'm(KK$\\pi$), K$\\to\\pi$ (GeV)'),
                                    ('m_k_as_p', S.M_LC, S.VETO_LC, (2.0, 2.6), 'm(KK$\\pi$), K$\\to$p (GeV)')):
        for wname, wm in (('dswin', True), ('all', False)):
            fig, ax = plt.subplots(figsize=(10, 8))
            edges = np.linspace(*xr, 61)
            for cat, m in cats_masks.items():
                arr = cat_arrays[cat]
                mm = m & (np.abs(arr['kkpi_mass'] - M_DS) < 0.06) if wm else m
                if mm.sum() == 0:
                    continue
                ls = '-' if cat.startswith('data') else '--'
                hep.histplot(np.histogram(arr[key][mm], edges)[0], edges, density=True, ax=ax, label=cat, ls=ls)
            ax.axvspan(centre - w, centre + w, color='red', alpha=0.15, label='veto window')
            ax.set_xlabel(lab)
            ax.set_ylabel('a.u.')
            ax.legend(fontsize=13)
            hep.cms.label('Private Work', data=True, com=13, ax=ax, loc=0, fontsize=16)
            for ext in ('png', 'pdf'):
                fig.savefig(os.path.join(a.out, '%s_%s.%s' % (key, wname, ext)), bbox_inches='tight')
            plt.close(fig)
        # data RS absolute, to see the peak
        fig, ax = plt.subplots(figsize=(10, 8))
        for lab2, m in (('data RS, Ds window', rs & win), ('data RS, all m(KK$\\pi$)', rs)):
            hep.histplot(np.histogram(d[key][m], edges)[0], edges, ax=ax, label=lab2)
        ax.axvspan(centre - w, centre + w, color='red', alpha=0.15, label='veto window')
        ax.set_xlabel(lab)
        ax.set_ylabel('candidates')
        ax.legend(fontsize=13)
        hep.cms.label('Private Work', data=True, com=13, ax=ax, loc=0, fontsize=16)
        for ext in ('png', 'pdf'):
            fig.savefig(os.path.join(a.out, '%s_data.%s' % (key, ext)), bbox_inches='tight')
        plt.close(fig)

    # m(KKpi) of data RS before / after each veto
    fig, ax = plt.subplots(figsize=(10, 8))
    edges = np.linspace(1.75, 2.15, 81)
    for lab2, m in (('no veto', rs), ('D+ veto', rs & (d['pass_veto_dp'] > 0)),
                    ('Lc veto', rs & (d['pass_veto_lc'] > 0)),
                    ('both', rs & (d['pass_veto_dp'] > 0) & (d['pass_veto_lc'] > 0))):
        hep.histplot(np.histogram(d['kkpi_mass'][m], edges)[0], edges, ax=ax, label=lab2)
    ax.set_xlabel('m(KK$\\pi$) (GeV)')
    ax.set_ylabel('candidates')
    ax.legend(fontsize=13)
    hep.cms.label('Private Work', data=True, com=13, ax=ax, loc=0, fontsize=16)
    for ext in ('png', 'pdf'):
        fig.savefig(os.path.join(a.out, 'kkpi_mass_vetoes.%s' % ext), bbox_inches='tight')
    plt.close(fig)

    # cutflows
    cf = ['# cutflow (candidates; events in brackets), summed over the skim jobs']
    for s in samples:
        t = sum_cutflows(os.path.join(a.skims, s))
        cf.append('\n## %s' % s)
        for st in S.STEPS:
            cf.append('  %-10s %12d  (%d)' % (st, t['cands'].get(st, 0), t['events'].get(st, 0)))
        for k in ('charge_class', 'gen_cand_no_truth', 'gen_cand', 'tree_gen_sig'):
            if t.get(k):
                cf.append('  %-18s %s' % (k, dict(sorted(t[k].items(), key=lambda kv: int(kv[0])))))
    open(os.path.join(a.out, 'cutflow.txt'), 'w').write('\n'.join(cf) + '\n')
    open(os.path.join(a.out, 'vetoes.txt'), 'w').write('\n'.join(lines) + '\n')
    print('\n'.join(cf))
    print('\n'.join(lines))


if __name__ == '__main__':
    main()
