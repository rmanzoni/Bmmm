#!/usr/bin/env python3
'''
Figures and numbers for the reflection-veto note (veto_note.tex).

    python3 veto_report.py --hists <veto_hists.py output> --skims <skims> --out <dir>

Writes <dir>/fig_*.pdf and <dir>/numbers.tex (\\newcommand macros used by the note).
'''

import os
import sys
import argparse
import numpy as np
import uproot
from scipy.stats import norm
from iminuit import Minuit
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from matplotlib.colors import LogNorm
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import rds_selection as S
from skimio import skim_files

M_DS, M_DP, M_LC = S.M_DS, S.M_DP, S.M_LC
WIN = (M_DS - 0.06, M_DS + 0.06)
C_RS, C_WS, C_SIG, C_G = '#000000', '#7f7f7f', '#3f90da', '#e42536'
plt.rcParams.update({'font.size': 15, 'axes.labelsize': 16, 'legend.fontsize': 12,
                     'xtick.labelsize': 13, 'ytick.labelsize': 13, 'figure.dpi': 100})
REFL = {'pi': dict(m0=M_DP, name='D^+', lab=r'$m(KK\pi)$, $K\to\pi$ [GeV]', veto=S.VETO_DP),
        'p': dict(m0=M_LC, name=r'\Lambda_c^+', lab=r'$m(KK\pi)$, $K\to p$ [GeV]', veto=S.VETO_LC)}


class H:
    def __init__(self, path):
        self.h = np.load(path)
        self.ek = self.h['e_kkpi']
        self.ck = 0.5 * (self.ek[1:] + self.ek[:-1])

    def edges(self, key):
        return self.h['e_' + key]

    def get(self, what, key, reg=('core', 'side')):
        if what == 'sig':
            return sum(self.get('sig%d' % i, key, reg) for i in range(4))
        if what == 'ds':          # every true Ds: signal + Hb-like codes of the signal MC
            return self.get('sig', key, reg) + self.get('hbmc', key, reg)
        return sum(self.h['%s_%s_%s' % (what, r, key)] for r in reg)

    def proj(self, what, key, lo, hi, reg=('core', 'side')):
        m = (self.ck > lo) & (self.ck < hi)
        return self.get(what, key, reg)[m].sum(0)


def save(fig, out, name):
    fig.savefig(os.path.join(out, name + '.pdf'), bbox_inches='tight')
    fig.savefig(os.path.join(out, name + '.png'), bbox_inches='tight', dpi=110)
    plt.close(fig)


def template_fit(h, key, m0, lo, hi, reg=('core', 'side'), sg=0.010, use_ds=True):
    '''RS = a * (true-Ds MC shape) + b * (WS shape), both times (1 + s (x - m0)),
    + n * Gauss(m0, sg); binned Poisson likelihood within m0 +- 150 MeV.'''
    er = h.edges(key)
    c = 0.5 * (er[1:] + er[:-1])
    rs = h.proj('rs', key, lo, hi, reg)
    ws = h.proj('ws', key, lo, hi, reg)
    ds = h.proj('ds', key, lo, hi, reg)
    ds = ds / max(ds.sum(), 1)
    wsn = ws / max(ws.sum(), 1)
    fr = (c > m0 - 0.15) & (c < m0 + 0.15) & (rs > 0)
    g = norm.pdf(c, m0, sg) * (er[1] - er[0])

    def model(a, b, n, s):
        return np.clip((a * ds + b * wsn) * (1 + s * (c - m0)) + n * g, 1e-9, None)

    def nll(a, b, n, s):
        mu = model(a, b, n, s)
        return float(np.sum((mu - rs * np.log(mu))[fr]))
    mm = Minuit(nll, a=0.02 * rs.sum() if use_ds else 0., b=rs.sum(), n=0., s=0.)
    mm.errordef = 0.5
    mm.limits['a'] = (0, None)
    if not use_ds:
        mm.fixed['a'] = True
    mm.migrad()
    if not mm.valid:                      # restart once from the result
        mm.migrad()
    mm.hesse()
    v = mm.values
    en = mm.errors['n'] if (mm.valid and mm.errors['n'] > 100) else np.nan   # < 100: fit at a boundary
    return dict(n=v['n'] if np.isfinite(en) else np.nan, en=en, a=v['a'], b=v['b'], s=v['s'], c=c, er=er, rs=rs,
                ds=v['a'] * ds * (1 + v['s'] * (c - m0)), ws=v['b'] * wsn * (1 + v['s'] * (c - m0)),
                g=g, fr=fr, total=model(v['a'], v['b'], v['n'], v['s']))


def fig_kin2d(h, key, out):
    r = REFL[key]
    ey = h.edges(key)
    fig, axs = plt.subplots(2, 1, figsize=(6.4, 10), sharex=True)
    for ax, what, title in ((axs[0], 'ds', r'MC: true $D_s\to\phi\pi$ (signal + $H_b$ codes)'),
                            (axs[1], 'ws', r'data: $\mu\pi$ wrong sign (comb.)')):
        z = h.get(what, key)
        z = np.where(z > 0, z, np.nan)
        pc = ax.pcolormesh(h.ek, ey, z.T, norm=LogNorm(), cmap='viridis', rasterized=True)
        ax.axhspan(r['m0'] - r['veto'], r['m0'] + r['veto'], color='red', alpha=0.15)
        ax.axhline(r['m0'], color='red', lw=1.2, ls='--')
        for x in WIN:
            ax.axvline(x, color='white', lw=1, ls=':')
        ax.set_ylabel(r['lab'])
        ax.set_title(title, fontsize=13)
        fig.colorbar(pc, ax=ax, pad=0.01)
    axs[1].set_xlabel(r'$m(KK\pi)$ [GeV]')
    save(fig, out, 'fig_kin2d_%s' % key)


def fig_ratio2d(h, key, out):
    r = REFL[key]
    ey = h.edges(key)
    rs, ws = h.get('rs', key), h.get('ws', key)
    m = (h.ck > 2.04)
    k = rs[m].sum() / ws[m].sum()
    with np.errstate(all='ignore'):
        rat = np.where((ws > 400), rs / (k * ws), np.nan)
    fig, ax = plt.subplots(figsize=(6.4, 5.4))
    pc = ax.pcolormesh(h.ek, ey, rat.T, vmin=0.85, vmax=1.15, cmap='RdBu_r', rasterized=True)
    ax.axhline(r['m0'], color='k', lw=1, ls='--')
    for x in WIN:
        ax.axvline(x, color='k', lw=1, ls=':')
    ax.set_xlabel(r'$m(KK\pi)$ [GeV]')
    ax.set_ylabel(r['lab'])
    fig.colorbar(pc, ax=ax, pad=0.01, label='RS / WS (normalised)')
    ax.set_ylim(r['m0'] - 0.25, r['m0'] + 0.25)
    save(fig, out, 'fig_ratio2d_%s' % key)


def fig_slices(h, key, out):
    r = REFL[key]
    er = h.edges(key)
    c = 0.5 * (er[1:] + er[:-1])
    # where a reflection can sit kinematically, away from the Ds peak:
    # K->pi raises m(KKpi) (D+ reflection at m(KKpi) > ~1.97), K->p lowers it
    slices = {'pi': [(1.99, 2.04), (2.04, 2.09), (2.09, 2.15)],
              'p': [(1.75, 1.82), (1.82, 1.87), (1.87, 1.93)]}[key]
    fig, axs = plt.subplots(len(slices), 1, figsize=(6.4, 9), sharex=True)
    for ax, (lo, hi) in zip(axs, slices):
        for reg, col, lab in ((('core',), '#3f90da', r'$|m(KK)-m_\phi|<6$ MeV'),
                              (('side',), '#e76300', r'$6<|m(KK)-m_\phi|<20$ MeV')):
            rs = h.proj('rs', key, lo, hi, reg)
            ws = h.proj('ws', key, lo, hi, reg)
            ok = ws > 200
            k = rs[ok].sum() / ws[ok].sum()
            with np.errstate(all='ignore'):
                y = rs / (k * ws)
                e = y * np.sqrt(1 / rs + 1 / ws)
            ax.errorbar(c[ok], y[ok], e[ok], fmt='o', ms=3, color=col, label=lab)
        ax.axvline(r['m0'], color='red', ls='--', lw=1)
        ax.axvspan(r['m0'] - r['veto'], r['m0'] + r['veto'], color='red', alpha=0.1)
        ax.axhline(1, color='gray', lw=0.8)
        ax.set_ylim(0.85, 1.15)
        ax.set_ylabel('RS / WS')
        ax.text(0.03, 0.85, r'$%.2f<m(KK\pi)<%.2f$' % (lo, hi), transform=ax.transAxes, fontsize=13)
    axs[0].legend(loc='lower left', fontsize=11)
    axs[-1].set_xlabel(r['lab'])
    axs[-1].set_xlim(r['m0'] - 0.2, r['m0'] + 0.2)
    save(fig, out, 'fig_slices_%s' % key)


def fig_dswin_fit(h, key, out, ul_n):
    r = REFL[key]
    f = template_fit(h, key, r['m0'], *WIN)
    c, er, fr = f['c'], f['er'], f['fr']
    fig, (ax, rx) = plt.subplots(2, 1, figsize=(6.4, 7.4), sharex=True,
                                 gridspec_kw={'height_ratios': [3, 1], 'hspace': 0.05})
    w = er[1] - er[0]
    ax.fill_between(c[fr], 0, f['ws'][fr], step='mid', color='#bdbdbd', label='WS data (comb.)')
    ax.fill_between(c[fr], f['ws'][fr], f['ws'][fr] + f['ds'][fr], step='mid', color=C_SIG, alpha=0.8,
                    label=r'true $D_s$ MC')
    ax.errorbar(c[fr], f['rs'][fr], np.sqrt(f['rs'][fr]), fmt='ko', ms=3, label='RS data')
    ax.plot(c[fr], f['ws'][fr] + f['ds'][fr] + ul_n * f['g'][fr], color=C_G, lw=1.5,
            label=r'+ $%s$ peak, %.0f cand.' % (r['name'], ul_n))
    ax.axvspan(r['m0'] - r['veto'], r['m0'] + r['veto'], color='red', alpha=0.08)
    ax.set_ylabel('candidates / %.0f MeV' % (1e3 * w))
    ax.legend(fontsize=11, loc='upper right' if key == 'p' else 'upper left')
    pred = f['ws'] + f['ds']
    pull = (f['rs'] - pred) / np.sqrt(np.clip(pred, 1, None))
    rx.bar(c[fr], pull[fr], width=w, color='gray')
    rx.plot(c[fr], ul_n * f['g'][fr] / np.sqrt(np.clip(pred[fr], 1, None)), color=C_G, lw=1.5)
    rx.axhline(0, color='k', lw=0.8)
    rx.set_ylabel('pull')
    rx.set_xlabel(r['lab'])
    rx.set_xlim(r['m0'] - 0.15, r['m0'] + 0.15)
    save(fig, out, 'fig_dswin_fit_%s' % key)
    return f


def fig_scan(h, out):
    res = {}
    fig, axs = plt.subplots(2, 1, figsize=(6.4, 8))
    for ax, key in zip(axs, ('pi', 'p')):
        r = REFL[key]
        xs = np.round(np.arange(r['m0'] - 0.07, r['m0'] + 0.0701, 0.005), 4)
        ns, es = [], []
        for x in xs:
            f = template_fit(h, key, x, *WIN)
            ns.append(f['n'])
            es.append(f['en'])
        ns, es = np.array(ns), np.array(es)
        res[key] = (xs, ns, es)
        ok = np.isfinite(es)
        ax.errorbar(xs[ok], ns[ok], es[ok], fmt='o', color='k', ms=4)
        ax.axhline(0, color='gray', lw=0.8)
        ax.axvline(r['m0'], color='red', ls='--', label=r'$m(%s)$' % r['name'])
        ax.set_xlabel(r'position of the Gaussian [GeV], ' + r['lab'].split(',')[1].strip().replace(' [GeV]', ''))
        ax.set_ylabel('fitted peak yield')
        ax.legend(fontsize=12)
    fig.tight_layout()
    save(fig, out, 'fig_scan')
    return res


def fig_eff(h, out, sig_unbinned):
    fig, axs = plt.subplots(2, 1, figsize=(6.4, 9), sharex=True)
    for ax, key in zip(axs, ('pi', 'p')):
        r = REFL[key]
        er = h.edges(key)
        c = 0.5 * (er[1:] + er[:-1])
        inwin = np.abs(c - r['m0']) < r['veto'] - 1e-6
        for what, col, lab in (('rs', C_RS, 'RS data'), ('ws', C_WS, 'WS data (comb.)'),
                               ('ds', C_SIG, r'true $D_s$ MC')):
            z = h.get(what, key)
            n = z.sum(1)
            ok = n > (50 if what == 'ds' else 1000)
            eff = 1 - z[:, inwin].sum(1) / np.clip(n, 1, None)
            ax.plot(h.ck[ok], eff[ok], 'o-' if what != 'ds' else 's', color=col, ms=3, lw=1, label=lab)
        ax.set_ylabel(r'pass $\pm%.0f$ MeV $%s$ veto' % (1e3 * r['veto'], r['name']))
        for x in WIN:
            ax.axvline(x, color='k', ls=':', lw=1)
        ax.set_ylim(0.3, 1.02)
        ax.legend(fontsize=11, loc='lower left')
    axs[-1].set_xlabel(r'$m(KK\pi)$ [GeV]')
    save(fig, out, 'fig_eff')


def fig_mkkpi(h, out):
    fig, axs = plt.subplots(2, 1, figsize=(6.4, 9), sharex=True)
    ek, ck = h.ek, h.ck
    w = ek[1] - ek[0]
    er = h.edges('pi')
    c = 0.5 * (er[1:] + er[:-1])
    veto = np.abs(c - M_DP) < S.VETO_DP - 1e-6
    rs0, ws0 = h.get('rs', 'pi').sum(1), h.get('ws', 'pi').sum(1)
    k = rs0[ck > 2.04].sum() / ws0[ck > 2.04].sum()      # one k, from no veto
    for lab, sl, ls in (('no veto', slice(None), '-'), (r'$D^+$ veto $\pm50$ MeV', ~veto, '--')):
        rs = h.get('rs', 'pi')[:, sl].sum(1)
        ws = h.get('ws', 'pi')[:, sl].sum(1)
        axs[0].step(ck, rs, where='mid', color=C_RS, ls=ls, label='RS, ' + lab)
        axs[0].step(ck, ws, where='mid', color=C_WS, ls=ls, label='WS, ' + lab)
        d = rs - k * ws
        axs[1].errorbar(ck, d, np.sqrt(rs + k * k * ws), fmt='o' if ls == '-' else 's', ms=3,
                        color='k' if ls == '-' else 'red', label=lab)
    axs[0].set_ylabel('candidates / %.0f MeV' % (1e3 * w))
    axs[0].legend(fontsize=10, ncol=2, loc='lower center')
    axs[0].set_ylim(0, None)
    axs[1].axhline(0, color='gray', lw=0.8)
    axs[1].set_ylabel(r'RS $-$ $k\cdot$WS')
    axs[1].set_xlabel(r'$m(KK\pi)$ [GeV]')
    axs[1].legend(fontsize=11, loc='upper right')
    for ax in axs:
        for x in WIN:
            ax.axvline(x, color='k', ls=':', lw=1)
    axs[1].text(M_DP, 3500, r'$D^+\to\phi\pi^+$', fontsize=12, ha='center')
    axs[1].text(M_DS - 0.012, 15500, r'$D_s^+$', fontsize=12, ha='right')
    save(fig, out, 'fig_mkkpi')


def sig_losses(skims, nfiles=6):
    cols = ['kkpi_mass', 'charge_class', 'gen_cand', 'k1_charge', 'pi_charge',
            'refl_k1_as_pi', 'refl_k2_as_pi', 'refl_k1_as_p', 'refl_k2_as_p']
    parts = []
    for f in skim_files(skims, 'signal')[:nfiles]:
        parts.append(uproot.open(f)['tree'].arrays(cols, library='np'))
    a = {c: np.concatenate([p[c] for p in parts]) for c in cols}
    m = (a['charge_class'] == 0) & np.isin(a['gen_cand'], (0, 1, 2, 3)) & (np.abs(a['kkpi_mass'] - M_DS) < 0.06)
    pi, p = S.same_charge_kaon(a, 'as_pi')[m], S.same_charge_kaon(a, 'as_p')[m]
    rows = []
    for w in (0.010, 0.015, 0.020, 0.030, 0.050):
        rows.append((w, np.mean(np.abs(pi - M_DP) < w), np.mean(np.abs(p - M_LC) < w)))
    return rows, int(m.sum()), np.percentile(pi, [50, 95, 99, 99.9])


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--hists', required=True)
    ap.add_argument('--skims', required=True)
    ap.add_argument('--out', required=True)
    a = ap.parse_args()
    os.makedirs(a.out, exist_ok=True)
    h = H(a.hists)
    mac = {}

    rows, nsig, pct = sig_losses(a.skims)
    mac['nSigLoss'] = '%d' % nsig
    mac['sigPctNinetyNine'] = '%.3f' % pct[2]
    mac['sigPctNinetyNineNine'] = '%.3f' % pct[3]
    for w, lpi, lp in rows:
        tag = {0.010: 'Ten', 0.015: 'Fifteen', 0.020: 'Twenty', 0.030: 'Thirty', 0.050: 'Fifty'}[w]
        mac['lossDp' + tag] = '%.1f' % (100 * lpi)
        mac['lossLc' + tag] = '%.1f' % (100 * lp)

    for key in ('pi', 'p'):
        fig_kin2d(h, key, a.out)
        fig_ratio2d(h, key, a.out)
        fig_slices(h, key, a.out)
    fig_eff(h, a.out, None)
    fig_mkkpi(h, a.out)
    scan = fig_scan(h, a.out)

    # Ds-window fits at the nominal masses, sigma 7/10/15 MeV, all m(KK); core/side
    for key, tag in (('pi', 'Dp'), ('p', 'Lc')):
        r = REFL[key]
        f = template_fit(h, key, r['m0'], *WIN)
        mac['n%s' % tag] = '%.0f' % f['n']
        mac['en%s' % tag] = '%.0f' % f['en']
        mac['nDs%s' % tag] = '%.0f' % f['a']
        mac['frac%s' % tag] = '%.1f' % (100 * f['n'] / f['a'])
        mac['efrac%s' % tag] = '%.1f' % (100 * f['en'] / f['a'])
        ul = max(f['n'], 0) + 1.64 * f['en']
        mac['ul%s' % tag] = '%.0f' % ul
        mac['ulfrac%s' % tag] = '%.1f' % (100 * ul / f['a'])
        for sg, st in ((0.007, 'Seven'), (0.015, 'Fifteen')):
            g = template_fit(h, key, r['m0'], *WIN, sg=sg)
            mac['n%s%s' % (tag, st)] = '%.0f' % g['n']
            mac['en%s%s' % (tag, st)] = '%.0f' % g['en']
        xs, ns, es = scan[key]
        i = int(np.nanargmax(ns / es))
        mac['scanMax%s' % tag] = '%.3f' % xs[i]
        mac['scanMaxN%s' % tag] = '%.0f' % ns[i]
        mac['scanMaxSig%s' % tag] = '%.1f' % (ns[i] / es[i])
        # side bands of m(KKpi), no Ds template
        for (lo, hi), st in (((2.04, 2.15), 'High'),):
            g = template_fit(h, key, r['m0'], lo, hi, use_ds=False)
            mac['n%s%s' % (tag, st)] = '%.0f' % g['n']
            mac['en%s%s' % (tag, st)] = '%.0f' % g['en']
            mac['nRs%s%s' % (tag, st)] = '%.0f' % g['rs'][np.abs(g['c'] - r['m0']) < r['veto']].sum()
        fig_dswin_fit(h, key, a.out, ul)
        # fraction removed by the nominal veto, Ds window
        er = h.edges(key)
        c = 0.5 * (er[1:] + er[:-1])
        inwin = np.abs(c - r['m0']) < r['veto'] - 1e-6
        for what in ('rs', 'ws', 'ds'):
            z = h.proj(what, key, *WIN)
            mac['rm%s%s' % (tag, what.capitalize())] = '%.1f' % (100 * z[inwin].sum() / z.sum())
    mac['nRsWin'] = '%.0f' % h.proj('rs', 'pi', *WIN).sum()
    mac['nWsWin'] = '%.0f' % h.proj('ws', 'pi', *WIN).sum()

    with open(os.path.join(a.out, 'numbers.tex'), 'w') as fo:
        for k, v in sorted(mac.items()):
            fo.write('\\newcommand{\\%s}{%s}\n' % (k, v))
    for k, v in sorted(mac.items()):
        print('%-24s %s' % (k, v))


if __name__ == '__main__':
    main()
