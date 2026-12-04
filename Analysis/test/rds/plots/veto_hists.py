#!/usr/bin/env python3
'''
2D histograms for the reflection-veto study (veto_report.py makes the plots).

    python3 veto_hists.py --skims /work/manzoni/rds/plots_rds/skims/v1 --out hists.npz [--jobs 24]
                          [--cut "bdt_score5 < 0.1"]     # extra numpy selection, e.g. after the BDT

For every skim candidate (trigger + offline selection, all candidates, MC
truth-matched), filled per sample / charge class / m(KK) region:

  kkpi_vs_pi   m(KKpi) x m(KKpi with the same-charge kaon as a pion)   D+ -> K pi pi
  kkpi_vs_p    m(KKpi) x m(KKpi with the same-charge kaon as a proton) Lc -> p K pi

m(KK) regions: 'core' |m(KK) - m(phi)| < 6 MeV, 'side' 6-20 MeV (the
preselection keeps 20 MeV). A reflection has a flat m(KK) (no phi), so it is
relatively enhanced in 'side'.
'''

import os
import sys
import argparse
import numpy as np
import uproot
from multiprocessing import Pool
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from skimio import skim_files
import rds_selection as S

M_PHI = 1.019461
E_KKPI = np.linspace(1.75, 2.15, 81)          # 5 MeV
E_PI = np.linspace(1.55, 2.15, 121)           # 5 MeV
E_P = np.linspace(1.95, 2.65, 141)            # 5 MeV
COLS = ['kkpi_mass', 'kk_mass', 'charge_class', 'k1_charge', 'pi_charge',
        'refl_k1_as_pi', 'refl_k2_as_pi', 'refl_k1_as_p', 'refl_k2_as_p']


CUT = ''


def cut_cols(cut):
    import re
    return sorted(set(re.findall(r'[A-Za-z_][A-Za-z0-9_]*', cut)) - {'np', 'abs'} - set(COLS))


def one(args):
    f, mc, cut = args
    cols = COLS + (['gen_cand'] if mc else []) + cut_cols(cut)
    out = {}
    with uproot.open(f) as fi:
        if 'tree' not in fi:
            return out
        for a in fi['tree'].iterate(cols, library='np', step_size=2_000_000):
            mpi = S.same_charge_kaon(a, 'as_pi')
            mp = S.same_charge_kaon(a, 'as_p')
            dkk = np.abs(a['kk_mass'] - M_PHI)
            keep = eval(cut, {'np': np}, a) if cut else np.ones(len(dkk), bool)
            groups = {}
            if mc:
                for code in (0, 1, 2, 3):
                    groups['sig%d' % code] = (a['charge_class'] == 0) & (a['gen_cand'] == code)
                groups['hbmc'] = (a['charge_class'] == 0) & (a['gen_cand'] >= 10) & (a['gen_cand'] <= 15)
            else:
                groups['rs'] = a['charge_class'] == 0
                groups['ws'] = a['charge_class'] == 1
            for g, m in groups.items():
                for reg, rm in (('core', dkk < 0.006), ('side', dkk >= 0.006)):
                    mm = m & rm & keep
                    for key, y, ey in (('pi', mpi, E_PI), ('p', mp, E_P)):
                        h, _, _ = np.histogram2d(a['kkpi_mass'][mm], y[mm], (E_KKPI, ey))
                        k = '%s_%s_%s' % (g, reg, key)
                        out[k] = out.get(k, 0) + h
    return out


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--skims', required=True)
    ap.add_argument('--out', required=True)
    ap.add_argument('--jobs', type=int, default=24)
    ap.add_argument('--cut', default='')
    a = ap.parse_args()
    tasks = [(f, False, a.cut) for f in skim_files(a.skims, 'data')] + \
            [(f, True, a.cut) for f in skim_files(a.skims, 'signal')]
    print('%d files' % len(tasks), flush=True)
    tot = {}
    with Pool(a.jobs) as p:
        for i, r in enumerate(p.imap_unordered(one, tasks)):
            for k, v in r.items():
                tot[k] = tot.get(k, 0) + v
            if i % 10 == 0:
                print('%d/%d' % (i + 1, len(tasks)), flush=True)
    np.savez_compressed(a.out, e_kkpi=E_KKPI, e_pi=E_PI, e_p=E_P, cut=np.array(a.cut), **tot)
    print('wrote', a.out)


if __name__ == '__main__':
    main()
