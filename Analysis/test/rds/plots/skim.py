#!/usr/bin/env python3
'''
Skim R(Ds) ntuples for the data/MC plots: every candidate passing trigger +
offline selection, right sign or mu-pi wrong sign (MC: truth-matched only, unless --no-truth),
every branch kept, plus

    pass_veto_dp     1 if outside the D+ -> K pi pi reflection window
    pass_veto_lc     1 if outside the Lc+ -> p K pi reflection window
                     (stored, not cut, so the vetoes can be studied)

    python3 skim.py --out skim.root --cutflow cutflow.json [--mc] in1.root in2.root ...

Inputs may be local paths or root:// URLs. The cutflow JSON has, per step of
rds_selection.STEPS, candidates and events, plus the final rows split by
charge_class and (MC) by gen_cand, and the tree_gen counts by gen_sig.
'''

import os
import sys
import json
import argparse
import collections
import numpy as np
import uproot

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import rds_selection as S                                     # noqa: E402

STEP = 100000


def n_events(c, mask):
    if not mask.any():
        return 0
    k = np.stack([c['run'][mask], c['lumi'][mask], c['event'][mask]], 1)
    return int(len(np.unique(k, axis=0)))


def skim_file(path, fout, is_mc, flow, no_truth=False):
    with uproot.open(path) as f:
        t = f['tree']
        cols = t.arrays(S.SEL_COLUMNS + (['gen_cand'] if is_mc else []), library='np')
        # --no-truth (QCD, 3 Dec 2026): keep every candidate, gen_cand only stored and counted
        final, steps = S.select({k: v for k, v in cols.items() if k != 'gen_cand'} if no_truth else cols, veto=False)
        veto = S.refl_veto(cols)
        vdp, vlc = S.veto_dp(cols), S.veto_lc(cols)
        for st in S.STEPS:
            flow['cands'][st] += int(steps[st].sum())
            flow['events'][st] += n_events(cols, steps[st])
        flow['cands']['refl_veto_pass'] += int((final & veto).sum())
        for k, v in collections.Counter(cols['charge_class'][final].astype(int).tolist()).items():
            flow['charge_class'][str(k)] += v
        if is_mc:
            # before truth matching: what the offline selection keeps, by category
            pre = steps['trigger'] & S.offline(cols) & S.sign(cols)
            for k, v in collections.Counter(cols['gen_cand'][pre].astype(int).tolist()).items():
                flow['gen_cand_no_truth'][str(k)] += v
            gc = cols['gen_cand']
            for k, v in collections.Counter(gc[final].astype(int).tolist()).items():
                flow['gen_cand'][str(k)] += v
            for k, v in collections.Counter(gc[final & veto].astype(int).tolist()).items():
                flow['gen_cand_veto'][str(k)] += v
            if 'tree_gen' in f:
                gs = f['tree_gen']['gen_sig'].array(library='np')
                for k, v in collections.Counter(gs.astype(int).tolist()).items():
                    flow['tree_gen_sig'][str(k)] += v
        sel = np.flatnonzero(final)
        flow['rows'] += len(sel)
        if len(sel) == 0:
            return
        branches = [b.name for b in t.branches]
        start = 0
        for chunk in t.iterate(branches, library='np', step_size=STEP):
            n = len(chunk['run'])
            loc = sel[(sel >= start) & (sel < start + n)] - start
            if len(loc):
                out = {b: chunk[b][loc] for b in branches}
                out['pass_veto_dp'] = vdp[loc + start].astype(np.int8)
                out['pass_veto_lc'] = vlc[loc + start].astype(np.int8)
                if 'tree' in fout:
                    fout['tree'].extend(out)
                else:
                    fout.mktree('tree', {b: v.dtype for b, v in out.items()})
                    fout['tree'].extend(out)
            start += n


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--out', required=True)
    ap.add_argument('--cutflow', required=True)
    ap.add_argument('--mc', action='store_true')
    ap.add_argument('--no-truth', action='store_true', help='MC without the truth-matching requirement (QCD)')
    ap.add_argument('inputs', nargs='+')
    a = ap.parse_args()
    flow = {'cands': collections.Counter(), 'events': collections.Counter(),
            'charge_class': collections.Counter(), 'gen_cand': collections.Counter(),
            'gen_cand_veto': collections.Counter(), 'gen_cand_no_truth': collections.Counter(), 'tree_gen_sig': collections.Counter(),
            'rows': 0, 'inputs': a.inputs, 'veto_dp': S.VETO_DP, 'veto_lc': S.VETO_LC}
    tmp = a.out + '.tmp'
    with uproot.recreate(tmp, compression=uproot.ZSTD(5)) as fout:
        for p in a.inputs:
            print('>>> skimming', p, flush=True)
            skim_file(p, fout, a.mc, flow, a.no_truth)
    os.replace(tmp, a.out)
    with open(a.cutflow, 'w') as fj:
        json.dump(flow, fj, indent=1)
    print('>>> rows written', flow['rows'], dict(flow['events']))


if __name__ == '__main__':
    main()
