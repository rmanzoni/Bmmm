#!/usr/bin/env python3
'''
Sign-flip weights for the combinatorial template (AN-24-173 v4 Sec. 6): the
mu-pi wrong-sign data (charge_class 1) are reweighted to look like the
right-sign combinatorial (charge_class 0) with a binary classifier trained on
the m(KKpi) SIDEBANDS of data, where there is (almost) no Ds:

    p(x) = P(right sign | x),   w(x) = p / (1 - p)   for every wrong-sign candidate

x = the selection BDT inputs (bdt.FEATURES) + m(KKpi mu), so the weighted
wrong-sign sample follows the right-sign one in exactly the variables the
selection BDT cuts on. The weights are extrapolated from the sidebands to the
Ds window (assumption: the comb. kinematics do not depend on m(KKpi) inside
+-60 MeV; tested by the sideband closure below, not in the window itself).

Sidebands: 35 < |m(KKpi) - m(Ds)| < 60 MeV. No D+ veto. The Ds tails in the
right-sign sidebands are NOT subtracted (MC signal + Hb: ~1-2% of the
right-sign sidebands before any BDT cut); v3i (4 Dec 2026): --sub-mc adds them
to the RS class with negative stack weights (see mc_subtraction).

k-folding as bdt.py: fold = event % K; every candidate is weighted by the
model that did not see its event.

    python3 signflip.py prepare --skims <v> --work <dir>
    python3 signflip.py submit  --work <dir>              # K trainings on SLURM
    python3 signflip.py train   --work <dir> --fold i
    python3 signflip.py closure --work <dir> --skims <v_bdt>   # RS vs WS / WS*w, sidebands, before/after BDT cuts

v3 (23 Nov 2026, studies/dsframe_corr_20261123): v2 did not describe the right-sign comb. in the Ds-frame angles
(+-15% in the sidebands). Options: --share adds dsframe.SHARE (Ds-frame angles cos theta*_pi, psi, cos theta_K
and the lab sharing pT(pi)/pT(Ds), pT(K_ss)/pT(Ds), E(K_ss)/E(KK), m(K_os pi), m(K_os, K_ss->pi)) computed from
the track momenta; --veto-dp trains with the D+ veto (as the stacks), --veto-lc with the Lambda_c veto; --sb low|high trains on one sideband only
(transfer test: closure --sb-eval on the other). The feature list is read from <work>/prepare.json, so v2 works
unchanged.

In the plot config: weight_factor(work) -> cmsplot WeightFactor.
'''

import os
import sys
import json
import argparse
import subprocess
import numpy as np

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import bdt as B                                          # noqa: E402

K = 5
M_DS = 1.96835
FEATURES = list(B.FEATURES) + ['mass']
# derived (v3h, 3 Dec 2026): D+ -> K pi pi and Lc -> p K pi reflection masses of the same-charge kaon (the veto variables)
REFL_SC = {'refl_sc_as_pi': ['k1_charge', 'pi_charge', 'refl_k1_as_pi', 'refl_k2_as_pi'],
           'refl_sc_as_p': ['k1_charge', 'pi_charge', 'refl_k1_as_p', 'refl_k2_as_p']}
MAX_PER_CLASS = 2000000
MAX_MC = 1000000                 # v3i: per MC sample in the subtraction
W_MAX = 20.
PARAMS = {'objective': 'binary:logistic', 'eval_metric': 'logloss', 'eta': 0.05,
          'tree_method': 'hist', 'max_depth': 6, 'min_child_weight': 200, 'subsample': 0.8,
          'colsample_bytree': 0.8, 'lambda': 5.0, 'max_bin': 256}
NUM_ROUNDS, EARLY_STOP, VAL_FRACTION = 3000, 50, 0.1


def sideband(a, which='both'):
    '''both/low/high: 35 < |m(KKpi) - m(Ds)| < 60 MeV. Otherwise a list of signed
    m(KKpi) - m(Ds) intervals in MeV, e.g. "-180:-120,-80:-60,60:180" (3 Dec 2026).'''
    d = a['kkpi_mass'] - M_DS
    if ':' in which:
        m = np.zeros(len(d), bool)
        for iv in which.split(','):
            lo, hi = (float(x) * 1e-3 for x in iv.split(':'))
            m |= (d > lo) & (d < hi)
        return m
    m = (np.abs(d) > 0.035) & (np.abs(d) < 0.060)
    return m & (d < 0) if which == 'low' else m & (d > 0) if which == 'high' else m


def _share():
    import dsframe
    return dsframe


def raw_inputs(features):
    '''skim columns needed to build the features'''
    F = _share()
    out = [f for f in features if f not in F.SHARE and f not in REFL_SC]
    if any(f in F.SHARE for f in features):
        out += list(F.RECO_IN)
    for f in features:
        if f in REFL_SC:
            out += REFL_SC[f]
    return list(dict.fromkeys(out))


def add_derived(arr, features):
    F = _share()
    if any(f in F.SHARE for f in features) and not all(f in arr for f in features):
        arr = dict(arr)
        arr.update(F.share(arr))
    for f in features:                             # v3h: reflection masses of the kaon with the pion's charge
        if f in REFL_SC and f not in arr:
            arr = dict(arr)
            k1 = arr['k1_charge'] == arr['pi_charge']
            arr[f] = np.where(k1, arr[REFL_SC[f][2]], arr[REFL_SC[f][3]])
    return arr


def _read_one(args):
    import uproot
    f, cols, veto, which, keep, bmax, vlc = args[:7]
    gen = args[7] if len(args) > 7 else None       # v3i: MC file, keep RS candidates with gen_cand in [lo, hi]
    with uproot.open(f) as fi:
        if 'tree' not in fi:
            return None
        a = fi['tree'].arrays(cols + (['gen_cand'] if gen else []), library='np')
    m = sideband(a, which) & (a['charge_class'] <= 1)
    if gen:
        m &= (a['charge_class'] == 0) & (a['gen_cand'] >= gen[0]) & (a['gen_cand'] <= gen[1])
    if veto:
        m &= a['pass_veto_dp'] > 0
    if vlc:                                        # Lambda_c reflection veto (2 Dec 2026)
        m &= a['pass_veto_lc'] > 0
    if bmax < 1:                                   # v3d: train in the selected region only (skim bdt_score5 < bmax)
        m &= a['bdt_score5'] < bmax
    n = {'RS': int((m & (a['charge_class'] == 0)).sum()), 'WS': int((m & (a['charge_class'] == 1)).sum())}
    if keep < 1 and not gen:                       # random subsample (memory); full counts are returned for the prior
        m &= np.random.default_rng(__import__("zlib").crc32(f.encode())).random(len(m)) < keep
    o = {k: v[m] for k, v in a.items()}
    o['_n'] = n
    return o


def prepare(a):
    from skimio import skim_files
    from multiprocessing import Pool
    rng = np.random.default_rng(777)
    feats = FEATURES + (list(_share().SHARE) if a.share else []) + list(a.extra)
    cols = list(dict.fromkeys(raw_inputs(feats) + ['event', 'kkpi_mass', 'charge_class', 'pass_veto_dp', 'pass_veto_lc', 'bdt_score5']))
    with Pool(a.nproc) as p:
        parts = [x for x in p.imap(_read_one, [(f, cols, a.veto_dp, a.sb, a.keep, a.bdt_max, a.veto_lc) for f in skim_files(a.skims, 'data')],
                                    chunksize=4) if x is not None]
    full = {c: sum(x['_n'][c] for x in parts) for c in ('RS', 'WS')}
    d = {k: np.concatenate([x[k] for x in parts]) for k in cols}
    d = add_derived(d, feats)
    y_all = (d['charge_class'] == 0).astype(np.int8)          # 1 = right sign
    X, y, ev, sw, counts = [], [], [], [], {}
    for c in (0, 1):
        m = np.flatnonzero(y_all == c)
        counts['RS' if c else 'WS'] = full['RS' if c else 'WS']
        if len(m) > MAX_PER_CLASS:
            m = rng.choice(m, MAX_PER_CLASS, replace=False)
        X.append(np.stack([d[f][m] for f in feats], 1).astype(np.float32))
        y.append(np.full(len(m), c, np.int8))
        ev.append(d['event'][m].astype(np.int64))
        sw.append(np.ones(len(m), np.float32))
    n_rs_used = len(y[1])
    mc = {}
    if a.sub_mc:                                   # v3i: RS target = RS data - signal-like MC (negative weights)
        Xm, evm, wm, mc = mc_subtraction(a, feats, cols, n_rs_used / max(full['RS'], 1))
        X.append(Xm); y.append(np.ones(len(wm), np.int8)); ev.append(evm); sw.append(-wm.astype(np.float32))
    X, y, ev, sw = np.concatenate(X), np.concatenate(y), np.concatenate(ev), np.concatenate(sw)
    os.makedirs(a.work, exist_ok=True)
    np.savez(os.path.join(a.work, 'train.npz'), X=X, y=y, ev=ev, w=sw)
    # prior: the classifier sees n_RS : n_WS (after the caps); w is rescaled so
    # that sum(w) over the wrong-sign sidebands = N_RS(sidebands) (full counts).
    # v3i: RS counts net of the subtracted MC (sum of the MC weights, full and as used)
    used = {'RS': float(sw[y == 1].sum()), 'WS': int((y == 0).sum())}
    if mc:
        counts = dict(counts, RS=counts['RS'] - mc['sum_w_full'])
    json.dump({'counts_sidebands': counts, 'used': used, 'mc_subtraction': mc,
               'features': feats, 'params': PARAMS, 'K': K, 'skims': os.path.abspath(a.skims),
               'veto_dp': bool(a.veto_dp), 'sb': a.sb, 'bdt_max': a.bdt_max, 'veto_lc': bool(a.veto_lc)},
              open(os.path.join(a.work, 'prepare.json'), 'w'), indent=1)
    print(counts, used, mc)


def mc_subtraction(a, feats, cols, frac):
    '''v3i (4 Dec 2026): the RS sidebands contain signal-like decays (signal + Hb MC: 2.8% at BDT5 < 0.1, 8.2% at < 0.01);
    a template trained on all RS learns them and the stack adds the MC again (double counting, s_comb ~ 1 - f_MC).
    Returns the MC candidates in the same training selection with their STACK weight (samples_rds.py): s_mc (x lambda_Hb for
    Hb) x the MC weight factors (--mc-dalitz, --mc-bkin, --mc-npvw), times frac = used/full RS (RS subsampling).'''
    from skimio import skim_files
    from multiprocessing import Pool
    norm = json.load(open(a.sub_mc))
    wfs = []
    if a.mc_dalitz:
        import dalitz_weight as DW
        wfs.append(DW.weight_factor(a.mc_dalitz))
    if a.mc_bkin:
        import bkin_weight as BK
        wfs.append(BK.weight_factor(a.mc_bkin))
    if a.mc_npvw:
        import npv_weight as NW
        wfs.append(NW.weight_factor(a.mc_npvw))
    wcols = [c for wf in wfs for c in wf.inputs]
    allc = list(dict.fromkeys(cols + wcols))
    Xs, evs, ws, info = [], [], [], {'norm': os.path.abspath(a.sub_mc), 'dalitz': a.mc_dalitz, 'bkin': a.mc_bkin,
                                     'npvw': a.mc_npvw, 'frac_rs_used': frac}
    for sample, gen, scale in (('signal', (0, 3), norm['s_mc']), ('hb', (10, 15), norm['s_mc'] * (norm.get('lambda_hb') or 1.))):
        with Pool(a.nproc) as p:
            parts = [x for x in p.imap(_read_one, [(f, allc, a.veto_dp, a.sb, 1., a.bdt_max, a.veto_lc, gen)
                                                   for f in skim_files(a.skims, sample)], chunksize=2) if x is not None]
        dd = {k: np.concatenate([x[k] for x in parts]) for k in allc}
        w = np.full(len(dd['event']), scale)
        for wf in wfs:
            f = np.asarray(wf.nominal(dd), np.float64)
            assert np.all(np.isfinite(f)), 'non-finite MC weight factor'
            w = w * f
        info[sample] = {'n': int(len(w)), 'sum_w_full': float(w.sum())}
        if len(w) > MAX_MC:                        # random subsample, weights rescaled (sum preserved on average)
            k = np.random.default_rng(778).choice(len(w), MAX_MC, replace=False)
            dd = {c: v[k] for c, v in dd.items()}
            w = w[k] * (info[sample]['n'] / MAX_MC)
        dd = add_derived(dd, feats)
        Xs.append(np.stack([dd[f] for f in feats], 1).astype(np.float32))
        evs.append(dd['event'].astype(np.int64))
        ws.append(w * frac)
        info[sample]['n_used'] = int(len(w))
        print('MC subtraction %s: %s' % (sample, info[sample]), flush=True)
    info['sum_w_full'] = sum(info[s]['sum_w_full'] for s in ('signal', 'hb'))
    return np.concatenate(Xs), np.concatenate(evs), np.concatenate(ws), info


def train(a):
    import xgboost as xgb
    z = np.load(os.path.join(a.work, 'train.npz'))
    feats = features(a.work)
    idx = np.flatnonzero((z['ev'] % K) != a.fold)
    rng = np.random.default_rng(2000 + a.fold)
    va = rng.random(len(idx)) < VAL_FRACTION
    tr, vl = idx[~va], idx[va]
    sw = z['w'] if 'w' in z.files else np.ones(len(z['y']), np.float32)   # v3i: negative-weight MC in the RS class
    hist = {}
    if (sw >= 0).all():
        dtr = xgb.DMatrix(z['X'][tr], z['y'][tr], weight=sw[tr], feature_names=feats)
        dvl = xgb.DMatrix(z['X'][vl], z['y'][vl], weight=sw[vl], feature_names=feats)
        bst = xgb.train(dict(PARAMS, nthread=a.nthread, seed=a.fold), dtr, NUM_ROUNDS,
                        evals=[(dtr, 'train'), (dvl, 'val')], early_stopping_rounds=EARLY_STOP,
                        evals_result=hist, verbose_eval=100)
    else:
        # xgboost 1.7 refuses negative DMatrix weights: weighted logistic loss as a custom objective (grad w(p-y), hess
        # w p(1-p)); the objective stays binary:logistic for the prediction transform, so weights() is unchanged.
        # Early stopping on the weighted logloss (custom metric; the rows are told apart by their margin array length).
        W = {len(tr): (sw[tr], z['y'][tr]), len(vl): (sw[vl], z['y'][vl])}
        assert len(tr) != len(vl)
        sig = lambda m: 1. / (1. + np.exp(-np.clip(m, -30, 30)))

        def obj(margin, d):
            w, y = W[len(margin)]
            p = sig(margin)
            return w * (p - y), w * p * (1 - p)

        def wlogloss(pred, d):
            w, y = W[len(pred)]
            p = pred if (pred.min() >= 0 and pred.max() <= 1) else sig(pred)
            p = np.clip(p, 1e-7, 1 - 1e-7)
            return 'wlogloss', float(-np.sum(w * (y * np.log(p) + (1 - y) * np.log(1 - p))) / np.sum(w))
        dtr = xgb.DMatrix(z['X'][tr], z['y'][tr], feature_names=feats)
        dvl = xgb.DMatrix(z['X'][vl], z['y'][vl], feature_names=feats)
        bst = xgb.train(dict(PARAMS, nthread=a.nthread, seed=a.fold, disable_default_eval_metric=1), dtr, NUM_ROUNDS,
                        evals=[(dtr, 'train'), (dvl, 'val')], obj=obj, custom_metric=wlogloss,
                        early_stopping_rounds=EARLY_STOP, evals_result=hist, verbose_eval=100)
        hist = {k: {'logloss': v['wlogloss']} for k, v in hist.items()}
    bst.save_model(os.path.join(a.work, 'model_%d.json' % a.fold))
    json.dump({'best_iteration': int(bst.best_iteration), 'train': hist['train']['logloss'],
               'val': hist['val']['logloss']}, open(os.path.join(a.work, 'history_%d.json' % a.fold), 'w'))
    print('fold %d: best iteration %d' % (a.fold, bst.best_iteration))


JOB = '''#!/bin/bash
#SBATCH --job-name=rdssf
#SBATCH --partition=standard
#SBATCH --account=t3
#SBATCH --time=600
#SBATCH --mem=16000
#SBATCH --cpus-per-task=8
#SBATCH --array=0-{kmax}
#SBATCH --output={work}/log/fold_%a.log
export PYTHONNOUSERSITE=1
source /cvmfs/cms.cern.ch/cmsset_default.sh
cd /work/manzoni/rds/CMSSW_16_0_8/src && eval `scramv1 runtime -sh` && cd - >/dev/null
python3 -u {code}/signflip.py train --work {work} --fold $SLURM_ARRAY_TASK_ID --nthread 8
'''


def submit(a):
    import shutil
    code = os.path.join(a.work, 'code')
    os.makedirs(code, exist_ok=True)
    os.makedirs(os.path.join(a.work, 'log'), exist_ok=True)
    for f in ('signflip.py', 'bdt.py', 'skimio.py', 'dsframe.py'):
        shutil.copy(os.path.join(os.path.dirname(os.path.abspath(__file__)), f), code)
    path = os.path.join(a.work, 'train_job.sh')
    open(path, 'w').write(JOB.format(kmax=K - 1, work=os.path.abspath(a.work), code=code))
    print(subprocess.check_output(['sbatch', path], text=True).strip())


# ---------------------------------------------------------------------------- weights
_MODELS = {}


def is_pnn(work):
    '''parametric-NN template (plots_rds/pnn/pnn.py output dir) instead of XGBoost'''
    return os.path.exists(os.path.join(work, 'pre_0.json'))


def features(work):
    if is_pnn(work):
        return json.load(open(os.path.join(work, 'pre_0.json')))['features']
    return json.load(open(os.path.join(work, 'prepare.json'))).get('features', FEATURES)


def models(work):
    if work not in _MODELS:
        import xgboost as xgb
        out = []
        for i in range(K):
            b = xgb.Booster()
            b.load_model(os.path.join(work, 'model_%d.json' % i))
            b.set_param({'nthread': 4})
            out.append(b)
        info = json.load(open(os.path.join(work, 'prepare.json')))
        # undo the class ratio the classifier was trained with, then normalise to the
        # full sideband counts: w = p/(1-p) * (used_WS/used_RS) * (N_RS/N_WS)
        prior = (info['used']['WS'] / info['used']['RS']) * \
                (info['counts_sidebands']['RS'] / info['counts_sidebands']['WS'])
        _MODELS[work] = (out, prior)
    return _MODELS[work]


def weights(work, X, ev):
    import xgboost as xgb
    bsts, prior = models(work)
    p = np.zeros(len(X))
    fold = ev % K
    for i, b in enumerate(bsts):
        m = fold == i
        if m.any():
            p[m] = b.predict(xgb.DMatrix(X[m], feature_names=features(work)),
                             iteration_range=(0, b.best_iteration + 1))
    p = np.clip(p, 1e-6, 1 - 1e-6)
    return np.minimum(p / (1 - p) * prior, W_MAX)


def weights_from_arrays(work, arr):
    feats = features(work)
    arr = add_derived(arr, feats)
    X = np.stack([np.asarray(arr[f], np.float32) for f in feats], 1)
    if is_pnn(work):
        sys.path.insert(0, '/work/manzoni/rds/plots_rds/pnn')
        import pnn
        return pnn.weights_X(work, X, np.asarray(arr['event']).astype(np.int64))
    return weights(work, X, np.asarray(arr['event']).astype(np.int64))


def weight_factor(work):
    '''cmsplot WeightFactor for the wrong-sign comb. sample.'''
    from cmsplot.core import WeightFactor
    return WeightFactor(inputs=tuple(raw_inputs(features(work))) + ('event',),
                        nominal=lambda arr: weights_from_arrays(work, arr))


# ---------------------------------------------------------------------------- closure
CLOSURE_VARS = {'free_xyz_bs_q2': (24, 0, 12), 'free_xyz_bs_m_miss2': (30, -2, 10),
                'free_xyz_bs_e_star_mu': (30, 0, 3), 'mass': (30, 2, 8), 'mu_pt': (30, 7, 25),
                'free_bs_prob': (25, 0, 1), 'b_reliso_clean_03': (30, 0, 3), 'kk_mass': (40, 1.0, 1.04),
                'bdt_score5': (25, 0, 1)}


def closure(a):
    import matplotlib
    matplotlib.use('Agg')
    import matplotlib.pyplot as plt
    from skimio import skim_files
    F = _share()
    cv = dict(CLOSURE_VARS, ds_rf_cos_pi=(20, -1, 1), ds_rf_psi=(18, -np.pi, np.pi), ds_rf_cos_k=(20, -1, 1),
              ptfrac_pi=(25, 0, 1), efrac_kss_kk=(25, 0, 1), m_kos_pi=(35, 0.95, 1.65))
    info = json.load(open(os.path.join(a.work, 'prepare.json')))
    cols = sorted(set(raw_inputs(features(a.work)) + list(F.RECO_IN) + [v for v in CLOSURE_VARS if v not in F.SHARE]
                      + ['event', 'kkpi_mass', 'charge_class', 'pass_veto_dp', 'pass_veto_lc']))
    files = skim_files(a.skims, 'data')
    if a.nfiles:
        files = files[:a.nfiles]
    veto = info.get('veto_dp', False) or a.veto_dp
    vlc = info.get('veto_lc', False) or a.veto_lc
    d = B.read_skims(files, cols, lambda x: (np.abs(x['kkpi_mass'] - M_DS) < 0.06) & (x['charge_class'] <= 1)
                     & ((x['pass_veto_dp'] > 0) if veto else True) & ((x['pass_veto_lc'] > 0) if vlc else True))
    d.update(F.share(d))
    ws = d['charge_class'] == 1
    w = np.ones(len(ws))
    w[ws] = weights_from_arrays(a.work, {k: v[ws] for k, v in d.items()})
    sb = sideband(d, a.sb_eval)
    od = a.out or os.path.join(a.work, 'closure' if a.sb_eval == 'both' else 'closure_sb%s' % a.sb_eval)
    os.makedirs(od, exist_ok=True)
    summary = {}
    for cutname, cut in (('nocut', np.ones(len(ws), bool)), ('bdt0.1', d['bdt_score5'] < 0.1),
                         ('bdt0.01', d['bdt_score5'] < 0.01)):
        fig, axs = plt.subplots(2, len(cv), figsize=(4.2 * len(cv), 7),
                                gridspec_kw={'height_ratios': [3, 1]}, sharex='col')
        s = {}
        for j, (v, (nb, lo, hi)) in enumerate(cv.items()):
            e = np.linspace(lo, hi, nb + 1)
            m_rs = sb & cut & ~ws
            m_ws = sb & cut & ws
            hr = np.histogram(np.clip(d[v][m_rs], lo, hi - 1e-9), e)[0].astype(float)
            hu = np.histogram(np.clip(d[v][m_ws], lo, hi - 1e-9), e)[0].astype(float)
            hw = np.histogram(np.clip(d[v][m_ws], lo, hi - 1e-9), e, weights=w[m_ws])[0]
            hw2 = np.histogram(np.clip(d[v][m_ws], lo, hi - 1e-9), e, weights=w[m_ws] ** 2)[0]
            nr = hr.sum()
            hu_n, hw_n = hu * nr / max(hu.sum(), 1), hw * nr / max(hw.sum(), 1e-9)
            c = 0.5 * (e[1:] + e[:-1])
            ax, rx = axs[0, j], axs[1, j]
            ax.errorbar(c, hr, np.sqrt(hr), fmt='k.', label='right sign')
            ax.step(c, hu_n, where='mid', color='gray', label='wrong sign')
            ax.step(c, hw_n, where='mid', color='C3', label='wrong sign x w')
            ax.set_title(v, fontsize=10)
            if j == 0:
                ax.legend(fontsize=8)
            ok = hr > 0
            rx.errorbar(c[ok], hu_n[ok] / hr[ok], fmt='.', color='gray')
            rx.errorbar(c[ok], hw_n[ok] / hr[ok], fmt='.', color='C3')
            rx.axhline(1, color='k', lw=0.8)
            rx.set_ylim(0.7, 1.3)
            rx.set_ylabel('WS / RS', fontsize=8)
            # chi2 shape (normalised)
            ew2 = hw2 * (nr / max(hw.sum(), 1e-9)) ** 2
            okc = (hr + ew2) > 0
            s[v] = {'chi2_unweighted': float(np.sum((hu_n - hr)[okc] ** 2 / (hr + hu_n * nr / max(hu.sum(), 1))[okc])),
                    'chi2_weighted': float(np.sum((hw_n - hr)[okc] ** 2 / (hr + ew2)[okc])), 'nbins': int(okc.sum())}
        s['_yields'] = {'RS_sb': float((sb & cut & ~ws).sum()), 'WS_sb': float((sb & cut & ws).sum()),
                        'WSw_sb': float(w[sb & cut & ws].sum())}
        summary[cutname] = s
        fig.suptitle('m(KK$\\pi$) sidebands (%s), %s (held-out folds)' % (a.sb_eval, cutname))
        fig.tight_layout()
        fig.savefig(os.path.join(od, 'closure_%s.png' % cutname), dpi=90)
        plt.close(fig)
    # weight distribution
    fig, ax = plt.subplots(figsize=(6, 4))
    ax.hist(w[ws], 100, (0, W_MAX), histtype='step')
    ax.set_yscale('log'); ax.set_xlabel('sign-flip weight (wrong sign)')
    fig.savefig(os.path.join(od, 'weights.png'), dpi=100)
    summary['weights'] = {'mean': float(w[ws].mean()), 'max': float(w[ws].max()),
                          'frac_at_cap': float(np.mean(w[ws] >= W_MAX))}
    json.dump(summary, open(os.path.join(od, 'closure.json'), 'w'), indent=1)
    print(json.dumps(summary, indent=1))


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('cmd', choices=['prepare', 'train', 'submit', 'closure'])
    ap.add_argument('--skims')
    ap.add_argument('--work', required=True)
    ap.add_argument('--fold', type=int)
    ap.add_argument('--nthread', type=int, default=8)
    ap.add_argument('--nfiles', type=int, default=0)
    ap.add_argument('--nproc', type=int, default=16)
    ap.add_argument('--keep', type=float, default=1., help='prepare: random fraction kept per file (full counts kept for the prior)')
    ap.add_argument('--out', default='', help='closure: output dir')
    ap.add_argument('--extra', nargs='*', default=[], help='prepare: extra skim columns as features (e.g. bdt_score5)')
    ap.add_argument('--share', action='store_true', help='v3: add dsframe.SHARE features')
    ap.add_argument('--veto-dp', action='store_true', help='train with the D+ veto')
    ap.add_argument('--veto-lc', action='store_true', help='train with the Lambda_c reflection veto (2 Dec 2026)')
    ap.add_argument('--sb', default='both', help="training sideband(s): both, low, high or signed MeV intervals '-180:-120,60:180'")
    ap.add_argument('--bdt-max', type=float, default=1., help='prepare: train only on sideband candidates with skim bdt_score5 < this (v3d)')
    ap.add_argument('--sub-mc', default='', help='v3i: norm json (s_mc, lambda_hb): subtract the signal + Hb MC from the RS target')
    ap.add_argument('--mc-dalitz', default='', help='v3i: Dalitz map json for the subtracted MC (as RDS_DALITZ)')
    ap.add_argument('--mc-bkin', default='', help='v3i: b-kinematics json for the subtracted MC (as RDS_BKIN)')
    ap.add_argument('--mc-npvw', default='', help='v3i: nPV weight json for the subtracted MC (as RDS_NPVW)')
    ap.add_argument('--sb-eval', default='both', help='closure sideband(s), same syntax as --sb')
    a = ap.parse_args()
    {'prepare': prepare, 'train': train, 'submit': submit, 'closure': closure}[a.cmd](a)


if __name__ == '__main__':
    main()
