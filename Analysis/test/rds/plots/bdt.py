#!/usr/bin/env python3
'''
R(Ds) selection BDT, AN-24-173 v4 Sec. 7: XGBoost multiclassifier, 6 classes

    0 Ds tau nu   (signal MC, gen_cand 2)      3 Ds* mu nu  (signal MC, gen_cand 1)
    1 Ds* tau nu  (signal MC, gen_cand 3)      4 Hb         (Hb MC, gen_cand 10-15)
    2 Ds mu nu    (signal MC, gen_cand 0)      5 comb.+fakes (data, mu-pi wrong sign)

Inputs and classifier from OUR input-set study (compare_fits/study_hypinfo.py,
hypinfo_full, Nov 2026), not the AN list: the 'ctx xyz' set, i.e. the xyz_bs
hypothesis observables + context (topology, photon quality, common
observables). coll and math add nothing on top of the context (<1%,
-0.7+-0.3% on sigma R(Ds)) and are left out. The invariant masses
(m(KKpi), m(KKpimu), m(KK)) and the Delta R's of the study's common set are
left out (m(KKpi) is the normalisation fit variable; the rest by request). Classifier:
XGBoost (preferred, 04 Nov 2026) with the equivalent of the study's 'long'
setting (eta 0.05, leaf-wise trees of <= 31 leaves, trained to convergence:
early stop after 100 rounds without gain on a 10% validation split).
Class-balancing weights N_tot / N_class, at most 3M candidates per class (1M in v1),
|m(KKpi) - m(Ds)| < 60 MeV; no D+ reflection veto (dropped 5 Nov 2026 until
the reflection question is understood; prepare --veto applies it).

k-folding: fold f = event % K. Model i trains on the folds other than i
(early stopping on a random 10% of them) and scores fold i.
Every candidate (data right sign included) is scored by the model of its
fold, so no candidate is scored by a model that saw its event.

    python3 bdt.py prepare --skims <v> --work <dir>              # training arrays (npz)
    python3 bdt.py train   --work <dir> --fold i [--nthread 8]   # one model
    python3 bdt.py submit  --work <dir>                          # the K trainings on SLURM
    python3 bdt.py perf    --work <dir>                          # ROC, KS, scores, importance
    python3 bdt.py score   --work <dir> --inp skim.root --out scored.root   # add bdt_score0-5
    python3 bdt.py score-all --work <dir> --skims <v> --out-version <v>_bdt [--jobs 8]
        # every DONE skim of every sample -> /pnfs skims <out-version>, bookkeeping
        # (DONE markers) in <skims base>/<out-version>/<sample>/ so skim_files() finds them
'''

import os
import sys
import json
import argparse
import subprocess
import numpy as np

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))

K = 5
M_DS = 1.96835
CLASSES = ['Ds tau nu', 'Ds* tau nu', 'Ds mu nu', 'Ds* mu nu', 'Hb', 'Comb. + fakes']
SIG_CODE_TO_CLASS = {2: 0, 3: 1, 0: 2, 1: 3}
MAX_PER_CLASS = 3000000

XYZ_OBS = ('q2', 'm_miss2', 'pt_miss', 'e_star_mu', 'e_hash_mu',
           'cos_theta_phi_ds', 'cos_theta_mu_w', 'chi', 'pt')            # cfanalysis.BDT_HYP_OBS
TOPO = ('mu_doca_ds_sig', 'mu_doca_ds', 'mu_poca_along_ds', 'mu_ip3d_bs_pv_sig',
        'mu_dist_to_bs_dir', 'bs_prob', 'bs_lxyz_sig', 'ds_lxyz_bs_sig', 'mcorr',
        'p_perp', 'cos_theta_k_pi',                                       # cfanalysis.TOPO_NOGAMMA
        'gamma_pt', 'gamma_dm', 'gamma_e_coll_over_pt')                   # cfanalysis.TOPO_GAMMA
# cfio.COMMON_OBS without the masses (kkpi_mass, mass, kk_mass) and the Delta R's
# (dr_ds_mu, dr_kk, dr_phi_pi): removed on request, 04 Nov 2026
COMMON = ('mu_pt', 'mu_eta', 'pi_pt', 'k1_pt', 'k2_pt',
          'mu_bs_dxy_sig', 'mu_dxy_sig', 'mu_reliso_clean_03', 'b_reliso_clean_03')
FEATURES = (['free_xyz_bs_%s' % q for q in XYZ_OBS] + ['free_%s' % q for q in TOPO] + list(COMMON))
AUX = ['event', 'kkpi_mass', 'charge_class', 'pass_veto_dp']

PARAMS = {'objective': 'multi:softprob', 'num_class': 6, 'eval_metric': 'mlogloss',
          'eta': 0.05, 'tree_method': 'hist', 'grow_policy': 'lossguide', 'max_leaves': 31,
          'max_depth': 0, 'max_bin': 256,                    # ~ study_hypinfo 'long'
          # v2 (6 Nov 2026): regularised, v1 overtrained (train/val mlogloss 0.956/1.044)
          'min_child_weight': 100, 'subsample': 0.8, 'colsample_bytree': 0.8,
          'lambda': 5., 'alpha': 1., 'gamma': 0.5}
NUM_ROUNDS, EARLY_STOP, VAL_FRACTION = 3000, 100, 0.1


def read_skims(files, cols, sel=None):
    import uproot
    out = {c: [] for c in cols}
    for f in files:
        with uproot.open(f) as fi:
            if 'tree' not in fi:
                continue
            a = fi['tree'].arrays(cols, library='np')
        m = sel(a) if sel else slice(None)
        for c in cols:
            out[c].append(a[c][m])
    return {c: np.concatenate(v) for c, v in out.items()}


VETO = False


def base_sel(a):
    m = np.abs(a['kkpi_mass'] - M_DS) < 0.06
    if VETO:
        m &= a['pass_veto_dp'] > 0
    return m


def prepare(a):
    global VETO
    VETO = a.veto
    from skimio import skim_files
    rng = np.random.default_rng(12345)
    X, y, ev = [], [], []
    cols = FEATURES + AUX
    s = read_skims(skim_files(a.skims, 'signal'), cols + ['gen_cand'],
                   lambda d: base_sel(d) & (d['charge_class'] == 0) & np.isin(d['gen_cand'], (0, 1, 2, 3)))
    h = read_skims(skim_files(a.skims, 'hb'), cols + ['gen_cand'],
                   lambda d: base_sel(d) & (d['charge_class'] == 0) & (d['gen_cand'] >= 10) & (d['gen_cand'] <= 15))
    d = read_skims(skim_files(a.skims, 'data'), cols, lambda d: base_sel(d) & (d['charge_class'] == 1))
    parts = [(s, np.vectorize(SIG_CODE_TO_CLASS.get)(s['gen_cand'].astype(int)) if len(s['event']) else np.zeros(0)),
             (h, np.full(len(h['event']), 4)), (d, np.full(len(d['event']), 5))]
    counts = {}
    for arr, cls in parts:
        for c in range(6):
            m = np.flatnonzero(cls == c)
            if len(m) == 0:
                continue
            if len(m) > MAX_PER_CLASS:
                m = rng.choice(m, MAX_PER_CLASS, replace=False)
            X.append(np.stack([arr[f][m] for f in FEATURES], 1).astype(np.float32))
            y.append(np.full(len(m), c, np.int8))
            ev.append(arr['event'][m].astype(np.int64))
            counts[CLASSES[c]] = int(len(m))
    X, y, ev = np.concatenate(X), np.concatenate(y), np.concatenate(ev)
    n = np.bincount(y, minlength=6).astype(float)
    w = (n.sum() / np.where(n > 0, n, 1))[y]
    os.makedirs(a.work, exist_ok=True)
    np.savez(os.path.join(a.work, 'train.npz'), X=X, y=y, w=w, ev=ev)
    json.dump({'counts': counts, 'features': FEATURES, 'params': PARAMS, 'K': K, 'skims': os.path.abspath(a.skims),
               'veto_dp': VETO},
              open(os.path.join(a.work, 'prepare.json'), 'w'), indent=1)
    print(counts)


def train(a):
    import xgboost as xgb
    z = np.load(os.path.join(a.work, 'train.npz'))
    idx = np.flatnonzero((z['ev'] % K) != a.fold)
    rng = np.random.default_rng(1000 + a.fold)
    va = rng.random(len(idx)) < VAL_FRACTION
    tr, vl = idx[~va], idx[va]
    dtr = xgb.DMatrix(z['X'][tr], z['y'][tr], weight=z['w'][tr], feature_names=FEATURES)
    dvl = xgb.DMatrix(z['X'][vl], z['y'][vl], weight=z['w'][vl], feature_names=FEATURES)
    hist = {}
    bst = xgb.train(dict(PARAMS, nthread=a.nthread, seed=a.fold), dtr, NUM_ROUNDS,
                    evals=[(dtr, 'train'), (dvl, 'val')], early_stopping_rounds=EARLY_STOP,
                    evals_result=hist, verbose_eval=100)
    bst.save_model(os.path.join(a.work, 'model_%d.json' % a.fold))
    json.dump({'best_iteration': int(bst.best_iteration), 'train': hist['train']['mlogloss'],
               'val': hist['val']['mlogloss']}, open(os.path.join(a.work, 'history_%d.json' % a.fold), 'w'))
    print('fold %d: best iteration %d' % (a.fold, bst.best_iteration))


JOB = '''#!/bin/bash
#SBATCH --job-name=rdsbdt
#SBATCH --partition=standard
#SBATCH --account=t3
#SBATCH --time=720
#SBATCH --mem=16000
#SBATCH --cpus-per-task=8
#SBATCH --array=0-{kmax}
#SBATCH --output={work}/log/fold_%a.log
export PYTHONNOUSERSITE=1
source /cvmfs/cms.cern.ch/cmsset_default.sh
cd /work/manzoni/rds/CMSSW_16_0_8/src && eval `scramv1 runtime -sh` && cd - >/dev/null
python3 -u {code}/bdt.py train --work {work} --fold $SLURM_ARRAY_TASK_ID --nthread 8
'''


def submit(a):
    import shutil
    code = os.path.join(a.work, 'code')
    os.makedirs(code, exist_ok=True)
    os.makedirs(os.path.join(a.work, 'log'), exist_ok=True)
    for f in ('bdt.py', 'skimio.py'):
        shutil.copy(os.path.join(os.path.dirname(os.path.abspath(__file__)), f), code)
    path = os.path.join(a.work, 'train_job.sh')
    open(path, 'w').write(JOB.format(kmax=K - 1, work=os.path.abspath(a.work), code=code))
    print(subprocess.check_output(['sbatch', path], text=True).strip())


def models(work):
    import xgboost as xgb
    out = []
    for i in range(K):
        b = xgb.Booster()
        b.load_model(os.path.join(work, 'model_%d.json' % i))
        out.append(b)
    return out


def _proba(bst, X):
    import xgboost as xgb
    return bst.predict(xgb.DMatrix(X, feature_names=FEATURES),
                       iteration_range=(0, bst.best_iteration + 1))


def predict(bsts, X, ev):
    s = np.zeros((len(X), 6), np.float32)
    fold = ev % K
    for i, b in enumerate(bsts):
        m = fold == i
        if m.any():
            s[m] = _proba(b, X[m])
    return s


def score(a):
    import uproot
    bsts = models(a.work)
    with uproot.open(a.inp) as f:
        t = f['tree']
        out = t.arrays(library='np')
    X = np.stack([out[f] for f in FEATURES], 1).astype(np.float32)
    s = predict(bsts, X, out['event'].astype(np.int64))
    for c in range(6):
        out['bdt_score%d' % c] = s[:, c]
    out['bdt_class'] = np.argmax(s, 1).astype(np.int8)
    with uproot.recreate(a.out, compression=uproot.ZSTD(5)) as fo:
        fo.mktree('tree', {k: v.dtype for k, v in out.items()})
        fo['tree'].extend(out)


def _score_one(args):
    work, inp, tmp, dest, done = args
    import shutil
    a = argparse.Namespace(work=work, inp=inp, out=tmp)
    score(a)
    r = subprocess.run(['xrdcp', '-f', '-s', tmp, XROOTD + dest])
    ok = r.returncode == 0 and os.path.getsize(dest) == os.path.getsize(tmp)
    os.remove(tmp)
    if ok:
        open(done, 'w').close()
    return inp, ok


XROOTD = 'root://t3dcachedb03.psi.ch:1094/'


def score_all(a):
    from multiprocessing import Pool
    from skimio import skim_files, pnfs_dir
    base = os.path.dirname(os.path.normpath(a.skims))
    vout = os.path.join(base, a.out_version)
    scr = '/scratch/%s/bdt_score_%s' % (os.environ.get('USER', 'u'), a.out_version)
    os.makedirs(scr, exist_ok=True)
    tasks = []
    for sample in (a.samples or ('signal', 'hb', 'data')):
        bk = os.path.join(vout, sample)
        os.makedirs(bk, exist_ok=True)
        pd = pnfs_dir(vout, sample)
        os.makedirs(pd, exist_ok=True)
        for f in skim_files(a.skims, sample):
            n = os.path.basename(f).split('_')[1].split('.')[0]
            done = os.path.join(bk, 'DONE_%s' % n)
            if os.path.exists(done):
                continue
            tasks.append((os.path.abspath(a.work), f, os.path.join(scr, '%s_%s.root' % (sample, n)),
                          os.path.join(pd, 'skim_%s.root' % n), done))
    json.dump({'from': os.path.abspath(a.skims), 'work': os.path.abspath(a.work)},
              open(os.path.join(vout, 'scored_from.json'), 'w'), indent=1)
    print('%d files to score' % len(tasks), flush=True)
    with Pool(a.jobs) as p:
        for i, (f, ok) in enumerate(p.imap_unordered(_score_one, tasks)):
            print('%d/%d %s %s' % (i + 1, len(tasks), 'ok' if ok else 'FAILED', f), flush=True)


def perf(a):
    import matplotlib
    matplotlib.use('Agg')
    import matplotlib.pyplot as plt
    import mplhep as hep
    from sklearn.metrics import roc_auc_score, roc_curve
    from scipy.stats import ks_2samp
    plt.style.use(hep.style.CMS)
    z = np.load(os.path.join(a.work, 'train.npz'))
    bsts = models(a.work)
    od = os.path.join(a.work, 'perf')
    os.makedirs(od, exist_ok=True)
    X, y, w, ev = z['X'], z['y'], z['w'], z['ev']
    s_test = predict(bsts, X, ev)                       # held-out scores
    # fold 0 model on its training folds, for the KS overtraining check
    fold = ev % K
    tr0 = fold != 0
    s_tr0 = _proba(bsts[0], X[tr0])
    s_te0 = s_test[fold == 0]
    lines = ['%-14s %8s %8s %8s' % ('class', 'AUC', 'KS p', 'n')]
    fig, ax = plt.subplots(figsize=(10, 10))
    for c in range(6):
        auc = roc_auc_score(y == c, s_test[:, c], sample_weight=w)
        fpr, tpr, _ = roc_curve(y == c, s_test[:, c], sample_weight=w)
        ax.plot(fpr, tpr, label='%s (AUC %.3f)' % (CLASSES[c], auc))
        ks = ks_2samp(s_tr0[y[tr0] == c, c], s_te0[y[fold == 0] == c, c]).pvalue
        lines.append('%-14s %8.4f %8.3f %8d' % (CLASSES[c], auc, ks, (y == c).sum()))
        f2, ax2 = plt.subplots(figsize=(10, 8))
        for c2 in range(6):
            ax2.hist(s_test[y == c2, c], 50, (0, 1), density=True, histtype='step', lw=2, label=CLASSES[c2])
        ax2.set_xlabel('score %d (%s)' % (c, CLASSES[c]))
        ax2.set_yscale('log')
        ax2.legend(fontsize=13)
        for ext in ('png', 'pdf'):
            f2.savefig(os.path.join(od, 'score%d.%s' % (c, ext)), bbox_inches='tight')
        plt.close(f2)
    ax.plot([0, 1], [0, 1], 'k--')
    ax.set_xlabel('False positive rate')
    ax.set_ylabel('True positive rate')
    ax.legend(fontsize=14)
    for ext in ('png', 'pdf'):
        fig.savefig(os.path.join(od, 'roc.%s' % ext), bbox_inches='tight')
    plt.close(fig)
    # confusion (argmax), losses, importance
    conf = np.zeros((6, 6))
    np.add.at(conf, (y, np.argmax(s_test, 1)), 1)
    conf /= conf.sum(1, keepdims=True)
    lines += ['', 'confusion (rows true, cols predicted, row-normalised)'] + \
             ['%-14s ' % CLASSES[i] + ' '.join('%6.3f' % v for v in conf[i]) for i in range(6)]
    fig, ax = plt.subplots(figsize=(10, 8))
    for i in range(K):
        h = json.load(open(os.path.join(a.work, 'history_%d.json' % i)))
        ax.plot(h['train'], color='C0', alpha=0.4)
        ax.plot(h['val'], color='C1', alpha=0.4)
    ax.set_xlabel('rounds')
    ax.set_ylabel('mlogloss (train blue, val orange)')
    for ext in ('png', 'pdf'):
        fig.savefig(os.path.join(od, 'loss.%s' % ext), bbox_inches='tight')
    plt.close(fig)
    imp = bsts[0].get_score(importance_type='gain')
    lines += ['', 'feature importance (total gain share, fold 0)']
    tot = sum(imp.values())
    lines += ['%-34s %7.4f' % (k, v / tot) for k, v in sorted(imp.items(), key=lambda kv: -kv[1])]
    open(os.path.join(od, 'perf.txt'), 'w').write('\n'.join(lines) + '\n')
    print('\n'.join(lines))


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('cmd', choices=['prepare', 'train', 'submit', 'perf', 'score', 'score-all'])
    ap.add_argument('--skims')
    ap.add_argument('--work', required=True)
    ap.add_argument('--fold', type=int)
    ap.add_argument('--nthread', type=int, default=8)
    ap.add_argument('--inp')
    ap.add_argument('--out')
    ap.add_argument('--out-version')
    ap.add_argument('--jobs', type=int, default=8)
    ap.add_argument('--samples', nargs='*', default=None, help='score-all: samples (default signal hb data)')
    ap.add_argument('--veto', action='store_true', help='apply the D+ reflection veto in prepare')
    a = ap.parse_args()
    {'prepare': prepare, 'train': train, 'submit': submit, 'perf': perf, 'score': score,
     'score-all': score_all}[a.cmd](a)


if __name__ == '__main__':
    main()
