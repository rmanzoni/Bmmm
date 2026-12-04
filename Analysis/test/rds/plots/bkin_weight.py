'''B-hadron kinematics weight for the MC (signal, Hb): data/MC weight in the
generator-level b-hadron pT, measured with Bs -> J/psi phi in the 2018 B-parking
data (studies/bs_kin_20261122: fit.py -> bkin_weight_1d_*.json).
Enabled in samples_rds.py with RDS_BKIN=<json> (RDS_BKIN_MODE=smooth|binned,
default: the json's 'nominal'); norm_fit.py --bkin <json>.

Input: gen_bs_pt, the generated Bs of the Bs -> Ds(*) mu/tau nu decay. It is
filled for the signal and for the Bs -> Ds mu nu components of the Hb sample
(gen_cand 0-3), NOT for the Hb backgrounds (gen_cand 10-15: the ntuple stores no
b-hadron kinematics for them) -> w = 1 there, and wherever gen_bs_pt is missing.
smooth: w = a + b pT + c log pT with pT clamped to the measured range;
binned: the bin of pT, edge bins outside.'''
import os
import json
import numpy as np

GEN_IN = ('gen_bs_pt',)


def load(js, mode=None):
    d = json.load(open(js))
    d['_mode'] = mode or os.environ.get('RDS_BKIN_MODE', '') or d.get('nominal', 'smooth')
    return d


def weights(a, d):
    pt = np.asarray(a['gen_bs_pt'], np.float64)
    ok = np.isfinite(pt) & (pt > 0)
    if d['_mode'] == 'smooth':
        lo, hi = d['smooth']['pt_clamp']
        x = np.clip(np.where(ok, pt, lo), lo, hi)
        p = d['smooth']['par']
        w = p[0] + p[1] * x + p[2] * np.log(x)
    else:
        e, ww = np.asarray(d['binned']['pt_edges']), np.asarray(d['binned']['w'])
        i = np.clip(np.digitize(np.where(ok, pt, e[0]), e) - 1, 0, len(ww) - 1)
        w = ww[i]
    return np.where(ok, w, 1.)


def weight_factor(js):
    from cmsplot.core import WeightFactor
    d = load(js)
    return WeightFactor(inputs=GEN_IN, nominal=lambda a: weights(a, d))
