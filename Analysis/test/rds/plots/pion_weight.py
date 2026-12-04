'''Pion momentum-sharing correction for the MC (signal, Hb): binned weight in
f = pT(pi) / pT(K1 + K2 + pi)  (lab, 3-track sum, reco momenta).
Derived from (data - comb) / MC in bdt_tight (studies/pion_corr_20261120/derive.py).
Enabled in samples_rds.py with RDS_PIW=<json>.'''
import json
import numpy as np

IN = ("k1_px", "k1_py", "k2_px", "k2_py", "pi_px", "pi_py")


def frac(a):
    px = [np.asarray(a["%s_px" % t], np.float64) for t in ("k1", "k2", "pi")]
    py = [np.asarray(a["%s_py" % t], np.float64) for t in ("k1", "k2", "pi")]
    tot = np.hypot(sum(px), sum(py))
    return np.hypot(px[2], py[2]) / np.where(tot > 0, tot, 1.)


def load(js):
    d = json.load(open(js))
    return np.asarray(d["edges"]), np.asarray(d["w"])


def weights(a, edges, w):
    i = np.clip(np.digitize(frac(a), edges) - 1, 0, len(w) - 1)
    return w[i]


def weight_factor(js):
    from cmsplot.core import WeightFactor
    e, w = load(js)
    return WeightFactor(inputs=IN, nominal=lambda a: weights(a, e, w))
