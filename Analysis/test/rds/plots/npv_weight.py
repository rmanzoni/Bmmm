'''Number-of-primary-vertices weight for the MC (signal + Hb as a whole), derived from the
stacks themselves: in each nPV bin  w = (data - comb) / (sum of the MC contributions),
with the comb. template and all normalisations as in the stacks it is derived from
(plots_rds/npv_w/derive_npv.py -> npv_w_<region>.json). The comb. template is untouched.
Enabled in samples_rds.py with RDS_NPVW=<json> (a json per region; RDS_NPVW may contain
'{region}', replaced by RDS_REGION). Off by default.'''
import json
import numpy as np

IN = ('npv',)


def load(js):
    d = json.load(open(js))
    return np.asarray(d['edges'], float), np.asarray(d['w'], float)


def weights(a, edges, w):
    x = np.asarray(a['npv'], np.float64)
    i = np.clip(np.searchsorted(edges, x, side='right') - 1, 0, len(w) - 1)
    return np.where(np.isfinite(x), w[i], 1.)


def weight_factor(js):
    from cmsplot.core import WeightFactor
    e, w = load(js)
    return WeightFactor(inputs=IN, nominal=lambda a: weights(a, e, w))
