'''SVS -> D_DALITZ weight for the phi-pi-only MC (signal, Hb): reweights the EvtGen Ds -> phi(KK) pi SVS decay to
the EvtGen D_DALITZ (EvtDDalitz) Ds -> K K pi amplitude, from GEN-only samples of both models
(gen_dsmodel_20261120/dwmap/build_map.py; map json in plots_rds/dalitz_w/).
The Ds has spin 0, so the weight depends only on the two Dalitz variables, taken at generator level:
    m = m(KK) of the visible kaons (gen_vis_kp/km),  c = gen_cos_theta_k_pi (K_ss vs pi in the KK frame).
w(m, c) = [f_D(m)/f_S(m)] * sum_{l<=L} (2l+1)/2 <P_l>_D(m) P_l(c) / ((3/2) c^2), with f_D/f_S and the Legendre
moments interpolated linearly in m between slices; capped, normalised to <w> = 1 on SVS in m(KK) [1.00, 1.04];
w = 1 outside the map's m(KK) range or without generator info.
Usage in a cmsplot config: Sample(..., weight_factors={"dalitz": weight_factor(<map json>)}).'''
import json
import numpy as np
from numpy.polynomial import legendre as LG
from swave_weight import GEN_IN, gen_mkk


def load(js):
    return json.load(open(js))


def weights_mc(m, c, mp):
    m = np.asarray(m, np.float64); c = np.asarray(c, np.float64)
    e = np.array(mp['edges']); L = mp['L']; S = mp['slices']
    ok = np.isfinite(m) & np.isfinite(c) & (m >= e[0]) & (m < e[-1])
    mm = np.where(ok, m, 0.5 * (e[0] + e[-1]))
    ctr = 0.5 * (e[1:] + e[:-1])
    rr = np.interp(mm, ctr, np.array([s['fD'] / s['fS'] if s['fS'] > 0 else 0. for s in S]))
    mom = np.stack([np.interp(mm, ctr, np.array([s['mom'][l] for s in S])) for l in range(L + 1)], 1)
    cc = np.clip(np.where(ok, c, 0.5), -1, 1)
    P = np.stack([LG.legval(cc, np.eye(L + 1)[l]) for l in range(L + 1)], 1)
    if L == 2:
        # f(c) = a0 + a1 c + a2 c^2 = |S|^2 + 2 Re(S P*) c + |P|^2 c^2 must be >= 0: enforce the Cauchy-Schwarz
        # bound a0 >= a1^2 / (4 a2) (only the small |S|^2 term at the phi peak moves, within its stat. error)
        a0, a1, a2 = 0.5 - 1.25 * mom[:, 2], 1.5 * mom[:, 1], 3.75 * mom[:, 2]
        a0 = np.maximum(a0, a1 ** 2 / (4 * np.maximum(a2, 1e-9)))
        dens = np.clip(a0 + a1 * cc + a2 * cc * cc, 0, None)
    else:
        dens = np.clip((mom * P * (2 * np.arange(L + 1) + 1) / 2.).sum(1), 0, None)
    w = rr * dens / (1.5 * np.maximum(cc * cc, 1e-6))
    return np.where(ok, np.minimum(w, mp['wcap']) * mp['norm'], 1.)


def weights(a, mp):
    return weights_mc(gen_mkk(a), a['gen_cos_theta_k_pi'], mp)


def weight_factor(js):
    from cmsplot.core import WeightFactor
    mp = load(js)
    return WeightFactor(inputs=GEN_IN, nominal=lambda a: weights(a, mp))
