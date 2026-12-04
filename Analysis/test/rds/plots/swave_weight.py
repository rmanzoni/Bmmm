'''KK S-wave amplitude weight for the phi-pi-only MC (signal and Hb), from the fit of
plots_rds/swave/fit_swave.py (note: plots_rds/swave/doc/swave_note.pdf):
    w = |1 + r (1 + b (m - m0)/20 MeV) e^{i delta} / (B(m) c)|^2,  B(m0) = 1,
m = generator m(KK) (gen_vis_kp/km), c = gen_cos_theta_k_pi; w = 1 without generator info.'''
import json
import numpy as np
M0, G0, MK = 1.019461, 0.004249, 0.493677
GEN_IN = tuple('gen_vis_%s_%s' % (s, v) for s in ('kp', 'km') for v in ('pt', 'eta', 'phi')) + ('gen_cos_theta_k_pi',)


def gen_mkk(a):
    p = []
    for s in ('kp', 'km'):
        pt, eta, phi = (np.asarray(a['gen_vis_%s_%s' % (s, v)], np.float64) for v in ('pt', 'eta', 'phi'))
        px, py, pz = pt * np.cos(phi), pt * np.sin(phi), pt * np.sinh(eta)
        p.append((np.sqrt(px ** 2 + py ** 2 + pz ** 2 + MK ** 2), px, py, pz))
    E, X, Y, Z = (p[0][i] + p[1][i] for i in range(4))
    return np.sqrt(np.clip(E ** 2 - X ** 2 - Y ** 2 - Z ** 2, 0, None))


def _B(m):
    q = lambda x: np.sqrt(np.clip(x * x / 4 - MK * MK, 1e-12, None))
    G = G0 * (q(m) / q(M0)) ** 3 * M0 / m
    return M0 * G0 / (M0 ** 2 - m ** 2 - 1j * M0 * G)


# Flatte f0(980): BES, Phys. Lett. B 607 (2005) 243 (m = 965 MeV, g_pipi = 0.165 GeV^2, g_KK/g_pipi = 4.21)
MF0, GPP, GKK, MPI = 0.965, 0.165, 0.165 * 4.21, 0.13957


def _flatte(m):
    rpp = np.sqrt(np.clip(1 - 4 * MPI ** 2 / m ** 2, 0, None))
    rkk = np.sqrt(np.clip(1 - 4 * MK ** 2 / m ** 2, 0, None))
    return 1. / (MF0 ** 2 - m ** 2 - 1j * (GPP * rpp + GKK * rkk))


def s_amp(m, p):
    """S-wave amplitude relative to the phi P-wave at the pole, for the fit parameters p."""
    model = p.get('model', 'lin')
    if model == 'flatte':
        return p['r'] * np.exp(1j * p['delta']) * _flatte(m) / np.abs(_flatte(np.array(M0)))
    return p['r'] * (1 + p.get('slope_b_per20MeV', 0.) * (m - M0) / 0.02) * np.exp(1j * p['delta'])


def weights_mc(m, c, p):
    """w from generator m(KK), cos theta_Kpi arrays; 1 where they are missing."""
    m = np.asarray(m, np.float64); c = np.asarray(c, np.float64)
    ok = np.isfinite(m) & np.isfinite(c) & (m > 2 * MK)
    m = np.where(ok, m, M0)
    c = np.where(ok, np.where(np.abs(c) < 1e-4, 1e-4, c), 1.)
    w = np.abs(1 + s_amp(m, p) / (_B(m) * c)) ** 2
    return np.where(ok, np.minimum(w, p.get('wcap', 50.)), 1.)


def weights(a, p):
    return weights_mc(gen_mkk(a), a['gen_cos_theta_k_pi'], p)


def load(fit_json):
    import json
    d = json.load(open(fit_json))
    return d.get('swave', d)


def weight_factor(fit_json):
    from cmsplot.core import WeightFactor
    p = load(fit_json)
    return WeightFactor(inputs=GEN_IN, nominal=lambda a: weights(a, p))
