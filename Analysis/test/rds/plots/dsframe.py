'''Ds -> K K pi decay geometry in the Ds rest frame (studies/dsframe_corr_20261123/plan/plan.pdf, Sec. 2).

Ds frame = rest frame of K_ss + K_os + pi with PDG masses (no constrained fit); z = Ds lab flight direction.
K_ss = kaon with the pion's charge, K_os = the other one.
    cos_pi  = cos theta*_pi: pi direction . z in the Ds frame
    psi     = azimuth of K_ss about the pi axis, from the (z, pi) plane; psi = 0: K_ss on the z side  [-pi, pi]
    cos_k   = cos theta_K: angle between K_ss and pi in the KK rest frame (convention of gen_cos_theta_k_pi)
    p_ds, eta_ds = Ds lab momentum and pseudorapidity (the boost)
At generation (cos_pi, psi) are uniform for a spin-0 Ds, whatever the decay model or the Ds source.
Reco: reco(a) from k1/k2/pi px,py,pz + charges. Gen: gen(a) from gen_vis_{kp,km,pi}_{pt,eta,phi}, with K_ss chosen
by the reco pion charge (truth-matched candidates).'''
import numpy as np

MK, MPI = 0.493677, 0.13957
RECO_IN = tuple('%s_%s' % (t, c) for t in ('k1', 'k2', 'pi') for c in ('px', 'py', 'pz')) + ('k1_charge', 'pi_charge')
GEN_IN = tuple('gen_vis_%s_%s' % (t, c) for t in ('kp', 'km', 'pi') for c in ('pt', 'eta', 'phi')) + ('pi_charge',)


def _E(p, m):
    return np.sqrt(m * m + (p * p).sum(0))


def _boost(p, m, P, E):
    '''3-momenta (3, N) of (p, m) in the rest frame of the system (P, E).'''
    M = np.sqrt(np.clip(E * E - (P * P).sum(0), 1e-12, None))
    b = P / E
    g = E / M
    b2 = (b * b).sum(0)
    bp = (b * p).sum(0)
    coef = np.where(b2 > 0, (g - 1) * bp / np.where(b2 > 0, b2, 1), 0) - g * _E(p, m)
    return p + coef * b


def _unit(v):
    return v / np.clip(np.sqrt((v * v).sum(0)), 1e-12, None)


def frame(ss, os_, pi):
    '''ss, os_, pi: lab 3-momenta (3, N). Returns dict of the rest-frame variables.'''
    P = ss + os_ + pi
    E = _E(ss, MK) + _E(os_, MK) + _E(pi, MPI)
    z = _unit(P)
    pis, sss = _boost(pi, MPI, P, E), _boost(ss, MK, P, E)
    u = _unit(pis)
    cos_pi = (u * z).sum(0)
    x = _unit(z - cos_pi * u)
    y = np.cross(u, x, axis=0)
    k = sss - (sss * u).sum(0) * u
    psi = np.arctan2((k * y).sum(0), (k * x).sum(0))
    # KK frame: K_ss vs pi
    Pkk = ss + os_
    Ekk = _E(ss, MK) + _E(os_, MK)
    cos_k = (_unit(_boost(ss, MK, Pkk, Ekk)) * _unit(_boost(pi, MPI, Pkk, Ekk))).sum(0)
    p = np.sqrt((P * P).sum(0))
    pt = np.hypot(P[0], P[1])
    return dict(cos_pi=cos_pi, psi=psi, cos_k=cos_k, p_ds=p, eta_ds=np.arcsinh(P[2] / np.clip(pt, 1e-12, None)))


def _xyz(a, t):
    return np.stack([np.asarray(a['%s_%s' % (t, c)], np.float64) for c in ('px', 'py', 'pz')])


def _ptetaphi(a, t):
    pt, eta, phi = (np.asarray(a['%s_%s' % (t, c)], np.float64) for c in ('pt', 'eta', 'phi'))
    return np.stack([pt * np.cos(phi), pt * np.sin(phi), pt * np.sinh(eta)])


def reco(a):
    k1, k2, pi = _xyz(a, 'k1'), _xyz(a, 'k2'), _xyz(a, 'pi')
    k1ss = np.asarray(a['k1_charge']) == np.asarray(a['pi_charge'])
    return frame(np.where(k1ss, k1, k2), np.where(k1ss, k2, k1), pi)


def gen(a):
    kp, km, pi = _ptetaphi(a, 'gen_vis_kp'), _ptetaphi(a, 'gen_vis_km'), _ptetaphi(a, 'gen_vis_pi')
    pos = np.asarray(a['pi_charge']) > 0
    return frame(np.where(pos, kp, km), np.where(pos, km, kp), pi)


# ----------------------------------------------------------------------------- lab momentum sharing + rest frame, reco
# used as extra sign-flip features (signflip.py, v3) and as plot variables
def _m2(*pm):
    E = sum(_E(p, m) for p, m in pm)
    P = sum(p for p, _ in pm)
    return np.sqrt(np.clip(E * E - (P * P).sum(0), 0, None))


def share(a):
    '''Reco: the Ds-frame angles + the lab sharing variables of the tilt study (T1c, T4a, T4c, T4d) and m(K_os pi).'''
    k1, k2, pi = _xyz(a, 'k1'), _xyz(a, 'k2'), _xyz(a, 'pi')
    k1ss = np.asarray(a['k1_charge']) == np.asarray(a['pi_charge'])
    ss, os_ = np.where(k1ss, k1, k2), np.where(k1ss, k2, k1)
    f = frame(ss, os_, pi)
    pt = lambda p: np.hypot(p[0], p[1])
    spt = pt(ss) + pt(os_) + pt(pi)
    return {'ds_rf_cos_pi': f['cos_pi'], 'ds_rf_psi': f['psi'], 'ds_rf_cos_k': f['cos_k'],
            'ptfrac_pi': pt(pi) / spt, 'ptfrac_kss': pt(ss) / spt,
            'efrac_kss_kk': _E(ss, MK) / (_E(ss, MK) + _E(os_, MK)),
            'm_kos_pi': _m2((os_, MK), (pi, MPI)), 'm_kos_kss2pi': _m2((os_, MK), (ss, MPI))}


SHARE = ('ds_rf_cos_pi', 'ds_rf_psi', 'ds_rf_cos_k', 'ptfrac_pi', 'ptfrac_kss', 'efrac_kss_kk', 'm_kos_pi', 'm_kos_kss2pi')
