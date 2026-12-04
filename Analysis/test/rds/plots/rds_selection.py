'''
Offline event selection for the R(Ds) data/MC plots, following AN-24-173 v4:

  1. trigger      HLT_Mu7_IP4 fired and the candidate muon matched to it
                  (data and MC alike; no trigger scale factors)
  2. candidates   ALL candidates are kept (no AN Sec. 5.7 best-candidate
                  choice, by request 04 Nov 2026; best_candidate() is kept
                  below, unused). MC: only truth-matched candidates
                  (gen_cand 0-3 signals, 10-15 Hb: KKpi from one Ds and the
                  muon from the same b); the rest is combinatorial, which
                  the data mu-pi wrong-sign template models
  3. offline      AN Sec. 5.8 without the Lxy(Ds) < 1 cm and Iso_rel(mu) < 0.3
                  cuts (dropped 04 Nov 2026: left to the BDT): pT(mu) > 7,
                  pT(K), pT(pi) > 0.7 GeV, cos(alpha) > 0.8 (Ds momentum vs
                  PV -> V_Ds), medium + global muon
  4. vetoes       reflections, the kaon with the same charge as the pion taken
                  as a pion (D+ -> K pi pi) or as a proton (Lc+ -> p K pi):
                    D+  |m - m(D+)|  > VETO_DP  (50 MeV, applied)
                    Lc+ |m - m(Lc+)| > VETO_LC  (20 MeV, under study)
                  stored as flags in the skims, not cut; D0 -> K pi not vetoed
  5. sign         charge_class 0 (right sign) or 1 (mu-pi wrong sign, the
                  comb. + fakes template); KK-wrong-sign is not used

Branch names are those of the 04nov26 ntuples, free fit scheme. Everything is
numpy on a dict of columns, so the same code runs in the skim jobs and
interactively.
'''

import numpy as np

M_BS, M_DP, M_LC, M_DS = 5.36692, 1.86966, 2.28646, 1.96835

SCHEME = 'free'
VETO_DP = 0.050              # GeV, half widths (04 Nov 2026)
VETO_LC = 0.020

# columns needed to compute the selection (the rest is only carried along)
SEL_COLUMNS = ['run', 'lumi', 'event',
               'HLT_Mu7_IP4', 'mu_HLT_Mu7_IP4_tag',
               'mu_charge', 'pi_charge', 'k1_charge', 'k2_charge', 'charge_class',
               'mass', SCHEME + '_bs_pt',
               'mu_pt', 'k1_pt', 'k2_pt', 'pi_pt',
               SCHEME + '_ds_lxy_bs', 'mu_reliso_03', SCHEME + '_ds_cos3d',
               'mu_id_medium', 'mu_id_global',
               'refl_k1_as_pi', 'refl_k2_as_pi', 'refl_k1_as_p', 'refl_k2_as_p',
               'kkpi_mass']

STEPS = ['all', 'trigger', 'truth', 'offline', 'refl_veto', 'sign']
TRUTH_CODES = (0, 1, 2, 3, 10, 11, 12, 13, 14, 15)


def trigger(c):
    return (c['HLT_Mu7_IP4'] > 0.5) & (c['mu_HLT_Mu7_IP4_tag'] > 0.5)


def best_candidate(c, pre):
    '''Boolean mask: the AN Sec. 5.7 best candidate of each event, among the
    candidates with pre == True. NaN pT(Ds + mu) ranks last.'''
    idx = np.flatnonzero(pre)
    if len(idx) == 0:
        return np.zeros(len(pre), bool)
    mupi_ok = (c['mu_charge'][idx] * c['pi_charge'][idx] < 0)
    kk_ok = (c['k1_charge'][idx] * c['k2_charge'][idx] < 0)
    m_ok = (c['mass'][idx] < M_BS)
    pt = np.nan_to_num(c[SCHEME + '_bs_pt'][idx].astype(np.float64), nan=-1.)
    # lexsort: last key is primary. Event key first, then priorities (True first)
    order = np.lexsort((-pt, ~m_ok, ~kk_ok, ~mupi_ok,
                        c['event'][idx], c['lumi'][idx], c['run'][idx]))
    r, l, e = c['run'][idx][order], c['lumi'][idx][order], c['event'][idx][order]
    first = np.ones(len(order), bool)
    first[1:] = (r[1:] != r[:-1]) | (l[1:] != l[:-1]) | (e[1:] != e[:-1])
    out = np.zeros(len(pre), bool)
    out[idx[order[first]]] = True
    return out


def offline(c):
    s = SCHEME
    return ((c['mu_pt'] > 7.) & (c['k1_pt'] > 0.7) & (c['k2_pt'] > 0.7) & (c['pi_pt'] > 0.7)
            & (c[s + '_ds_cos3d'] > 0.8)
            & (c['mu_id_medium'] > 0.5) & (c['mu_id_global'] > 0.5))


def same_charge_kaon(c, what):
    '''refl_k{1,2}_<what> of the kaon with the same charge as the pion.'''
    k1 = c['k1_charge'] == c['pi_charge']
    return np.where(k1, c['refl_k1_' + what], c['refl_k2_' + what])


def veto_dp(c, window=VETO_DP):
    '''True = passes (outside the D+ -> K pi pi reflection window).'''
    return ~(np.abs(same_charge_kaon(c, 'as_pi') - M_DP) < window)


def veto_lc(c, window=VETO_LC):
    '''True = passes (outside the Lc+ -> p K pi reflection window).'''
    return ~(np.abs(same_charge_kaon(c, 'as_p') - M_LC) < window)


def refl_veto(c):
    '''The veto applied in the plots: D+ only (Lc+ under study).'''
    return veto_dp(c)


def sign(c):
    return (c['charge_class'] == 0) | (c['charge_class'] == 1)


def truth(c):
    '''MC truth matching; all True when gen_cand is absent (data).'''
    if 'gen_cand' not in c:
        return np.ones(len(c['run']), bool)
    return np.isin(c['gen_cand'], TRUTH_CODES)


def select(c, veto=True):
    '''Return (final mask, {step: mask}) for the columns c (add 'gen_cand'
    for MC truth matching). Masks are cumulative, in the order of STEPS.'''
    n = len(c['run'])
    m = {'all': np.ones(n, bool)}
    m['trigger'] = m['all'] & trigger(c)
    m['truth'] = m['trigger'] & truth(c)
    m['offline'] = m['truth'] & offline(c)
    m['refl_veto'] = m['offline'] & (refl_veto(c) if veto else True)
    m['sign'] = m['refl_veto'] & sign(c)
    return m['sign'], m
