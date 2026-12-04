#!/usr/bin/env python3
'''
Offline muon trigger scale factor weight on the MC (signal, Hb), 4 Dec 2026.

Payload: data/bparking_trigger_sf/hlt_mu7_ip4_2018D/scale_factors_hlt_mu7_ip4_2018D.json
(HLT_Mu7_IP4, Run 2018D, tag and probe by Ric; same format and binning as the Sep 2026 map the ntuplizer
writes into mu_trig_sf, which is NOT used by the stacks).

Same lookup as python/TriggerScaleFactors.py (the ntuplizer):
    x = mu_pt_raw            (raw pT, before the momentum calibration, as the probes)
    y = |mu_bs_dxy_sig|      (MC: with the sigma_dxy morph, as in the ntuples)
outside the map: nearest edge bin.  Spec: <json>[:<map>], default map pt_vs_dxy_sig.
1D maps ('1d' block of the json): pt (x = mu_pt_raw), eta (|mu_eta|), dxy_sig (|mu_bs_dxy_sig|), e.g. <json>:pt.

    RDS_TRIGSF=<spec>   -> samples_rds.py weight factor 'trigsf' on signal + Hb
    norm_fit.py --trigsf <spec>
'''
import json
import numpy as np

_AXES = {'pt_vs_dxy_sig': ('mu_pt_raw', 'mu_bs_dxy_sig'),
         'pt_vs_eta': ('mu_pt_raw', 'mu_eta'),
         'eta_vs_dxy_sig': ('mu_eta', 'mu_bs_dxy_sig')}
_AXES1D = {'pt': 'mu_pt_raw', 'eta': 'mu_eta', 'dxy_sig': 'mu_bs_dxy_sig'}
DEFAULT = '/work/manzoni/rds/CMSSW_16_0_8/src/Bmmm/Analysis/data/bparking_trigger_sf/hlt_mu7_ip4_2018D/scale_factors_hlt_mu7_ip4_2018D.json'


def load(spec):
    path, _, name = spec.partition(':')
    name = name or 'pt_vs_dxy_sig'
    if name in _AXES1D:
        m = json.load(open(path))['1d'][name]
        sf = np.asarray(m['sf'], float)
        ex = np.asarray(m['bin_edges'], float)
        assert np.all(np.isfinite(sf)) and len(sf) == len(ex) - 1, 'bad 1D trigger SF map %s:%s' % (path, name)
        return {'sf': sf, 'ex': ex, 'keys': (_AXES1D[name],), 'path': path, 'name': name}
    m = json.load(open(path))['2d'][name]
    sf = np.array([[np.nan if v is None else v for v in r] for r in m['sf']], float)
    assert np.all(np.isfinite(sf)), 'trigger SF map %s:%s has empty bins' % (path, name)
    ex, ey = np.asarray(m['bin_edges_x'], float), np.asarray(m['bin_edges_y'], float)
    assert sf.shape == (len(ex) - 1, len(ey) - 1)
    return {'sf': sf, 'ex': ex, 'ey': ey, 'keys': _AXES[name], 'path': path, 'name': name}


def inputs(spec_or_map):
    p = load(spec_or_map) if isinstance(spec_or_map, str) else spec_or_map
    return p['keys']


def weights(arr, p):
    if len(p['keys']) == 1:
        x = np.asarray(arr[p['keys'][0]], float)
        if p['name'] != 'pt':
            x = np.abs(x)
        i = np.clip(np.searchsorted(p['ex'], x, side='right') - 1, 0, len(p['ex']) - 2)
        return np.where(np.isfinite(x), p['sf'][i], 1.)
    kx, ky = p['keys']
    x, y = np.asarray(arr[kx], float), np.asarray(arr[ky], float)
    if 'eta' in kx or 'dxy' in kx:
        x = np.abs(x)
    y = np.abs(y)
    i = np.clip(np.searchsorted(p['ex'], x, side='right') - 1, 0, len(p['ex']) - 2)
    j = np.clip(np.searchsorted(p['ey'], y, side='right') - 1, 0, len(p['ey']) - 2)
    w = p['sf'][i, j]
    return np.where(np.isfinite(x) & np.isfinite(y), w, 1.)


def weight_factor(spec):
    from cmsplot.core import WeightFactor
    p = load(spec)
    return WeightFactor(inputs=tuple(p['keys']), nominal=lambda a: weights(a, p))
