#!/usr/bin/env python3
'''
Offline muon medium-ID scale factor weight on the MC (signal, Hb), 4 Dec 2026.

Payload: data/muon_id_sf/muopog_UL2018_mediumid/ (Muon POG UL2018 correctionlib files, see its README):
    pT <  30 GeV: muopog_UL2018_muon_JPsi.json.gz  NUM_MediumID_DEN_TrackerMuons   (J/psi TnP)
    pT >= 30 GeV: muopog_UL2018_muon_Z.json.gz     NUM_MediumID_DEN_TrackerMuons   (Z TnP)
inputs: |mu_eta|, mu_pt_raw (uncalibrated pT, as the TnP probes); outside |eta| < 2.4 -> 1.

    RDS_MUIDSF=<dir>[:nominal|systup|systdown]  -> samples_rds.py weight factor 'muidsf' on signal + Hb
    norm_fit.py --muidsf <same spec>
'''
import os
import numpy as np

DEFAULT = '/work/manzoni/rds/CMSSW_16_0_8/src/Bmmm/Analysis/data/muon_id_sf/muopog_UL2018_mediumid'
NAME = 'NUM_MediumID_DEN_TrackerMuons'
PT_SWITCH = 30.
IN = ('mu_pt_raw', 'mu_eta')


def load(spec=''):
    import correctionlib
    d, _, var = (spec or DEFAULT).partition(':')
    var = var or 'nominal'
    lo = correctionlib.CorrectionSet.from_file(os.path.join(d, 'muopog_UL2018_muon_JPsi.json.gz'))[NAME]
    hi = correctionlib.CorrectionSet.from_file(os.path.join(d, 'muopog_UL2018_muon_Z.json.gz'))[NAME]
    return {'lo': lo, 'hi': hi, 'var': var, 'dir': d}


def weights(arr, p):
    pt = np.asarray(arr['mu_pt_raw'], np.float64)
    eta = np.abs(np.asarray(arr['mu_eta'], np.float64))
    w = np.ones(len(pt))
    ok = np.isfinite(pt) & np.isfinite(eta) & (eta < 2.4) & (pt >= 2.)
    lo, hi = ok & (pt < PT_SWITCH), ok & (pt >= PT_SWITCH)
    if lo.any():
        w[lo] = p['lo'].evaluate(eta[lo], pt[lo], p['var'])
    if hi.any():
        w[hi] = p['hi'].evaluate(eta[hi], pt[hi], p['var'])
    return w


def weight_factor(spec=''):
    from cmsplot.core import WeightFactor
    p = load(spec)
    return WeightFactor(inputs=IN, nominal=lambda a: weights(a, p))
