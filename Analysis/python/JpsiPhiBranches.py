'''
Branch schema of the Bs -> J/psi(-> mu mu) phi(-> K K) ntuple (2018 B-parking).

  event block   JpsiChargedBranches.event_branches (run, lumi, event, ncands,
                npv, npu, nti, beamspot), unchanged
  mu1, mu2      the two J/psi muons: the J/psi + track per-muon block without
                the 25 covariance branches (not needed for a kinematics study)
  k1, k2        K+ and K- tracks
  candidate     raw / vertex-refitted / J/psi-constrained Bs kinematics with
                rapidity, J/psi and phi, vertex and displacement, reflections,
                gen truth (MC)
  trigger       mu{1,2}_<path>_tag, the ten parking paths and their prescales
                (appended by the inspector)

The pileup weights are NOT in the ntuple (no 2018 campaign in PileupWeights):
npu / nti are, and the 2018 weight is applied offline.
'''

import numpy as np
from PhysicsTools.HeppyCore.utils.deltar import deltaR

from Bmmm.Analysis.JpsiChargedBranches import event_branches, safe_get
from Bmmm.Analysis.JpsiChargedBranches import muon_branches as _jpsi_muon_branches
from Bmmm.Analysis.JpsiChargedBranches import cov_branches as _cov_branches
from Bmmm.Analysis.JpsiPhiCandidate import rapidity

# ---- muons: J/psi + track block minus the covariance block ------------------
muon_branches = {k: v for k, v in _jpsi_muon_branches.items() if k not in _cov_branches}
muon_branches['vtx_rf_pt'] = lambda imu : imu.rfp4.pt()     # momentum after the 4-track fit
muon_branches['high_purity'] = lambda imu : imu.innerTrack().quality(imu.innerTrack().highPurity)


def _gen(attr, fn):
    return lambda o : fn(getattr(o, attr)) if getattr(o, attr, None) is not None else np.nan


# ---- kaons -------------------------------------------------------------------
track_branches = {
    'pt'          : lambda t : t.pt()     ,
    'eta'         : lambda t : t.eta()    ,
    'phi'         : lambda t : t.phi()    ,
    'charge'      : lambda t : t.charge() ,
    'rf_pt'       : lambda t : t.rfp4.pt(),
    'rf_eta'      : lambda t : t.rfp4.eta(),
    'rf_phi'      : lambda t : t.rfp4.phi(),
    'high_purity' : lambda t : t.trackHighPurity(),
    'lost'        : lambda t : getattr(t, 'is_lost', np.nan),
    'dxy'         : lambda t : t.bestTrack().dxy(t.pv.position()),
    'dxy_sig'     : lambda t : t.bestTrack().dxy(t.pv.position()) / t.bestTrack().dxyError(t.pv.position(), t.pv.error()),
    'dz'          : lambda t : t.bestTrack().dz(t.pv.position()),
    'bs_dxy_sig'  : lambda t : t.bestTrack().dxy(t.bs.position()) / t.bestTrack().dxyError(t.bs.position(), t.bs.error()),
    'n_pix_hits'  : lambda t : t.bestTrack().hitPattern().numberOfValidPixelHits(),
    'n_hits'      : lambda t : t.bestTrack().hitPattern().numberOfValidHits(),
    'gen_pt'      : _gen('gen_match', lambda g : g.pt()),
    'gen_eta'     : _gen('gen_match', lambda g : g.eta()),
    'gen_pdgid'   : _gen('gen_match', lambda g : g.pdgId()),
    'gen_mom_pdgid' : _gen('gen_match', lambda g : g.mother(0).pdgId()),
    'gen_dr'      : lambda t : getattr(t, 'gen_dr', np.nan),
}


def _p4block(prefix, get):
    return {
        prefix + 'mass' : lambda c : get(c).mass(),
        prefix + 'pt'   : lambda c : get(c).pt(),
        prefix + 'eta'  : lambda c : get(c).eta(),
        prefix + 'phi'  : lambda c : get(c).phi(),
        prefix + 'y'    : lambda c : rapidity(get(c)),
    }


cand_branches = {}
# raw (kaon mass on the tracks), 4-track-vertex refitted, J/psi-constrained
cand_branches.update(_p4block(''    , lambda c : c.p4()))
cand_branches.update(_p4block('rf_' , lambda c : c.rfp4))
cand_branches.update(_p4block('jc_' , lambda c : c.jc_p4))
cand_branches.update({
    'charge'          : lambda c : c.charge(),
    'trig_match'      : lambda c : c.trig_match,

    # J/psi
    'jpsi_mass'       : lambda c : c.jpsi_p4.mass(),
    'jpsi_pt'         : lambda c : c.jpsi_p4.pt(),
    'jpsi_eta'        : lambda c : c.jpsi_p4.eta(),
    'jpsi_y'          : lambda c : rapidity(c.jpsi_p4),
    'jpsi_rf_pt'      : lambda c : c.jpsi_rfp4.pt(),
    'jpsi_vtx_prob'   : lambda c : c.jpsi_vtx_prob,
    'jpsi_lxy_sig'    : lambda c : c.jpsi_lxy.significance(),
    'jpsi_cos2d'      : lambda c : c.jpsi_cos2d,

    # phi
    'phi_mass'        : lambda c : c.phi_p4.mass(),
    'phi_pt'          : lambda c : c.phi_p4.pt(),
    'phi_eta'         : lambda c : c.phi_p4.eta(),
    'phi_rf_mass'     : lambda c : (c.k1.rfp4 + c.k2.rfp4).mass(),
    'kk_dr'           : lambda c : deltaR(c.k1.eta(), c.k1.phi(), c.k2.eta(), c.k2.phi()),

    # Bs vertex and displacement (refit PV, see JpsiChargedCandidate.compute_displacement)
    'vtx_chi2'        : lambda c : c.vtx_chi2,
    'vtx_ndof'        : lambda c : c.vtx_ndof,
    'vtx_prob'        : lambda c : c.vtx_prob,
    'lxy'             : lambda c : c.lxy.value(),
    'lxy_err'         : lambda c : c.lxy.error(),
    'lxy_sig'         : lambda c : c.lxy.significance(),
    'lxyz'            : lambda c : c.lxyz.value(),
    'lxyz_sig'        : lambda c : c.lxyz.significance(),
    'cos2d'           : lambda c : c.cos2d,
    'cos3d'           : lambda c : c.cos3d,
    'ct'              : lambda c : c.ct,
    'max_dz'          : lambda c : c.max_dz(),
    'pv_idx'          : lambda c : c.pv_idx,
    'pv_refit_valid'  : lambda c : float(c.pv_refit_valid),
    'pv_refit_ntrk'   : lambda c : c.pv_refit_ntrk,

    # reflections (one kaon re-assigned; 1 = K+ re-assigned, 2 = K- re-assigned)
    'kpi_mass_1'      : lambda c : c.kpi_mass(1),
    'kpi_mass_2'      : lambda c : c.kpi_mass(2),
    'jpsi_kpi_mass_1' : lambda c : c.jpsi_kpi_mass(1),
    'jpsi_kpi_mass_2' : lambda c : c.jpsi_kpi_mass(2),
    'pk_mass_1'       : lambda c : c.pk_mass(1),
    'pk_mass_2'       : lambda c : c.pk_mass(2),
    'jpsi_pk_mass_1'  : lambda c : c.jpsi_pk_mass(1),
    'jpsi_pk_mass_2'  : lambda c : c.jpsi_pk_mass(2),

    # gen truth (MC): the b hadron all four tracks come from, NaN if they do not
    # share one. gen_match = 1 for a true Bs -> J/psi(mu mu) phi(K K).
    'gen_match'       : lambda c : c.gen_match,
    'gen_b_pdgid'     : _gen('gen_b', lambda g : g.pdgId()),
    'gen_b_pt'        : _gen('gen_b', lambda g : g.pt()),
    'gen_b_eta'       : _gen('gen_b', lambda g : g.eta()),
    'gen_b_phi'       : _gen('gen_b', lambda g : g.phi()),
    'gen_b_y'         : _gen('gen_b', lambda g : g.rapidity()),
    'gen_b_mass'      : _gen('gen_b', lambda g : g.mass()),
    'gen_n_matched'   : lambda c : c.gen_n_matched,
})

##########################################################################################
#####      FLAT BRANCH LIST (without the trigger block, added by the inspector)
##########################################################################################
branches = list(event_branches.keys())
for idx in (1, 2):
    branches += ['mu%d_%s' % (idx, b) for b in muon_branches]
for idx in (1, 2):
    branches += ['k%d_%s' % (idx, b) for b in track_branches]
branches += list(cand_branches.keys())
