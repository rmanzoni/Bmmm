'''
Bs -> J/psi(-> mu mu) phi(-> K+ K-) ntuplizer for the 2018 B-parking data
(ParkingBPH1-6, UL2018 MiniAODv2) and the UL2018 MC.

Purpose: measure the b-hadron (pt, |y|) spectrum in data with a fully
reconstructed Bs, to reweight the R(Ds) MC (studies/bs_kin_20261122/PLAN.md).

Built from two existing pieces:
  * the 2018 B-parking J/psi + track ntuplizer (JpsiTkBParking2018Inspector):
    BaseInspector event loop, certification mask, muon selection, J/psi
    definition, trigger handling (BParking2018TriggerMixin: OR of the ten
    HLT_Mu*_IP* paths, trig_match = >= 1 J/psi muon matched to an object of a
    fired path, per-muon per-path tags);
  * the Run 3 2mu2k inspector (test/b4m/inspector_b2m2k_analysis.py): OS track
    pairs near the dimuon in dR and dz, phi window, anti-overlap with the muons,
    common 4-track vertex required, reflection-aware candidate.

One row per candidate (all candidates of the event, ranked: OS first, then
vertex probability). trig_match is informational, NOT a cut: select
trig_match == 1 offline for the sample where a J/psi muon fired the trigger
(the trigger muon comes from the b hadron, as in the R(Ds) signal).

MC truth (--mc): each muon / kaon is matched (same charge, dR < 0.03) to a
status-1 packed gen particle; gen_b_* is the b hadron the four tracks share,
gen_match = 1 for a true Bs -> J/psi(mu mu) phi(K K).
'''

import numpy as np
from itertools import combinations
from PhysicsTools.HeppyCore.utils.deltar import deltaR, bestMatch

from Bmmm.Analysis.JpsiChargedInspector import BaseInspector
from Bmmm.Analysis.BParking2018Trigger import paths, BParking2018TriggerMixin
from Bmmm.Analysis.JpsiChargedCandidate import BachelorTrack
from Bmmm.Analysis.JpsiPhiCandidate import JpsiPhiCandidate
from Bmmm.Analysis.JpsiPhiCuts import cuts
from Bmmm.Analysis.JpsiPhiBranches import (
    branches as _branches, event_branches, muon_branches, track_branches, cand_branches, safe_get,
)
from Bmmm.Analysis.utils import cutflow, masses, p4_with_mass

_TRACK_VETO_PDG = (11, 13, 22, 130, 310, 111, 2112)
_GEN_DR_TRK     = 0.03

# ---- trigger block -------------------------------------------------------------
tag_branches = ['mu%d_%s_tag' % (idx, p) for p in paths for idx in (1, 2)]
branches  = list(_branches) + tag_branches + list(paths) + [p + '_ps' for p in paths]
if len(branches) != len(set(branches)):
    raise RuntimeError('JpsiPhiBParking2018Inspector: duplicated branch names')


def _is_b_hadron(pdgid):
    a = abs(int(pdgid))
    return (a // 100) % 10 == 5 or (a // 1000) % 10 == 5


def _b_ancestor(gp):
    '''First b-hadron ancestor of a (packed or pruned) gen particle, or None.'''
    m = gp.mother(0) if gp.numberOfMothers() > 0 else None
    while m is not None:
        if _is_b_hadron(m.pdgId()):
            # last copy: go up while the mother is the same b hadron
            while m.numberOfMothers() > 0 and m.mother(0).pdgId() == m.pdgId():
                m = m.mother(0)
            return m
        m = m.mother(0) if m.numberOfMothers() > 0 else None
    return None


class JpsiPhiBParking2018Inspector(BParking2018TriggerMixin, BaseInspector):

    DESCRIPTION    = 'Bs -> J/psi phi ntuplizer, 2018 B-parking (HLT_Mu*_IP*)'
    CHANNEL        = 'jpsi_phi'
    CUTS           = cuts
    CANDIDATE      = JpsiPhiCandidate
    BRANCHES       = branches
    PATHS          = paths
    EVENT_BRANCHES = event_branches
    CAND_BRANCHES  = cand_branches
    MUON_BRANCHES  = muon_branches
    SAFE_GET       = safe_get
    MIN_MUONS      = 2
    PU_BLOCK       = False    # no 2018 campaign in PileupWeights: npu / nti are stored instead

    # ---- kaon-track quality ---------------------------------------------------
    @staticmethod
    def _good_track(trk, c):
        return (trk.charge() != 0 and trk.hasTrackDetails()
                and trk.pt() > c['k_pt'] and abs(trk.eta()) < c['k_eta']
                and abs(trk.pdgId()) not in _TRACK_VETO_PDG
                and abs(trk.bestTrack().dxy()) < c['k_dxy']
                and abs(trk.bestTrack().dz()) < c['k_dz'])

    # ---- candidates -----------------------------------------------------------
    def build_candidates(self, muons, event, options, c, good_tobjs):
        # kaon-mass wrappers, once per event (shared by all candidates)
        tracks = []
        for coll, lost in ((event.pf, False), (event.ltrk, True)):
            for trk in coll:
                if self._good_track(trk, c):
                    k = BachelorTrack(trk, masses['k'])
                    k.is_lost = float(lost)
                    tracks.append(k)
        if len(tracks) < 2:
            return []

        cands = []
        for mu1, mu2 in combinations(muons, 2):
            if mu1.charge() + mu2.charge() != 0:
                continue
            if mu1.pt() < c['tight_mu_pt'] or mu2.pt() < c['tight_mu_pt']:
                continue
            dimuon = mu1.p4() + mu2.p4()
            if abs(dimuon.mass() - masses['jpsi']) > c['jpsi_mass_window']:
                continue
            cutflow['\tpass jpsi mass cut (pair)'] += 1

            lead = mu1 if mu1.pt() > mu2.pt() else mu2
            temp_pv = min(event.vtx, key=lambda v: abs(lead.bestTrack().dz(v.position())))

            near = []
            for k in tracks:
                if deltaR(k.eta(), k.phi(), dimuon.eta(), dimuon.phi()) > c['k_dr_jpsi']:
                    continue
                if abs(k.bestTrack().dz(temp_pv.position())) > c['k_dz_presel']:
                    continue
                if any(k.charge() == m.charge() and
                       deltaR(k.eta(), k.phi(), m.eta(), m.phi()) < c['k_dr_mu'] for m in (mu1, mu2)):
                    continue
                near.append(k)

            for ka, kb in combinations(near, 2):
                if ka.charge() + kb.charge() != 0:
                    continue
                phi_p4 = ka.p4() + kb.p4()
                if abs(phi_p4.mass() - masses['phi']) > c['phi_mass_window']:
                    continue
                cutflow['\t\tpass phi mass cut'] += 1
                m_jc = (dimuon + phi_p4).mass() - dimuon.mass() + masses['jpsi']
                if not (c['min_mass'] < m_jc < c['max_mass']):
                    continue
                cutflow['\t\tpass Bs mass window'] += 1

                cand = self.CANDIDATE([mu1, mu2], [ka, kb])
                dz = [o.bestTrack().dz(temp_pv.position()) for o in cand.signal_objects]
                if max(dz) - min(dz) > c['max_dz']:
                    continue
                cutflow['\t\tpass mutual dz'] += 1
                if not cand.fit():
                    continue
                cutflow['\t\tpass 4-track vertex'] += 1
                cands.append(cand)
        return cands

    def sort_candidates(self, cands):
        cands.sort(key=lambda x: (abs(x.charge()) == 0, x.vtx_prob_presel), reverse=True)
        return cands

    # ---- MC truth ---------------------------------------------------------------
    def setup_event_gen(self, event, options, event_tofill):
        if not options.mc:
            return None
        gmu, gk = [], []
        for gp in event.genpk:
            a = abs(gp.pdgId())
            if a == 13:
                gmu.append(gp)
            elif a in (321, 211, 2212):
                gk.append(gp)
        return gmu, gk

    @staticmethod
    def _match(obj, gens, dr_max):
        same = [g for g in gens if g.charge() == obj.charge()]
        obj.gen_match, obj.gen_dr = None, np.nan
        if not same:
            return
        best, dr2 = bestMatch(obj, same)
        if best is not None and dr2 < dr_max ** 2:
            obj.gen_match, obj.gen_dr = best, np.sqrt(dr2)

    def _truth(self, icand, gen_state):
        icand.gen_match, icand.gen_b, icand.gen_n_matched = np.nan, None, 0
        if gen_state is None:
            return
        gmu, gk = gen_state
        for m in (icand.mu1, icand.mu2):
            self._match(m, gmu, _GEN_DR_TRK)
        for k in (icand.k1, icand.k2):
            self._match(k, gk, _GEN_DR_TRK)
        objs = icand.signal_objects
        matched = [o.gen_match for o in objs if o.gen_match is not None]
        icand.gen_n_matched = len(matched)
        if len(matched) < 4:
            icand.gen_match = 0.
            return
        bs = [_b_ancestor(g) for g in matched]
        keys = set(None if b is None else (b.pdgId(), round(b.pt(), 5), round(b.eta(), 5)) for b in bs)
        if None in keys or len(keys) != 1:
            icand.gen_match = 0.
            return
        icand.gen_b = bs[0]
        mus_ok = all(abs(m.gen_match.pdgId()) == 13 and abs(m.gen_match.mother(0).pdgId()) == 443
                     for m in (icand.mu1, icand.mu2))
        ks_ok  = all(abs(k.gen_match.pdgId()) == 321 and abs(k.gen_match.mother(0).pdgId()) == 333
                     for k in (icand.k1, icand.k2))
        icand.gen_match = float(mus_ok and ks_ok and abs(bs[0].pdgId()) == 531)

    # ---- per-candidate row ----------------------------------------------------------
    def fill_candidate(self, icand, event, options, c, gen_state, good_tobjs):
        icand.trig_match = float(self.trig_match(icand, c, good_tobjs, icand.jpsi_muons))
        icand.compute_vtx_quantities(event.vtx, event.bs, event.pf, event.ltrk)
        if options.mc:
            self._truth(icand, gen_state)
        else:
            icand.gen_match, icand.gen_b, icand.gen_n_matched = np.nan, None, np.nan

        row = self._CAND_TEMPLATE.copy()
        for idx, imu in ((1, icand.mu1), (2, icand.mu2)):
            self.fill_muon(imu, icand, event, options)
            for b, getter in muon_branches.items():
                row['mu%d_%s' % (idx, b)] = safe_get(getter, imu, verbose=options.verbose, name=b)
        for idx, ik in ((1, icand.k1), (2, icand.k2)):
            for b, getter in track_branches.items():
                row['k%d_%s' % (idx, b)] = safe_get(getter, ik, verbose=options.verbose, name=b)
        for b, getter in cand_branches.items():
            row[b] = safe_get(getter, icand, verbose=options.verbose, name=b)

        for (idx, path), val in self.path_tags(icand.jpsi_muons, event, good_tobjs, c['hlt_dr']).items():
            row['mu%d_%s_tag' % (idx, path)] = val
        return row
