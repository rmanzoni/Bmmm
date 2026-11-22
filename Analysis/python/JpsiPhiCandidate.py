'''
Bs -> J/psi(-> mu mu) phi(-> K+ K-) candidate.

Recycles the Run 3 2mu2k candidate (B2Mu2TkCandidate: one common 4-track vertex,
PV by minimum 3D IP of the flight line, lxy / cos2d / refitted momenta) on top of
the shared J/psi + charged-object machinery, so that the J/psi side, the PV and
the displacement are built exactly as in the B+ -> J/psi K+ ntuple:

  * J/psi: mass-constrained 2-muon fit (RJpsiKinVtxFitter.Fit2BodyMassConstraint),
    as JpsiChargedCandidate.fit_jpsi_vertex;
  * Bs: unconstrained common vertex of mu, mu, K, K (RJpsiKinVtxFitter.Fit, the
    generalized N-track fit, kaon mass on the two tracks);
  * PV: the vertex with the smallest 3D IP of the Bs flight line (as JpsiCharged-
    Candidate), refit with the beamspot constraint and the FOUR signal tracks
    removed (PrimaryVertexRefitMixin, signal_objects = mu, mu, K, K), falling back
    to the hybrid PV (beamspot x, y + PV z);
  * displacement / pointing: JpsiChargedCandidate.compute_displacement, unchanged.

New with respect to the 2mu2k candidate:
  * the J/psi-constrained Bs momentum, jc_p4 = (refitted, mass-constrained J/psi)
    + K + K -- the best Bs mass and the Bs (pt, y) used for the data/MC weight;
  * the rapidity y of every composite (the weight is binned in pt and |y|);
  * reflection masses for the background model: B0 -> J/psi K*0 (one kaon given
    the pion mass, both assignments) and Lb -> J/psi p K (one kaon given the
    proton mass, both assignments);
  * the proper decay length ct = lxyz * m / p.
'''

import ROOT
import numpy as np
from scipy import stats

from Bmmm.Analysis.utils import masses, is_pos_def, convert_cov, fix_track, compute_IP3D, p4_with_mass
from Bmmm.Analysis.JpsiChargedCandidate import (
    JpsiChargedCandidate, BachelorTrack, kinfit, LorentzVector,
)
from Bmmm.Analysis.PrimaryVertex import (
    PrimaryVertexRefitMixin, build_beamspot_vertex, build_hybrid_pv,
)

M_PROTON = 0.93827208816   # [GeV]


def rapidity(p4):
    '''Rapidity y = 0.5 ln((E + pz) / (E - pz)); NaN if undefined.'''
    e, pz = p4.energy(), p4.pz()
    if e <= abs(pz):
        return np.nan
    return 0.5 * np.log((e + pz) / (e - pz))


class JpsiPhiCandidate(PrimaryVertexRefitMixin):
    '''Plain python class (as RDsCandidate), so the PV-refit mixin can be a base.'''

    # ------------------------------------------------------------------
    # covariance corrections: not supported for this channel. BaseInspector
    # installs None through these hooks, anything else is refused.
    # ------------------------------------------------------------------
    @classmethod
    def set_cov_scaler(cls, scaler):
        if scaler is not None:
            raise RuntimeError('JpsiPhiCandidate: --cov-scale is not supported')

    @classmethod
    def set_cov_corrector(cls, corrector):
        if corrector is not None:
            raise RuntimeError('JpsiPhiCandidate: --covflow is not supported')

    @classmethod
    def prime_cov_corrector(cls, objs, event=None):
        pass

    # shared helpers, reused verbatim from the J/psi + charged-object candidate
    is_good_vtx          = staticmethod(JpsiChargedCandidate.is_good_vtx)
    refitted_p4          = staticmethod(JpsiChargedCandidate.refitted_p4)
    compute_displacement = JpsiChargedCandidate.compute_displacement

    def __init__(self, jpsi_muons, kaons):
        for obj in list(jpsi_muons) + list(kaons):
            if not hasattr(obj, 'cov'):
                obj.cov = convert_cov(obj.bestTrack().covariance())
                obj.is_cov_pos_def = is_pos_def(obj.cov)

        self.jpsi_muons = sorted(jpsi_muons, key=lambda x: x.pt(), reverse=True)
        self.mu1, self.mu2 = self.jpsi_muons
        # K+ first, then K-: a fixed convention for the per-kaon branches
        self.k1, self.k2 = sorted(kaons, key=lambda x: x.charge(), reverse=True)
        self.muons = self.jpsi_muons   # what the shared helpers call the muons
        # the four tracks are removed from the PV refit
        self.signal_objects = [self.mu1, self.mu2, self.k1, self.k2]

        self.jpsi_p4 = self.mu1.p4() + self.mu2.p4()
        self.phi_p4  = self.k1.p4() + self.k2.p4()
        self._p4     = self.jpsi_p4 + self.phi_p4
        self._charge = int(self.mu1.charge() + self.mu2.charge() + self.k1.charge() + self.k2.charge())

        self.vertex_tree = None
        self.good_vtx    = False

    # ---- composite accessors (raw p4, kaon mass on the tracks) ----------------
    def p4(self):     return self._p4
    def mass(self):   return self._p4.mass()
    def pt(self):     return self._p4.pt()
    def eta(self):    return self._p4.eta()
    def phi(self):    return self._p4.phi()
    def px(self):     return self._p4.px()
    def py(self):     return self._p4.py()
    def pz(self):     return self._p4.pz()
    def energy(self): return self._p4.energy()
    def charge(self): return self._charge

    # ------------------------------------------------------------------
    @staticmethod
    def _track(obj):
        trk = obj.bestTrack()
        return trk if obj.is_cov_pos_def else fix_track(trk)

    def fit(self):
        '''Common 4-track vertex (mu, mu, K, K). Called in build_candidates: a
        candidate without a valid vertex is dropped there.'''
        tracks   = ROOT.std.vector('reco::Track')()
        mass_hyp = ROOT.std.vector('double')()
        for obj, m in ((self.mu1, masses['mu']), (self.mu2, masses['mu']),
                       (self.k1, masses['k']), (self.k2, masses['k'])):
            tracks.push_back(self._track(obj))
            mass_hyp.push_back(m)
        self.vertex_tree = kinfit.Fit(tracks, mass_hyp)
        self.good_vtx = self.is_good_vtx(self.vertex_tree)
        self.vtx_prob_presel = np.nan
        if self.good_vtx:
            self.vertex_tree.movePointerToTheTop()
            v = self.vertex_tree.currentDecayVertex().get()
            self.vtx_prob_presel = stats.chi2.sf(v.chiSquared(), v.degreesOfFreedom())
        return self.good_vtx

    def compute_vtx_quantities(self, vertices, beamspot, pf=None, lost=None):
        # ---- J/psi mass-constrained fit ---------------------------------------
        self.jpsi_vertex_tree = kinfit.Fit2BodyMassConstraint(
            self._track(self.mu1), self._track(self.mu2),
            masses['mu'], masses['mu'], masses['jpsi'])
        self.jpsi_good_vtx = self.is_good_vtx(self.jpsi_vertex_tree)

        self.jpsi_rfp4 = None
        self.mu1.jpsi_rfp4 = self.mu2.jpsi_rfp4 = None
        if self.jpsi_good_vtx:
            t = self.jpsi_vertex_tree
            t.movePointerToTheTop()
            self.jpsi_rfp4 = self.refitted_p4(t.currentParticle())
            t.movePointerToTheFirstChild()
            self.mu1.jpsi_rfp4 = self.refitted_p4(t.currentParticle())
            t.movePointerToTheNextChild()
            self.mu2.jpsi_rfp4 = self.refitted_p4(t.currentParticle())

        # ---- PV: minimum 3D IP of the Bs flight line ---------------------------
        if self.good_vtx:
            self.vertex_tree.movePointerToTheTop()
            sv = self.vertex_tree.currentDecayVertex().get()
            pv_idx, ip_min = -1, np.inf
            for idx, ivtx in enumerate(vertices):
                ip = compute_IP3D(ivtx, sv.position(), self.p4().Vect())
                if ip < ip_min:
                    pv_idx, ip_min = idx, ip
        else:
            pv_idx = min(range(len(vertices)),
                         key=lambda i: abs(self.mu1.bestTrack().dz(vertices[i].position())))
        self.pv_idx = pv_idx
        self.pv     = vertices[pv_idx]
        self.bs     = build_beamspot_vertex(beamspot, self.pv.z())
        self.refit_primary_vertex(beamspot, pf, lost, vertices)
        self.pv_bs  = self.pv_refit if self.pv_refit_valid else build_hybrid_pv(self.bs, self.pv)

        # ---- displacement / pointing (Bs vertex and J/psi vertex) --------------
        self.compute_displacement(self.vertex_tree, self.good_vtx, self, prefix='')
        jpsi_ref = self.jpsi_rfp4 if self.jpsi_rfp4 is not None else self.jpsi_p4
        self.compute_displacement(self.jpsi_vertex_tree, self.jpsi_good_vtx, jpsi_ref, prefix='jpsi_')

        # ---- refitted momenta from the 4-track vertex --------------------------
        self.rfp4 = None
        for obj in self.signal_objects:
            obj.rfp4 = None
        if self.good_vtx:
            t = self.vertex_tree
            t.movePointerToTheTop()
            self.rfp4 = self.refitted_p4(t.currentParticle())
            t.movePointerToTheFirstChild()
            for i, obj in enumerate(self.signal_objects):
                if i:
                    t.movePointerToTheNextChild()
                obj.rfp4 = self.refitted_p4(t.currentParticle())

        # ---- J/psi-constrained Bs momentum ---------------------------------------
        self.jc_p4 = (self.jpsi_rfp4 + self.phi_p4) if self.jpsi_rfp4 is not None else None

        # ---- proper decay length --------------------------------------------------
        self.ct = np.nan
        if self.good_vtx and self.p4().P() > 0:
            self.ct = self.lxyz.value() * self.mass() / self.p4().P()

        for obj in self.signal_objects:
            obj.pv = self.pv
            obj.bs = self.bs

    # ------------------------------------------------------------------
    # reflections: one kaon re-assigned
    # ------------------------------------------------------------------
    def _swap(self, which, mass):
        '''(K K) and (J/psi K K) p4 with kaon `which` (1 or 2) given `mass`.'''
        a, b = (self.k1, self.k2) if which == 1 else (self.k2, self.k1)
        pa = p4_with_mass(a, mass, root_type=1)
        hh = pa + b.p4()
        jp = self.jpsi_rfp4 if self.jpsi_rfp4 is not None else self.jpsi_p4
        return hh, jp + hh

    def kpi_mass(self, which):   return self._swap(which, masses['pi'])[0].mass()
    def jpsi_kpi_mass(self, which): return self._swap(which, masses['pi'])[1].mass()
    def pk_mass(self, which):    return self._swap(which, M_PROTON)[0].mass()
    def jpsi_pk_mass(self, which):  return self._swap(which, M_PROTON)[1].mass()

    def max_dz(self):
        objs = self.signal_objects
        dz = [o.bestTrack().dz(self.pv.position()) for o in objs]
        return max(dz) - min(dz)
