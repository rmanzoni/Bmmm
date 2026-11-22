# Bs -> J/psi(-> mu mu) phi(-> K K) selection for the 2018 B-parking ntuple.
#
# The muon side is the RJpsi/J/psi + track one (shared muon selection in
# BaseInspector, medium + PF + global muons, J/psi from two OS muons), so the
# J/psi side is selected exactly as in the B+ -> J/psi K+ ntuple. The two kaon
# tracks reuse the jpsi_tk bachelor-track quality, with the preselection ideas of
# the old Run 3 2mu2k inspector (test/b4m/inspector_b2m2k_analysis.py): tracks
# close to the dimuon in dR and in dz, OS pair in a phi window, anti-overlap with
# the muons, common 4-track vertex required.
#
# Windows are deliberately LOOSER than an analysis selection, to keep sidebands
# for the background model of the per-bin m(J/psi K K) fits:
#   m(mu mu)  within 150 MeV of the J/psi
#   m(K K)    within  25 MeV of the phi
#   m(J/psi K K) (J/psi-mass-constrained) in [4.90, 5.90] GeV

from copy import copy
from Bmmm.Analysis.JpsiChargedCuts import cuts as _shared_cuts

# a NEW dict: importing this module must not touch the shared cuts dict that the
# Run 3 ntuplizers (J/psi mu, J/psi + track) read
cuts = {'jpsi_phi': copy(_shared_cuts['rjpsi'])}

# ---- J/psi --------------------------------------------------------------------
cuts['jpsi_phi']['jpsi_mass_window'] = 0.15   # [GeV] |m(mu mu) - m(J/psi)|

# ---- kaon tracks (packedPFCandidates + lostTracks) ----------------------------
cuts['jpsi_phi']['k_pt']          = 0.8     # [GeV]
cuts['jpsi_phi']['k_eta']         = 2.5
cuts['jpsi_phi']['k_dxy']         = 2.0     # [cm], wrt the track's own reference point
cuts['jpsi_phi']['k_dz']          = 20.0    # [cm]
cuts['jpsi_phi']['k_dr_mu']       = 0.01    # same-charge overlap removal vs a J/psi muon
cuts['jpsi_phi']['k_dr_jpsi']     = 1.5     # max dR(track, dimuon)
cuts['jpsi_phi']['k_dz_presel']   = 0.5     # [cm] |dz(track)| wrt the PV closest in z to the leading muon

# ---- phi and Bs -----------------------------------------------------------------
cuts['jpsi_phi']['phi_mass_window'] = 0.025  # [GeV] |m(K K) - m(phi)|
cuts['jpsi_phi']['min_mass']        = 4.90   # [GeV] J/psi-constrained m(mu mu K K)
cuts['jpsi_phi']['max_mass']        = 5.90   # [GeV]
cuts['jpsi_phi']['max_dz']          = 1.0    # [cm] max mutual dz of the 4 tracks wrt the chosen PV
