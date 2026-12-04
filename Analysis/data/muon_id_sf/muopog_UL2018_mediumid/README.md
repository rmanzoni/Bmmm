# Muon medium ID scale factors, UL2018 (Muon POG), added 4 Dec 2026

Copied from `/cvmfs/cms.cern.ch/rsync/cms-nanoAOD/jsonpog-integration/POG/MUO/2018_UL/` (cvmfs timestamp 24 Sep 2025):

| file | md5 (gz) | used correction | range used |
|---|---|---|---|
| `muopog_UL2018_muon_JPsi.json.gz` (= muon_JPsi.json.gz, J/psi TnP) | f32163c39bbbab45ecfb06085cef1dcb | `NUM_MediumID_DEN_TrackerMuons` | pT < 30 GeV |
| `muopog_UL2018_muon_Z.json.gz` (= muon_Z.json.gz, Z TnP) | 6dc5bb5d8d92ab311413176b3a471bde | `NUM_MediumID_DEN_TrackerMuons` | pT >= 30 GeV |

Inputs (correctionlib): |eta|, pT, "nominal" / "systup" / "systdown". Binning |eta| 0-0.9-1.2-2.1-2.4; JPsi pT 2...30-inf,
Z pT 15...inf. The JPsi last bin (30-inf) has 10-40% errors, hence the switch to Z at 30 GeV (POG: low-pt map below 30 GeV).
Our selection: medium ID AND global muon, pT > 7, |eta| < 1.5 (trigger). No POG SF exists for the extra isGlobal on top of
medium, nor for the tracker-muon reconstruction (DEN_TrackerMuons) at low pT; both are taken as 1.
Applied offline with `test/rds/plots/muid_weight.py` (RDS_MUIDSF in samples_rds.py, norm_fit.py --muidsf), from
mu_pt_raw (uncalibrated pT, as the TnP probes) and mu_eta. Typical SF 0.98-1.01.
