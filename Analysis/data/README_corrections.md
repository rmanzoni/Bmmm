# Corrections used by the R(Ds) ntuples (2018 B-parking, UL MC)

Every correction is MC only; data are never corrected. Each one is a
directory with the payload the ntuplizer reads, the code that derived or
applies it, and its provenance. Plots, fit caches and ROOT files stay out of
git (`.gitignore`); they are on disk at PSI only.

| correction | ntuplizer option | payload | applied to |
|---|---|---|---|
| track momentum scale + smearing (momcal v4b) | `--trk-calib` | `trkcalib/RDs_2018BParking_trkcalib_v4b_base_laptop/rds_trkcalib_RDs_2018BParking_trkcalib_v4b_base_laptop.json` (applier: `applier/python/rds_trkcalib.py` of the same directory) | kaons, pion (`kind=hadron`), muon (`kind=muon`), before combinatorics and fits |
| muon sigma_dxy quantile morph | `--cov-scale ... --cov-scale-muon-only` | `impact_parameter_quantile_morph/dxy_morphing/sigma_dxy_morph_splot_fixed_muonid_fixed_decay_length.json` (correctionlib, `mu_bs_dxy_e_morph`) | muon track covariance (dxy), before the fits |
| muon trigger scale factors | `--trig-sf` | `bparking_trigger_sf/scale_factors.json`, map `pt_vs_dxy_sig` (derived by `efficiency_sf_splot.py`) | per-candidate weight branches `mu_trig_sf{,_up,_dn,_inrange}` |
| muon trigger scale factors, HLT_Mu7_IP4 Run 2018D (4 Dec 2026, by Ric) | offline: `RDS_TRIGSF` (stacks), `norm_fit.py --trigsf` | `bparking_trigger_sf/hlt_mu7_ip4_2018D/scale_factors_hlt_mu7_ip4_2018D.json`, map `pt_vs_dxy_sig` (+ `efficiency_{data,mc}_hlt_mu7_ip4_2018D.json`) | per-candidate weight from `mu_pt_raw`, `\|mu_bs_dxy_sig\|` (`test/rds/plots/trigsf_weight.py`, same lookup as `TriggerScaleFactors.py`; replaces the Sep 2026 map in `mu_trig_sf`) |
| muon medium ID scale factors, Muon POG UL2018 (4 Dec 2026) | offline: `RDS_MUIDSF` (stacks), `norm_fit.py --muidsf` | `muon_id_sf/muopog_UL2018_mediumid/` (`NUM_MediumID_DEN_TrackerMuons`: JPsi map pT < 30 GeV, Z map above; README there) | per-candidate weight from `mu_pt_raw`, `\|mu_eta\|` (`test/rds/plots/muid_weight.py`); isGlobal and tracker-muon reco: no SF (1) |
| pileup | (offline) | not yet: `nti` is stored in both trees | |

Also offline: B lifetime reweighting from `gen_bs_ct` (event, signal decay)
and `gen_ds_b_ct`, `gen_mu_b_ct` (candidate, the b hadron the Ds / the muon
comes from; with `gen_ds_b_pdgid`, `gen_mu_b_pdgid`). For a KKπ from another
charm hadron (D⁺, D⁰, Λc, ... in Hb and QCD) use `gen_charm_b_ct`,
`gen_charm_b_pdgid`.

Production recipe: the `rds-production` Claude skill and
`test/rds/submitter_rds_slurm.py`.
