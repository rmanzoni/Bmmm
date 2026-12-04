# Instructions for Claude CLI: validate sigma(m_KKpi) on the R(Ds) samples at PSI

You are working for Ric (CMS, R(Ds(*)) analysis with the 2018 BParking dataset). Your job is to run the
validation tests of the per-candidate mass uncertainty sigma(m_KKpi) on the real data and MC samples and to
report the results. You are not asked to improve the method, change the analysis, or fix anything.

Read this whole file before running anything. Then read the note `../sigma_m_note.pdf`: Section 1
(assumptions A1–A3), Section 5 (calibration term), Section 6 (implementation), Section 7 (tests).

## 0. Ground rules

1. Do not change the definition of sigma(m) (note, Sec. 2 and 6) or the pass criteria. If a test fails,
   report it with its numbers. Do not tune, rescale, or select to make a test pass.
2. Do not modify the analysis code, the ntuplizer, or any production. Do not submit production jobs. If a
   needed branch is missing, stop at that point and report (Section 3).
3. Do not commit or push to any repository unless Ric asks.
4. Work in one folder, e.g. `~/sigma_m_validation/`. Keep a `commands.log` with every command you run and
   its purpose.
5. If something in this file contradicts what you find in the code or the files, trust what you find, and
   say so in the report.
6. When a step says "ask Ric", ask and wait; do not guess sample paths or branch meanings.

## 1. What is in this folder

| file | purpose |
|---|---|
| `sigma_m_tests.py` | runs all tests from one JSON config; writes `results.json`, `summary.md`, plots |
| `config_template.json` | config for the real samples, with every field explained; fill it in |
| `config_fake.json` | config for the fake ntuples (dry run) |
| `make_fake_ntuples.py` | builds fake ntuples from the toy of the note, optionally with one assumption broken |
| `expected/summary_fake_*.md` | what the dry run must reproduce (clean, and with A1, A2, A3 broken) |

The tests:

| test | checks | sample |
|---|---|---|
| T0a | A1: MC covariance is honest, track by track ((reco − gen)/sigma for q/p, lambda, phi) | MC, uncalibrated, truth-matched |
| T0b | A2: data reports the same covariance as MC for the same track | data vs MC uncalibrated |
| T1 | the Jacobian (algebra) | data, MC |
| T2 | A1 at the mass: pull (m − m_gen)/sigma(m) | MC, uncalibrated, truth-matched |
| T3 | calibration term matches the MC smearing | MC, calibrated, truth-matched |
| T4 | everything, on data: Ds peak core width / predicted sigma(m) per sigma(m) decile, divided by the same ratio in calibrated MC | data, MC calibrated (all candidates) |
| T5 | categories mean the same in data and MC: signal fraction per sigma(m) decile | data, MC calibrated |

T2 and T3 are run twice: with the track momenta used for the analysis mass ("reference" momenta, quoted near
the PV) and, if available, with daughter momenta refitted at the Ds vertex ("vertex" momenta). The reason:
tracks bend in the 3.8 T field between the Ds decay vertex and the PV. That changes the mass computed from
reference-point momenta, and the covariance knows nothing about it. In the toy this alone raises the pull
width from 1.00 to about 1.04, with a strong rise in the pull width for long Ds flight distances.

## 2. Find the inputs (discovery)

Find, and write down for the report:

1. **Samples.** Paths of (a) data, (b) signal MC without the momentum calibration, (c) signal MC with the
   calibration. (b) and (c) may be the same files with the calibration stored as separate branches or as a
   per-track factor; find out. Look in the analysis repositories (skim `config.py` files, submitter scripts,
   Slurm/CRAB outputs) and on `/pnfs/psi.ch/cms/...` or the T3 scratch areas. If not found in 10 minutes,
   ask Ric.
2. **How to read them.** Local mount (`/pnfs/...`) or xrootd through the PSI T3 door (take the current
   host name from the T3 documentation or from the existing analysis scripts). For xrootd with uproot:
   `pip install --user fsspec-xrootd`.
3. **Branches.** `python3 sigma_m_tests.py --config config.json --list-branches mc_uncal` (after filling
   the sample paths). Then read the ntuplizer code (e.g. `RDsBranches.py`, `RDsCandidate.py`,
   `TrackMomentumCalib.py`, `RDsGenHistory.py`) to answer, with file and line references:
   - Q1. Which branches hold pt, eta, phi, charge of K1, K2, pi, and are these the momenta used for the
     analysis m(KKpi) category variable? Which branch is that mass?
   - Q2. Is the track covariance stored? Which branches are the (q/p, lambda, phi) block? In which order
     and units (CMS: q/p in 1/GeV, angles in rad)?
   - Q3. MC: are the stored momenta calibrated? Is the per-track factor f = p'/p (or the random number z)
     stored? Is the stored covariance that of the track before or after the calibration (look for a q/p
     row/column scaling by 1/f)? This sets `mc_cal_cov_is_of_uncorrected_track`.
   - Q4. Are daughter momenta refitted at the unconstrained Ds vertex stored (e.g. a `free_` fit scheme with
     `*_rf_*` branches)? Use the fit WITHOUT mass constraint.
   - Q5. MC: generator momentum (pt, eta, phi) of each matched particle, generator production vertex
     (x, y) of the matched particles, the generator Ds transverse decay length, the PV position branches,
     and the truth-matching variable.
   - Q6. The analysis preselection, as an expression on branches.
   - Q7. Which calibration JSON was applied to the MC, and its hadron resolution parameters a(|eta|) per
     region and c (sigma_p/p = sqrt(a^2 + (c pT)^2)). If the JSON has separate muon terms, use the hadron ones.
   - Q8. The m(KKpi) window of the ntuples.
4. **Fill `config.json`** from `config_template.json`. Notes:
   - Set unavailable optional branches (`gen_vertex`, `vertex_momenta`, `gen_flight_lxy`, `calib_factor`,
     `analysis_mass`) to `null`. The script then skips the parts that need them.
   - T4/T5 mass window and sidebands: keep away from the D+ -> phi pi peak at 1.869 GeV and from the
     localised excess at 2.010–2.022 GeV seen in data (unidentified; it must not enter a sideband). The
     template defaults assume a window of at least 1.895–2.060 GeV; for the old ntuples (m(Ds) ± 60 MeV)
     use the values written in the template comment and say so in the report.
5. `python3 sigma_m_tests.py --config config.json --check-config` must print OK for all three samples.

## 3. If a required branch is missing

Required: the track momenta and charges, the six covariance elements, and, for MC, the generator momenta and
truth matching. If the covariance or the generator momenta are missing, stop and report to Ric what is
missing, and propose (do not apply) the ntuplizer change. In PyROOT, for a `pat::PackedCandidate cand` with
`cand.hasTrackDetails()`:

```python
trk = cand.pseudoTrack()           # reco::Track; parameters at its reference point
cov = trk.covariance()             # 5x5, order (q/p, lambda, phi, dxy, dsz)
for (i, j, name) in ((0, 0, "qoverp_qoverp"), (0, 1, "qoverp_lambda"), (0, 2, "qoverp_phi"),
                     (1, 1, "lambda_lambda"), (1, 2, "lambda_phi"), (2, 2, "phi_phi")):
    branches[f"{prefix}_cov_{name}"] = cov(i, j)
```

Store the covariance of the track before the calibration, plus the factor f per track, so both
conventions can be reconstructed later. Also propose storing the generator production vertex of each
matched particle and the PV x, y if missing (needed for the phi part of T0a).

## 4. Run

All commands from this folder; Python 3.8+ with numpy, scipy, matplotlib, uproot
(`pip install --user uproot scipy matplotlib` if missing).

1. **Dry run on fake ntuples** (about 1 minute). This checks the environment and the script.
   ```
   python3 make_fake_ntuples.py fake_ok
   sed "s#FAKEDIR#$PWD/fake_ok#; s#OUTDIR#$PWD/res_fake_ok#" config_fake.json > cfg_fake_ok.json
   python3 sigma_m_tests.py --config cfg_fake_ok.json
   diff res_fake_ok/summary.md expected/summary_fake_ok.md
   ```
   The summary must match `expected/summary_fake_ok.md` (identical, or numbers within ±0.005 if library
   versions differ). Repeat with `--fail A2` (folder `fake_A2`) and compare with
   `expected/summary_fake_A2.md`. If either differs beyond that, stop and report.
2. **Quick look on the real samples**, small statistics:
   `python3 sigma_m_tests.py --config config.json --max 200000`
   Check the sanity items of Section 5 before going on.
3. **Full run**: `python3 sigma_m_tests.py --config config.json`
   Measured on the dry run: peak memory about 0.85 kB per loaded candidate, and calibrated MC is loaded
   twice (truth-matched for T3/T5, all candidates for T4). With the template default of 1M candidates per
   sample that is about 4 GB and a few minutes. 1M candidates give a statistical precision of 0.001 on a
   pull width (1.17/sqrt(N)), enough for every test. If the interactive node is too small, run as a Slurm
   job on the PSI T3 or lower `max_candidates`.

## 5. Sanity checks before interpreting

1. T1 passes for data and MC.
2. `results.json` → `T2.analysis_mass_check`: the mass recomputed from the configured momenta agrees with
   the analysis mass branch (median difference below 0.1 MeV). If not, the configured momenta are not the
   ones of the analysis mass: fix the config (Q1) before interpreting anything.
3. T0a: the q/p and lambda pulls do not depend on the generator vertex. The bending correction for phi
   picks a sign; physically it should be "+" (results.json `T0a.phi_bending_sign`) and the corrected phi
   pulls should be much closer to 1 than `phi_raw` at low pT. If not, report it (reference point or
   convention differs from the assumption).
4. `T4_peaks.png`: in every decile the red background curve follows the sidebands and the peak is
   inside the signal region. If the peak extends beyond the signal region in the widest deciles, widen
   `signal_region` (keep it inside the window and away from the sidebands) and rerun.
5. T5 with an MC kinematic weight: if the analysis reweights MC kinematics (pT, eta) for data/MC
   agreement, put that weight expression in `samples.mc_cal.t5_weight` and run T5 both with and without it.

## 6. How to read the results

Use the reading guide at the end of `summary.md`. In short, from the toy (note, Sec. 1) and the dry runs:

| pattern | meaning |
|---|---|
| all pass (vertex momenta) | A1–A3 hold to the tested precision |
| T2/T3 fail with reference momenta, pass with vertex momenta; pull rises with Ds flight | track bending between the Ds vertex and the reference point; the covariance is fine. Consequence for the analysis: sigma(m) of the reference-point mass misses this term |
| T0a, T2, T3 fail; T4, T5 pass | A1 fails: the MC covariance is not honest. T4/T5 cannot see it. In the fake with A1 broken by 10%: T2 vertex 1.089 |
| T0b fails; T4 mean double ratio below 1; T5 fails | A2 fails: data reports a different covariance than MC. Fake, 10%: T0b 0.100, T4 0.928 |
| T4 mean double ratio above 1, T0a/T0b/T3 pass | A3 fails: data has extra resolution not in sigma_cal (e.g. angles). Fake, 20% worse angles: 1.019 |

Report what you see; do not go beyond these interpretations without saying it is your own reading.

## 7. Report

Write `REPORT.md` in the results folder and give Ric its path. Contents, in this order:

1. One paragraph: which tests pass, which fail, and the reading from Section 6.
2. Samples: paths, number of candidates used per sample, selection and truth expressions.
3. Answers to Q1–Q8 with file:line references, and the final `config.json` (inline).
4. Dry-run result (match or not).
5. `summary.md` (inline), then per test the key numbers from `results.json` with N and statistical
   precision, and the plot file names. For T0a give the table of pull widths per (pT, |eta|) bin for kaons
   and pions; for T2/T3 the decile and L_xy tables for both momentum variants; for T4 the per-decile table
   for data and MC and the mean double ratio.
6. Anything unexpected, and any place where you had to make a choice (with the alternative).
7. `commands.log`.
