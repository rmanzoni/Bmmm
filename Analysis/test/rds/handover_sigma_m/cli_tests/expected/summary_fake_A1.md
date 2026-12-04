# sigma(m_KKpi) tests: summary

Pass criteria are the proposals of the note, not established thresholds.

| test | assumption / purpose | key numbers | pass |
|---|---|---|---|
| T0a | A1, track pulls (MC) | max abs(width-1) over bins with N>500: 0.124; phi bending sign + | **NO** |
| T0b | A2, reported widths data/MC | max abs(ratio-1): 0.003 | yes |
| T1 (data) | Jacobian | max rel err 7.7e-08 | yes |
| T1 (mc_uncal) | Jacobian | max rel err 1.2e-07 | yes |
| T2 (reference momenta) | A1, mass pull, uncalibrated MC | pull width 1.127 +- 0.002, max decile dev 0.165, N=299981 | **NO** |
| T2 (vertex momenta) | A1, mass pull, uncalibrated MC | pull width 1.089 +- 0.002, max decile dev 0.108, N=299981 | **NO** |
| T3 (reference momenta) | calibration term, calibrated MC | pull width 1.118 +- 0.002, max decile dev 0.146, N=299984 | **NO** |
| T3 (vertex momenta) | calibration term, calibrated MC | pull width 1.082 +- 0.002, max decile dev 0.105, N=299984 | **NO** |
| T4 | A2, A3, all: data | mean double ratio 1.002 +- 0.005; per decile: 1.004, 1.010, 1.025, 1.002, 1.003, 0.975, 1.003, 0.990, 1.008, 0.995; chi2 4.8/10 | yes |
| T5 | categories, data vs MC | chi2 11.3/9, p=0.26 | yes |

How to read it:
- T2/T3 fail with reference momenta but pass with vertex momenta, and the pull grows with the Ds flight (results.json, lxy_bins): track bending between the decay vertex and the reference point, not covariance.
- T0a/T2/T3 fail but T4/T5 pass: A1 (MC covariance not honest). T4/T5 cannot see A1, because data and MC share the error.
- T0b fails, T4 mean double ratio below 1: A2 (data reports a different covariance than MC).
- T4 mean double ratio above 1 with T0a, T0b, T3 passing: A3 (data angular or other resolution not in sigma_cal).

Details: results.json. Plots: *.png in this folder.
