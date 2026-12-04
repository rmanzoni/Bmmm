# sigma(m_KKpi) tests: summary

Pass criteria are the proposals of the note, not established thresholds.

| test | assumption / purpose | key numbers | pass |
|---|---|---|---|
| T0a | A1, track pulls (MC) | max abs(width-1) over bins with N>500: 0.029; phi bending sign + | yes |
| T0b | A2, reported widths data/MC | max abs(ratio-1): 0.003 | yes |
| T1 (data) | Jacobian | max rel err 9.4e-08 | yes |
| T1 (mc_uncal) | Jacobian | max rel err 1.1e-07 | yes |
| T2 (reference momenta) | A1, mass pull, uncalibrated MC | pull width 1.040 +- 0.002, max decile dev 0.084, N=299983 | **NO** |
| T2 (vertex momenta) | A1, mass pull, uncalibrated MC | pull width 1.001 +- 0.002, max decile dev 0.022, N=299983 | yes |
| T3 (reference momenta) | calibration term, calibrated MC | pull width 1.038 +- 0.002, max decile dev 0.066, N=299985 | **NO** |
| T3 (vertex momenta) | calibration term, calibrated MC | pull width 1.001 +- 0.002, max decile dev 0.024, N=299985 | yes |
| T4 | A2, A3, all: data | mean double ratio 1.019 +- 0.005; per decile: 1.018, 1.033, 1.032, 1.018, 1.028, 0.994, 1.023, 1.007, 1.015, 1.024; chi2 17.0/10 | **NO** |
| T5 | categories, data vs MC | chi2 14.2/9, p=0.12 | yes |

How to read it:
- T2/T3 fail with reference momenta but pass with vertex momenta, and the pull grows with the Ds flight (results.json, lxy_bins): track bending between the decay vertex and the reference point, not covariance.
- T0a/T2/T3 fail but T4/T5 pass: A1 (MC covariance not honest). T4/T5 cannot see A1, because data and MC share the error.
- T0b fails, T4 mean double ratio below 1: A2 (data reports a different covariance than MC).
- T4 mean double ratio above 1 with T0a, T0b, T3 passing: A3 (data angular or other resolution not in sigma_cal).

Details: results.json. Plots: *.png in this folder.
