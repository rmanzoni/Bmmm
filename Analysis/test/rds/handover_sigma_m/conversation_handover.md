# Context for the CLI session (summary of the claude.ai conversation, 5 Nov 2026)

Written by Claude as a summary; the raw chat is not exported from that session.

- Topic: per-candidate mass uncertainty sigma(m_KKpi) for the R(Ds) analysis (2018 BParking), used to sort candidates into resolution categories.
- Definition: first-order propagation of the three track covariances in (q/p, lambda, phi), plus the calibration resolution term sigma_cal = sqrt(a(|eta|)^2 + (c pT)^2) added to C(q/p,q/p) in data and MC alike (v3 calibration values).
- Key point: data is never smeared; its momenta already carry the true resolution but its covariance does not. Toy: pull width 1.050 without the term (up to 1.095 in the best-resolution decile), 0.999 with it.
- Toy results (note, Sec. 3–4): pion q/p gives 73% of sigma^2(m); linear propagation exact to 1e-4; 51% of candidates change sigma decile if data and MC use different definitions.
- Implementation: `SigmaMKKPi.h`, agrees with the independent Python toy to 5e-13 on 1000 test vectors.
- Not yet done: tests T0a, T0b, T1–T5 on the real ntuples. `cli_tests/` has the script, the instructions and a dry run on fake ntuples with known answers.
- Found on the toy (6 Nov): tracks bend between the Ds decay vertex and their reference point; with a rough flight model this raises the mass pull width from 1.00 to about 1.04 when the mass uses reference-point momenta. Not in the covariance. T2/T3 are therefore run with reference and with vertex-refitted momenta, and binned in the Ds flight distance.
- References kept: Lista arXiv:1405.3402 (error propagation); LHCb EPJC 77 (2017) 161, arXiv:1612.06764 (MC track momenta smeared to match data); internal track-calibration v3 note.
