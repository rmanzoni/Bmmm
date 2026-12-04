# Source check: propagation of track uncertainty (5 November 2026)

Each source was checked for whether it discusses propagation of track (or momentum) uncertainty to a derived quantity such as an invariant mass.

| Source | How checked | Propagation of track uncertainty discussed? |
|---|---|---|
| CMS, Description and performance of track and primary-vertex reconstruction with the CMS tracker, arXiv:1405.6569 | Abstract only; full text not retrieved | Not determined |
| Frühwirth, Application of Kalman filtering to track and vertex fitting, NIM A262 (1987) 444, DOI 10.1016/0168-9002(87)90887-4 | Reference confirmed; no text retrieved | Not determined |
| Prokofiev and Speer, CMSSW KinematicFit, MassKinematicConstraint.h | Code header read | Partly: defines a mass constraint on one track; no covariance propagation in the header; publication not retrieved |
| Lista, Probability and Statistics for Particle Physicists, arXiv:1405.3402 | Full text, Sec. 3.3.2 | Yes, in general form: error propagation with covariance terms. Not about tracks. |
| KinFit, arXiv:2308.09575 | Full text | Partly: covariance updated within the fit and under mass constraints; no daughter-to-invariant-mass propagation |
| LHCb, Measurement of the phase difference in B+ -> K+ mu+ mu- (LHCb-PAPER-2016-045), arXiv:1612.06764 | Full text | Principle only: Sec. 2 says the momentum of each simulated track is smeared to match the data mass resolution. No per-candidate propagation. Note: LHCb, not CMS. |
| CMS, X(5568) search in B_s pi, arXiv:1712.06144 | Full text | No: resolution from a data fit and from simulation |
| Barlow and Beeston, Comput. Phys. Commun. 77 (1993) 219 | Treatment verified via arXiv:1902.08831, Sec. 2.2.1 | No: finite MC statistics in template fits |
| PDG review "Statistics" | Not retrievable (not on allowlist) | Not checked; use Lista instead |

Conclusion: no verified source performs the per-candidate propagation of track covariance to an invariant mass. The formula is standard linear error propagation (Lista). The principle "smear simulation to match data" is supported by the LHCb paper. The CMS tracker paper could not be read; it is the most likely place for track covariance discussion. CMS internal notes were not searched.
