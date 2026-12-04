// SigmaMKKPi.h -- per-candidate mass uncertainty sigma(m) of a multi-track candidate.
//
// Header-only, C++14, no ROOT/CMSSW dependency. See the note
// "Per-candidate mass uncertainty sigma(m_KKpi)" for derivation and validation.
//
//   sigma^2(m) = sum_i J_i C_i J_i^T,   J_i = dm/d(q/p, lambda, phi)_i
//
// Inputs per track: calibrated (pt, eta, phi), charge, mass hypothesis, and the 3x3 block
// of the track covariance in (q/p, lambda, phi) -- in CMSSW: reco::Track::covariance(i, j)
// with i, j in {reco::TrackBase::i_qoverp, i_lambda, i_phi} = {0, 1, 2}.
//
// Usage, per candidate:
//   1. for each track: applyScale(t, f)       // f = p'/p from the momentum calibration
//   2. for each track: addCalibration(t, cal) // same call in data and MC
//   3. double m, s = sigmaMass(tracks, &m);
#pragma once
#include <array>
#include <cmath>
#include <vector>

namespace sigmam {

struct Track {
  double pt, eta, phi;   // GeV, -, rad (after the momentum-scale correction)
  int charge;            // +1 / -1
  double mass;           // mass hypothesis, GeV
  double cov[3][3];      // covariance of (q/p, lambda, phi); units GeV^-2, rad^2, mixed
};

// Calibration resolution term: sigma_p/p = sqrt(a(|eta|)^2 + (c pT)^2).
// Defaults: R(Ds) track calibration v3. Check against the calibration JSON in use.
struct Calibration {
  std::array<double, 2> etaEdges{{0.7, 1.2}};
  std::array<double, 3> a{{std::sqrt(9.8e-6), std::sqrt(10.6e-6), 0.0}};
  double c = std::sqrt(8.6e-8);  // GeV^-1
  double relWidth(double pt, double eta) const {
    const double ae = std::fabs(eta);
    const int r = ae < etaEdges[0] ? 0 : (ae < etaEdges[1] ? 1 : 2);
    return std::sqrt(a[r] * a[r] + c * c * pt * pt);
  }
};

// Momentum-scale correction p -> f p at fixed direction.
// q/p -> (q/p)/f, so the q/p row and column of the covariance scale by 1/f.
inline void applyScale(Track& t, double f) {
  t.pt *= f;
  for (int k = 0; k < 3; ++k) {
    t.cov[0][k] /= f;
    t.cov[k][0] /= f;
  }
}

// Add the resolution the covariance is missing: C(q/p,q/p) += (sigma_rel |q/p|)^2.
// Uses only reconstructed quantities, so it is applied identically in data and MC.
inline void addCalibration(Track& t, const Calibration& cal) {
  const double p = t.pt * std::cosh(t.eta);
  const double s = cal.relWidth(t.pt, t.eta) / p;
  t.cov[0][0] += s * s;
}

// Returns sigma(m) in GeV; writes the mass to *mOut if given.
inline double sigmaMass(const std::vector<Track>& trks, double* mOut = nullptr) {
  const size_t n = trks.size();
  std::vector<std::array<double, 3>> p3(n);
  std::vector<double> En(n);
  double E = 0, P[3] = {0, 0, 0};
  for (size_t i = 0; i < n; ++i) {
    const Track& t = trks[i];
    p3[i] = {t.pt * std::cos(t.phi), t.pt * std::sin(t.phi), t.pt * std::sinh(t.eta)};
    const double p2 = p3[i][0] * p3[i][0] + p3[i][1] * p3[i][1] + p3[i][2] * p3[i][2];
    En[i] = std::sqrt(p2 + t.mass * t.mass);
    E += En[i];
    for (int k = 0; k < 3; ++k) P[k] += p3[i][k];
  }
  const double m2 = E * E - P[0] * P[0] - P[1] * P[1] - P[2] * P[2];
  const double m = m2 > 0 ? std::sqrt(m2) : 0.0;
  if (mOut) *mOut = m;
  if (m <= 0) return 0.0;

  double var = 0;
  for (size_t i = 0; i < n; ++i) {
    const Track& t = trks[i];
    double g[3];  // dm/dp_vec = (E p_i / E_i - P) / m
    for (int k = 0; k < 3; ++k) g[k] = (E * p3[i][k] / En[i] - P[k]) / m;
    const double p = t.pt * std::cosh(t.eta);
    const double sl = std::tanh(t.eta), cl = 1.0 / std::cosh(t.eta);  // sin, cos of lambda
    const double cp = std::cos(t.phi), sp = std::sin(t.phi);
    const double gp = g[0] * p3[i][0] + g[1] * p3[i][1] + g[2] * p3[i][2];
    const double J[3] = {
        -t.charge * p * gp,                                   // dm/d(q/p)
        p * (-sl * cp * g[0] - sl * sp * g[1] + cl * g[2]),   // dm/dlambda
        t.pt * (-sp * g[0] + cp * g[1])};                     // dm/dphi
    for (int a = 0; a < 3; ++a)
      for (int b = 0; b < 3; ++b) var += J[a] * t.cov[a][b] * J[b];
  }
  return var > 0 ? std::sqrt(var) : 0.0;
}

}  // namespace sigmam
