// test_sigma.cc -- checks SigmaMKKPi.h against the reference values in test_vectors.csv.
// Build: g++ -std=c++14 -O2 -Wall test_sigma.cc -o test_sigma
// Run:   ./test_sigma test_vectors.csv
#include <algorithm>
#include <cmath>
#include <cstdio>
#include <fstream>
#include <sstream>
#include <string>
#include <vector>

#include "SigmaMKKPi.h"

int main(int argc, char** argv) {
  if (argc < 2) { std::fprintf(stderr, "usage: %s test_vectors.csv\n", argv[0]); return 2; }
  std::ifstream in(argv[1]);
  std::string line;
  std::getline(in, line);  // header
  sigmam::Calibration cal;
  double maxM = 0, maxR = 0, maxC = 0;
  int n = 0;
  while (std::getline(in, line)) {
    std::vector<double> v;
    std::stringstream ss(line);
    std::string tok;
    while (std::getline(ss, tok, ',')) v.push_back(std::stod(tok));
    std::vector<sigmam::Track> trks(3);
    for (int i = 0; i < 3; ++i) {
      const double* x = &v[11 * i];
      sigmam::Track& t = trks[i];
      t.pt = x[0]; t.eta = x[1]; t.phi = x[2]; t.charge = (int)std::lround(x[3]); t.mass = x[4];
      const double c[6] = {x[5], x[6], x[7], x[8], x[9], x[10]};
      t.cov[0][0] = c[0]; t.cov[0][1] = t.cov[1][0] = c[1]; t.cov[0][2] = t.cov[2][0] = c[2];
      t.cov[1][1] = c[3]; t.cov[1][2] = t.cov[2][1] = c[4]; t.cov[2][2] = c[5];
    }
    double m;
    const double sRep = sigmam::sigmaMass(trks, &m);
    for (auto& t : trks) sigmam::addCalibration(t, cal);
    const double sCal = sigmam::sigmaMass(trks);
    maxM = std::max(maxM, std::fabs(m - v[33]) / v[33]);
    maxR = std::max(maxR, std::fabs(sRep - v[34]) / v[34]);
    maxC = std::max(maxC, std::fabs(sCal - v[35]) / v[35]);
    ++n;
  }
  std::printf("candidates %d\nmax relative difference: m %.2e  sigma(reported) %.2e  sigma(with cal) %.2e\n",
              n, maxM, maxR, maxC);
  const bool ok = maxM < 1e-9 && maxR < 1e-9 && maxC < 1e-9;
  std::printf("%s\n", ok ? "PASS" : "FAIL");
  return ok ? 0 : 1;
}
