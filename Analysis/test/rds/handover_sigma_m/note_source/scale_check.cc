// applyScale keeps the relative q/p width and the correlation coefficients unchanged.
#include <cstdio>
#include <cmath>
#include "SigmaMKKPi.h"
int main(){
  sigmam::Track t{3.0,0.4,0.2,1,0.13957,{{1e-6,2e-8,3e-8},{2e-8,4e-7,1e-9},{3e-8,1e-9,5e-7}}};
  const double f=1.0035, p0=t.pt*std::cosh(t.eta);
  const double rel0=std::sqrt(t.cov[0][0])*p0, rho0=t.cov[0][2]/std::sqrt(t.cov[0][0]*t.cov[2][2]);
  sigmam::applyScale(t,f);
  const double p1=t.pt*std::cosh(t.eta);
  const double rel1=std::sqrt(t.cov[0][0])*p1, rho1=t.cov[0][2]/std::sqrt(t.cov[0][0]*t.cov[2][2]);
  std::printf("relative q/p width: %.12g -> %.12g ; rho(q/p,phi): %.12g -> %.12g\n",rel0,rel1,rho0,rho1);
  return (std::fabs(rel1-rel0)<1e-12 && std::fabs(rho1-rho0)<1e-12)?0:1;
}
