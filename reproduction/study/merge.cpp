// Second moment of the total absolute coefficient after ties are combined.
// Input mass is a row-major matrix of probability vectors in increasing score
// order. Each label is queried once at most. Coefficients can be any signs.
#include <algorithm>
#include <array>
#include <cmath>

namespace {
constexpr int MAXD = 72;
using Vec = std::array<double, MAXD+1>;
}

static int integrate(int nq, int levels, int d, const double* mass,
                     const double* coeff, const double* offset, double* result, bool joint=false) {
    if (nq <= 0 || levels <= 0 || d < 1 || d > MAXD) return 1;
    Vec prefix{};
    Vec choose[MAXD+1]{}, norm[MAXD+1]{};
    for (int i=1; i<=d; ++i) {
        prefix[i] = prefix[i-1] + coeff[i-1];
        double b=1.0;
        for (int j=1; j<=i; ++j) {
            b *= (i-j+1)/double(j);
            choose[i][j]=b;
            norm[i][j]=std::abs(prefix[i]-prefix[i-j]-(offset ? offset[joint?(d+1)*i+j:j] : 0.));
        }
    }
    for (int q=0; q<nq; ++q) {
        // At each prefix of the score levels store, for every sample size,
        // its probability and two unnormalized moments of the merged norm.
        Vec prob{}, first{}, second{}, powers{};
        prob[0]=powers[0]=1.;
        for (int a=0; a<levels; ++a) {
            double p=mass[q*levels+a];
            if (!std::isfinite(p) || p<0. || p>1.000000000001) return 2;
            if (!p) continue;
            for (int j=1; j<=d; ++j) powers[j]=p*powers[j-1];
            // j=0 is the existing value. Descend so that every smaller
            // sample size is still at the previous score prefix.
            for (int i=d; i>=1; --i) {
                double x=prob[i], y=first[i], z=second[i];
                for (int j=1; j<=i; ++j) {
                    double w=choose[i][j]*powers[j];
                    double c=norm[i][j];
                    double f=c*prob[i-j];
                    x+=w*prob[i-j];
                    y+=w*(first[i-j]+f);
                    z+=w*(second[i-j]+c*(2*first[i-j]+f));
                }
                prob[i]=x;
                first[i]=y;
                second[i]=z;
            }
        }
        if (!(std::abs(prob[d]-1.) < 2.e-11)) return 3;
        if (!(second[d] >= first[d]*first[d]-2.e-11)) return 4;
        result[2*q]=first[d];
        result[2*q+1]=second[d];
    }
    return 0;
}

extern "C" int blocknorm(int nq, int levels, int d, const double* mass,
                         const double* coeff, double* result) {
    return integrate(nq,levels,d,mass,coeff,nullptr,result);
}

extern "C" int adjusted(int nq, int levels, int d, const double* mass,
                        const double* coeff, const double* offset, double* result) {
    return integrate(nq,levels,d,mass,coeff,offset,result);
}

extern "C" int jointnorm(int nq, int levels, int d, const double* mass,
                         const double* coeff, const double* offset, double* result) {
    return integrate(nq,levels,d,mass,coeff,offset,result,true);
}

// The coefficient numerators in a balanced design are small signed integers.
// A slate can be skipped exactly if each observed boundary has zero prefix.
extern "C" int active(int nq, int levels, int d, const double* mass,
                      const double* coeff, double* result) {
    if (nq<=0 || levels<=0 || d<1 || d>MAXD) return 1;
    Vec allowed{};
    Vec choose[MAXD+1]{};
    double total=0.;
    for (int i=1;i<=d;++i) {
        total+=coeff[i-1];
        if (std::abs(total)>=4.e15 || total!=std::round(total)) return 2;
        allowed[i]=total==0.;
        double b=1.;
        for (int j=1;j<=i;++j) {
            b *= (i-j+1)/double(j);
            choose[i][j]=b;
        }
    }
    if (total!=0.) return 3;
    for (int q=0;q<nq;++q) {
        Vec skip{}, pw{};
        skip[0]=pw[0]=1.;
        for (int a=0;a<levels;++a) {
            double p=mass[q*levels+a];
            if (!p) continue;
            for (int i=1;i<=d;++i) pw[i]=pw[i-1]*p;
            for (int i=d;i>=1;--i) if (allowed[i]) {
                double v=skip[i];
                for (int j=1;j<=i;++j)
                    v+=choose[i][j]*pw[j]*skip[i-j];
                skip[i]=v;
            }
        }
        if (!(skip[d]>=0. && skip[d]<=1.+2.e-11)) return 4;
        result[q]=std::max(0.,1.-skip[d]);
    }
    return 0;
}
