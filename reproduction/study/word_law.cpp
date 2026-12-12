// Integer probabilities of every ordered correctness string through depth 8.
// One row has 100 atoms. Group adjacent equal scores via an end indicator.
// Indices 1..511 of the complete binary tree store (2^k + binary word).
#include <algorithm>
#include <cstdint>
#include <cassert>
#include <cstring>

extern "C" void words8(int n, const uint8_t *labels, const uint8_t *ends, int64_t *out) {
    using T = int64_t;
    T choose[9][9] = {};
    for (int k=0;k<=8;k++) {
        choose[k][0] = 1;
        for (int t=1;t<=k;t++) choose[k][t]=choose[k-1][t]+choose[k-1][t-1];
    }
    for (int r=0;r<n;r++) {
        // A node at depth k counts ordered-with-replacement draws on all
        // atoms processed so far, times the probability of the word.
        T tree[512] = {};
        tree[1] = 1;
        int a=0,b=0;
        const int start=100*r;
        for (int j=start;j<start+100;j++) {
            b += labels[j];
            a += 1-labels[j];
            if (!ends[j]) continue;
            if (a==0 || b==0) {
                const int bit=a==0;
                for (int k=8;k>0;k--) {
                    T z=1;
                    for (int t=1;t<=k;t++) {
                        z*=a+b;
                        const int add=(bit<<t)-bit;
                        const T w=choose[k][t]*z;
                        for (int i=1<<(k-t); i<2<<(k-t);i++)
                            tree[(i<<t)+add]+=tree[i]*w;
                    }
                }
            } else {
                T suffix[512];
                suffix[1]=1;
                for (int i=1;i<256;i++) {
                    suffix[2*i]=a*suffix[i];
                    suffix[2*i+1]=b*suffix[i];
                }
                for (int k=8;k>0;k--) {
                    for (int t=1;t<=k;t++) {
                        const T *row=suffix+(1<<t);
                        for (int i=1<<(k-t); i<2<<(k-t);i++) {
                            const T v=tree[i]*choose[k][t];
                            T *p=tree+(i<<t);
                            for (int j0=0; j0<(1<<t); j0++) p[j0]+=row[j0]*v;
                        }
                    }
                }
            }
            a=b=0;
        }
        assert(a+b==0);
        std::memcpy(out+256*r,tree+256,256*sizeof(T));
    }
}

// Check ||2^{-scale} R A - I||_infty < 1/2 by integer arithmetic.
// A is passed TRANSPOSED. Products fit in signed int128: < 2^109,
// < 2^117 per matrix entry, < 2^126 per row after diagonal subtraction.
extern "C" int contraction(int size, int scale, const int64_t *R, const int64_t *At) {
    if (size<1 || size>247 || scale<2 || scale>116) return 0;
    for(int i=0;i<size*size;i++) {
        if(R[i]<=-(1LL<<55) || R[i]>=(1LL<<55)) return 0;
        if(At[i]<=-(1LL<<54) || At[i]>=(1LL<<54)) return 0;
    }
    const __int128 unit=(__int128)1<<scale;
    for(int i=0;i<size;i++) {
        __int128 err=0;
        for(int j=0;j<size;j++) {
            __int128 v= i==j ? -unit : 0;
            for(int k=0;k<size;k++)
                v+=(__int128)R[size*i+k]*At[size*j+k];
            err+=v<0?-v:v;
        }
        if(err>=unit/2) return 0;
    }
    return 1;
}
