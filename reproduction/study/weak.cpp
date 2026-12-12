// Count weak score orders with binary labels, ignoring within-tie permutations.
// The competing distributions are given by their counts of successes within
// each tied block, in ascending score order. 100^8 fits in uint64_t.
#include <algorithm>
#include <array>
#include <cmath>
#include <cstdint>
#include <vector>

namespace {
using U=uint64_t;
using I=unsigned __int128;
constexpr int MAX=8;

U power(U x,int k){
    U y=1;
    for(int i=0;i<k;++i)y*=x;
    return y;
}

struct Law{
    int m;
    U choose[9][9]{};
    std::array<int,9> count{};
    std::array<std::vector<U>,9> cell;
    explicit Law(int m_):m(m_){
        count[0]=1;
        cell[0]={1};
        choose[0][0]=1;
        for(int t=1;t<=m;++t){
            choose[t][0]=1;
            for(int r=1;r<=t;++r){
                choose[t][r]=choose[t-1][r]+choose[t-1][r-1];
                count[t]+=(r+1)*count[t-r];
            }
            cell[t].resize(count[t]);
        }
    }
    // A state at length t consists of a shorter prefix, followed by
    // r copies of this score containing s successes, r=1..t and s=0..r.
    void add(int size,int good){
        U ways[9][9]{};
        for(int r=1;r<=m;++r)
            for(int s=0;s<=r;++s)
                ways[r][s]=choose[r][s]*power(good,s)*power(size-good,r-s);
        for(int t=m;t>=1;--t){
            U* dest=cell[t].data();
            for(int r=1;r<=t;++r){
                const U* src=cell[t-r].data();
                const int len=count[t-r];
                for(int s=0;s<=r;++s){
                    U mult=choose[t][r]*ways[r][s];
                    if(mult)
                        for(int k=0;k<len;++k)dest[k]+=mult*src[k];
                    dest+=len;
                }
            }
        }
    }
    bool compute(int H,const uint8_t* y,const uint8_t* ends){
        for(int k=1;k<=m;++k)std::fill(cell[k].begin(),cell[k].end(),U(0));
        int hits=0,sz=0;
        for(int j=0;j<H;++j){
            if(y[j]>1 || ends[j]>1)return false;
            hits+=y[j];
            ++sz;
            if(ends[j]){
                add(sz,hits);
                hits=sz=0;
            }
        }
        U total=0;
        for(auto x:cell[m])total+=x;
        return sz==0 && total==power(H,m);
    }
};
}

extern "C" int weakrow(int H,int m,const uint8_t* labels,const uint8_t* ends,
                       uint64_t* out,int capacity){
    if(m<=0 || m>MAX || H<=0 || H>100)return -1;
    Law a(m);
    if(a.count[m]>capacity || !a.compute(H,labels,ends))return -2;
    std::copy(a.cell[m].begin(),a.cell[m].end(),out);
    return a.count[m];
}

extern "C" int weakpair(int n,int H,int m,const uint8_t* u,const uint8_t* v,
                        const uint8_t* ends,uint64_t* out){
    if(n<=0 || m<=0 || m>MAX || H<=0 || H>100)return -1;
    Law a(m),b(m);
    for(int j=0;j<n;++j){
        const int k=j*H;
        if(!a.compute(H,u+k,ends+k) || !b.compute(H,v+k,ends+k))return -2;
        U l=0,h=0;
        for(int i=0;i<a.count[m];++i){
            const U x=a.cell[m][i], y=b.cell[m][i];
            if(!x || !y)continue;
            if(x==y){l+=x;h+=x;continue;}
            const I p=I(x)*y;
            U s=U(std::sqrt((long double)p));
            while(I(s)*s>p)--s;
            while(I(s+1)*(s+1)<=p)++s;
            l+=s;
            h+=s+(I(s)*s!=p);
        }
        out[2*j]=l;
        out[2*j+1]=std::min(h,power(H,m));
    }
    return 0;
}
