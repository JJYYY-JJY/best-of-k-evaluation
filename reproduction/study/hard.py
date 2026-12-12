"""Exact finite-panel moments for a hard limit on the number of paired labels."""
from functools import lru_cache
from math import comb
import numpy as np
from scipy.stats import binom
from scipy.special import betainc
import pools as pl

@lru_cache(None)
def kernel(H,L,K,d):
    """Index categories by lower count i, own count j among H atoms.

    Conditional on z>=1 copies of this maximum category, d-z draws are iid
    from strictly lower categories. a[k] is the probability a random k-subset
    of d avoids the maximum block. b is the chance of an active comparison.
    """
    assert L<K<=d<=K+L
    c=(K-L)/d
    lo,w=np.indices((H+1,H+1))
    i,j=np.where((w>0)&(w+lo<=H)&(lo>0))
    z=np.arange(1,d-L+1)
    a=np.array([comb(d-t,L)/comb(d,L) for t in z])
    e=np.array([comb(d-t,K)/comb(d,K) for t in z])
    b=(a-e)/c
    assert b.min()>0 and b.max()<1+1e-12
    P=np.array([comb(d,t) for t in z],float)*(j[:,None]/H)**z*(i[:,None]/H)**(d-z)
    T=np.zeros((H+1,H+1,7))
    T[i,j]=P@np.column_stack((np.ones_like(a),b,b*b,a/c,e/c,b*a/c,b*e/c))
    return T

class Panel:
    def __init__(self,y,s):
        self.n,self.H=y.shape
        self.Y=pl.by_rank(y,s)
        self.v=self.Y.mean(axis=0)
        ss=np.sort(s,axis=1)
        first=np.ones_like(ss,dtype=bool)
        first[:,1:]=ss[:,1:]!=ss[:,:-1]
        self.q,self.i=np.where(first)
        self.w=np.diff(np.r_[self.q*self.H+self.i,ss.size])
        self.z=self.Y[self.q,self.i]
        self.cache={}

    def below(self,k):
        # E[label of best of k | all k strict below this score].
        if k not in self.cache:
            sums=np.pad(np.cumsum(self.Y*pl.curve_weights(self.H,k),axis=1),((0,0),(1,0)))
            self.cache[k]=sums[self.q,self.i]/((np.maximum(1,self.i)/self.H)**k)
        return self.cache[k]

    def moments(self,L,K,d,check=True):
        c=(K-L)/d
        a,b,b2,dL,dK,tL,tK=kernel(self.H,L,K,d)[self.i,self.w].T
        z=self.z
        y,m=self.below(L),self.below(K)
        neg=dL*y-dK*m
        second=tL*y-tK*m
        mixed=b*z+(1-2*z)*neg
        mixed2=b2*z+(1-2*z)*second
        row=lambda x:np.bincount(self.q,x,minlength=self.n)
        ra,rb,rd,rv,rv2=map(row,[a,b,c*(b*z-neg),c*c*mixed,c*c*mixed2])
        delta=self.Y@(pl.curve_weights(self.H,K)-pl.curve_weights(self.H,L))
        if check:
            assert np.max(abs(rd-delta))<2e-11
            assert max(ra.max()-1,(rb-ra).max(),(rv-c*c*rb).max(),(rv2-rv).max(),-rv2.min())<1e-11
        values=np.array([ra,rb,delta,rv,rv2])
        return dict(d=d,c=c,pi=float(np.clip(ra.mean(),0,1)),r=float(np.clip(rb.mean(),0,1)),
                    delta=float(delta.mean()),v=float(rv.mean()),u=float(rv2.mean())),values

def sign_errors(m,theta,p):
    """Sign error on b draws, b=0..m. Abs mean theta, probability nonzero p."""
    # Iterative distribution of the random walk, with a tie worth half.
    assert abs(theta)<=p+1e-10 and p<=1+1e-10
    tab=np.zeros(m+1);tab[0]=.5
    prob=np.array([(p-theta)/2,1-p,(p+theta)/2])
    mass=np.array([1.])
    for b in range(1,m+1):
        mass=np.convolve(mass,prob)
        tab[b]=mass[:b].sum()+.5*mass[b]
    assert tab.min()>-1e-9 and tab.max()<=.5+1e-9
    return tab

class Limit:
    def __init__(self,moments,G):
        self.m=moments
        self.n=n=G//moments['d']
        assert G==n*moments['d']
        r=moments['r']
        self.index=np.arange(n+1)
        self.pmf=binom.pmf(self.index,n,r)
        assert abs(self.pmf.sum()-1)<1e-11
        c=moments['c']
        self.error=sign_errors(n,abs(moments['delta'])/(c*r),moments['v']/(c*c*r)) if r>1e-13 else np.full(n+1,.5)

    def report(self,h):
        n=self.n;m=self.m
        pi,r,delta,v,u=[m[k] for k in ('pi','r','delta','v','u')]
        j=self.index
        b=np.minimum(j,h)
        V=v-delta**2
        A=1.
        if r>1e-13:
            A=self.pmf@(j*np.maximum(1,j/h))/(n*r)
            V+=(v-delta**2/r)*(A-1)
            # Independent calculation via the conditional mean given N.
            direct=self.pmf@((j/n)**2/np.maximum(b,1))*(v/r-(delta/r)**2)+(1-r)*delta**2/(r*n)
            assert abs(direct-V/n)<1e-12
        error=self.pmf@self.error[b]
        labs=2*(self.pmf@b)
        change=binom.cdf(h-1,n-1,pi)
        U=(V-change*(v-u))/n
        larger=labs+2*n*change*(pi-r)
        assert max(U-V/n,-U,larger-2*h,labs-larger,1-A)<1e-9
        return dict(mse=V/n,wrong=error,loss=abs(delta)*error,labels=labs,cond_mse=U,cond_labels=larger,A=A)

def compare(Y,L,K,t,hlist):
    G=t*K
    m0,r0=Y.moments(L,K,K)
    m1,r1=Y.moments(L,K,K+L)
    ratio=(K+L)/K
    assert max((r1[1]-r0[1]*ratio).max(),(r1[3]*ratio-r0[3]).max())<1e-11
    a,b=Limit(m0,G),Limit(m1,G)
    delta=m0['delta']
    rows=[]
    for h in hlist:
        x,y=a.report(h),b.report(h)
        assert y['A']<=x['A']+1e-10
        assert y['mse']+(ratio-1)*delta**2/t<=x['mse']+1e-12
        row=dict(L=L,K=K,G=G,h=h,delta=delta)
        for name,c,d in [('split',m0,x),('signed',m1,y)]:
            row.update({name+'_'+key:val for key,val in (c|d).items()})
        rows.append(row)
    return rows,r0,r1
