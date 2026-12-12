"""Rank-only budget comparisons. Numerical search plus exact rational witnesses.

Convention: ranks run LOW to HIGH. c[i] is the signed weight at rank i+1.
Dates, dataset paths, score values and labels are deliberately absent here.
"""
from fractions import Fraction as F
from functools import lru_cache
from math import comb, ceil, lcm
import numpy as np
from scipy.optimize import linprog
from scipy.special import betainc, betaincinv
from decimal import Decimal as D, localcontext, ROUND_FLOOR, ROUND_CEILING

GRID=1<<30
COEF=10**11
EPS=10**8

def width(m,K):
    """Alternating formula and non-cancelling Fourier formula, via integers."""
    d=m+1
    return F(4*d*sum(comb(2*K,K-j) for j in range(d,K+1,2*d)),4**K)

def err(n,e):
    a=(n+1)//2    # fair tie gives the error for the next smaller odd n
    return betainc(a,a,np.clip((1-np.asarray(e))/2,0,1))

def coin_eps(n,alpha=.05):
    a=(n+1)//2
    return ceil(EPS*(1-2*betaincinv(a,a,alpha)))

def coin_bounds(n,E):
    """Outward-rounded tails of the majority vote for the rational E/EPS."""
    a=(n+1)//2
    endpoints=[]
    for direction in [ROUND_FLOOR,ROUND_CEILING]:
        with localcontext() as ctx:
            ctx.prec=45
            ctx.rounding=direction
            lo=D(EPS-E)/(2*EPS)
            hi=D(EPS+E)/(2*EPS)
            # Start at zero negative outcomes and recurse to the full lower tail
            # for a Bin(2a-1,hi). All operations below are nonnegative.
            term=lo**(2*a-1)
            total=term
            for i in range(1,a):
                term=term*(2*a-i)*hi/(i*lo)
                total+=term
            endpoints.append(str(total))
    return endpoints

def betacdf(m,x):
    """Order-statistic CDF, lowest rank first."""
    j=np.arange(1,m+1)
    return betainc(j,m+1-j,np.asarray(x)[...,None])

def solve_lp(m,L,K,E,grid=768,refine=2):
    """Optimize against piecewise constant h. Recover signed weights from prices."""
    edges=np.unique(np.rint(GRID*(.5-.5*np.cos(np.pi*np.arange(grid+1)/grid))).astype(np.int64))
    eps=E/EPS
    for itr in range(refine+1):
        x=edges/GRID
        B=np.diff(betacdf(m,x),axis=0).T
        g=np.diff(x**K-x**L)
        res=linprog(-g,A_ub=np.concatenate((B,-B)),b_ub=np.full(2*m,eps),
                    bounds=(-1.,1.),method='highs-ds',
                    options={'dual_feasibility_tolerance':1e-10,'primal_feasibility_tolerance':1e-10})
        if not res.success: raise ArithmeticError(res.message)
        h=res.x
        costs=res.ineqlin.marginals
        c=costs[m:]-costs[:m]
        if itr<refine:
            switch=np.flatnonzero(np.abs(np.diff(h))>1e-8)+1
            bins=np.unique(np.r_[switch-1,switch,np.flatnonzero(abs(h)<1-1e-7)])
            if not len(bins): break
            extras=np.concatenate([np.rint(np.linspace(edges[i],edges[i+1],11)).astype(np.int64) for i in bins])
            edges=np.unique(np.r_[edges,extras])
    C=[round(float(x)*COEF) for x in c]
    H=[round(float(np.clip(x,-1,1))*COEF) for x in h]
    runs=[]
    for hi,stop in zip(H,edges[1:],strict=True):
        if runs and runs[-1][1]==hi: runs[-1][0]=int(stop)
        else:runs.append([int(stop),hi])
    return C,runs

def _cdf_ints(m,x):
    """All m beta CDFs at x/GRID, denominator GRID**m."""
    v,w=0,GRID-x
    out=[]
    for j in range(m,0,-1):
        v+=comb(m,j)*x**j*w**(m-j)
        out.append(v)
    return out[::-1]

def dual_lower(m,L,K,E,runs):
    """Certify a dual function after radial contraction to exact feasibility."""
    assert runs[-1][0]==GRID
    moments=[0]*m
    val=0
    last=0
    for i,(edge,h) in enumerate(runs):
        assert last<edge<=GRID and abs(h)<=COEF
        last=edge
        step=h-(runs[i+1][1] if i+1<len(runs) else 0)
        val+=step*(edge**K-edge**L*GRID**(K-L))
        for j,z in enumerate(_cdf_ints(m,edge)):
            moments[j]+=step*z
    largest=max(map(abs,moments))
    scale=min(F(1),F(E*COEF*GRID**m,EPS*largest)) if largest else F(1)
    return F(val,COEF*GRID**K)*scale,scale

def residual(m,L,K,C):
    """Exact normalized beta coefficients of a_K-a_L-Bc, common denominator."""
    assert K>m>=L>=1 and len(C)==m
    M,N=comb(K,m),comb(K,L)
    denom=lcm(N,M*COEF)
    numer=[]
    for i in range(K):
        win=denom if i==K-1 else 0
        ref=comb(i,L-1)*(denom//N)
        pred=sum(x*comb(i,j)*comb(K-1-i,m-1-j) for j,x in enumerate(C) if x)*(denom//(M*COEF))
        numer.append(win-ref-pred)
    return numer,denom

def l1_box(nums,denom,depth=18):
    """de Casteljau subdivision of normalized Bernstein densities at 1/2.
    The integral of |sum c_i b_i| is between |sum c_i| and sum |c_i|.
    When control signs agree these bounds coincide. Calculations use integers.
    """
    d=len(nums)-1
    def recurse(x,level):
        a=sum(map(abs,x))
        b=abs(sum(x))
        if a==b or level==0:return b,a
        left,right=[],[]
        for i in range(d+1):
            left.append(x[0]<<(d-i))
            right.append(x[-1]<<(d-i))
            x=[v+w for v,w in zip(x,x[1:])]
        l1,u1=recurse(left,level-1)
        l2,u2=recurse(right[::-1],level-1)
        # Children have denominator 2**d times the parent, interval size halved.
        z=1<<(d+1)
        return (l1+l2)//z,(u1+u2+z-1)//z
    # Preserve at least 80 binary digits for rounding at every recursion.
    lo,hi=recurse([v<<80 for v in nums],depth)
    return F(lo,denom<<80),F(hi,denom<<80)

def certify(m,L,K,E,C,runs):
    lower,scale=dual_lower(m,L,K,E,runs)
    lo,hi=l1_box(*residual(m,L,K,C))
    penalty=F(E*sum(map(abs,C)),EPS*COEF)
    assert lower<=hi+penalty and 0<scale<=1 and lo<=hi
    return lower,hi+penalty,(lo,hi),scale

def solve(m,L,K,n,digits=7):
    E=coin_eps(n)
    C,runs=solve_lp(m,L,K,E)
    a,b,bias,shrink=certify(m,L,K,E,C,runs)
    if b-a>F(1,10**digits):
        C,runs=solve_lp(m,L,K,E,grid=2048,refine=3)
        a,b,bias,shrink=certify(m,L,K,E,C,runs)
    assert sum(map(abs,C))>0
    return dict(m=m,L=L,K=K,n=n,E=E,C=C,runs=runs,grid=GRID,denom=COEF,eps_denom=EPS,
                lower=float(a)/2,upper=float(b)/2,gap=float(b-a)/2,amp=sum(map(abs,C))/COEF,
                bias=float(bias[1])/2,scale=float(shrink),width=float(width(m,K)))

def specs():
    """Full design grid fixed independently of response data."""
    for m in (4,8,16,32):
        for K in sorted({3*m//2,2*m,4*m}|({64} if m==8 else set())):
            for L in (1,m//2,m):
                for n in (500,2000,8000):
                    yield m,L,K,n
