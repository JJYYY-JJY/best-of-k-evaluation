"""Deterministic mixed-depth schedules, with certificates independent of LP accuracy.

One label per independent slate. The only data are the two deployment budgets,
a hard score cap and an optional label cap. Both witnesses also cover randomized
rank selection. Numerical tolerances affect only how close the witnesses get.
"""
from fractions import Fraction as F
from functools import lru_cache
from math import comb, sqrt, lcm
import json
from pathlib import Path
import numpy as np
from scipy.optimize import linprog, minimize_scalar
import frontier as ft
import pools as pl
from logging_api import events

K,L,G,B=16,8,4800,300
UNIT,GRID=ft.COEF,ft.GRID
OPTS={'dual_feasibility_tolerance':2e-9,'primal_feasibility_tolerance':2e-9}


def depths(D):
    return np.repeat(np.arange(1,D+1),np.arange(1,D+1))


@lru_cache(None)
def lift(d,D):
    assert 0<d<=D
    return np.array([[comb(i,j)*comb(D-i-1,d-1-j)/comb(D,d)
                      for j in range(d)] for i in range(D)])


def unpack(deg,c):
    dmax=int(deg[-1])
    groups={}
    for d in range(1,dmax+1):
        x=c[deg==d]
        if np.linalg.norm(x,1)>1.e-9:
            groups[d]=x.copy()
    return groups


def solve(A,y,dec,idx,eps,bounds):
    """Only a proposal. Add any violated rank constraints before returning."""
    idx=set(map(int,idx))
    for itr in range(42):
        x=np.array(sorted(idx))
        epsx=eps[dec[x]-1]
        res=linprog(-y,A_ub=np.vstack([A[x],-A[x]]),b_ub=np.r_[epsx,epsx],
                    bounds=bounds,method='highs-ds',options=OPTS)
        if not res.success:
            raise ArithmeticError(res.message)
        slack=np.abs(A@res.x)-eps[dec-1]
        if slack.max()<1.e-7:
            costs=res.ineqlin.marginals
            val=np.zeros_like(slack)
            val[x]=costs[len(x):]-costs[:len(x)]
            return res.x,-res.fun,unpack(dec,val),x
        # One maximally violated rank in each depth, plus the top few overall.
        bad=np.flatnonzero(slack>2.e-8)
        idx.update(map(int,bad[np.argsort(-slack[bad],kind='stable')[:32]]))
        for d in np.unique(dec[bad]):
            sel=bad[dec[bad]==d]
            idx.add(int(sel[np.argmax(slack[sel])]))
    raise ArithmeticError("no suitable LP proposal")


def prices(dmax,z,v):
    r=np.arange(1,dmax+1)
    t=z*((1-v)*r/G+v/B)
    return np.sqrt(t/(1+t))


def elevated(D):
    """Find sparse exact polynomial decompositions on ranks of depth at most D."""
    A=np.vstack([lift(d,D).T for d in range(1,D+1)])
    y=lift(K,D)[:,-1]-lift(L,D)[:,-1]
    deg=depths(D)
    idx=np.flatnonzero((deg==D)|(deg<=6))
    def query(z,v):
        nonlocal idx
        eps=prices(D,z,v)
        h,val,c,idx=solve(A,y,deg,idx,eps,(None,None))
        norm=sum(ep*abs(c[d]).sum() for d,ep in enumerate(eps,1) if d in c)
        assert abs(norm-val)<2.e-6
        return val/sqrt(1+z),c
    return query


def price_search(query):
    # At each vote height the inner LP is concave in the prices. In the
    # two resource dimensions we only need a rough point for a certificate.
    def from_v(v):
        def loss(t):
            return -query(t,v)[0]
        opt=minimize_scalar(loss,bounds=(.1,30.),method='bounded',options={'xatol':.03})
        val,c=query(opt.x,v)
        return dict(z=opt.x,v=v,score=val,c=c)
    free=from_v(0.)
    candidate=query(free['z'],.001)[0]
    if candidate<=free['score']+1.e-10:
        return free,free
    v=0.
    cap=free
    for _ in range(2):
        opt=minimize_scalar(lambda v:-query(cap['z'],v)[0],bounds=(0.,1.),
                            method='bounded',options={'xatol':.002})
        v=opt.x
        cap=from_v(v)
    return free,cap


def profile(D,res,z,v):
    """One common adversary over all d. The cap on its height covers d >= D."""
    edges=np.unique(np.rint(GRID*(.5-.5*np.cos(np.pi*np.arange(res+1)/res))).astype(np.int64))
    x=edges/GRID
    g=np.diff(x**K-x**L)
    deg=depths(D-1)
    eps=prices(D,z,v)
    # All lower-order rank integrals by repeated degree elevation.
    stack=[np.diff(ft.betacdf(D-1,x),axis=0).T]
    for d in range(D-2,0,-1):
        p=np.arange(1,d+1).reshape(-1,1)/(d+1)
        stack.append((1-p)*stack[-1][:-1]+p*stack[-1][1:])
    A=np.vstack(stack[::-1])
    select=np.flatnonzero((deg<=8)|((deg%8==0)&(deg<=64)))
    h,val,c,_=solve(A,g,deg,select,eps,(-eps[-1],eps[-1]))
    runs=[]
    for stop,val_h in zip(edges[1:],h,strict=True):
        t=round(val_h*UNIT)
        if runs and t==runs[-1][1]:
            runs[-1][0]=int(stop)
        else:
            runs.append([int(stop),t])
    return dict(runs=runs,limit=D,z=z,v=v,score=val/sqrt(1+z),c=c)


def dual(profile):
    """Bound the maximum information proxy on *every* integer depth."""
    runs=profile['runs']
    D=profile['limit']
    nu=F(round(profile['z']*profile['v']*UNIT/B),UNIT)
    last=target=peak=0
    moment=[0]*(D-1)
    for i,(stop,h) in enumerate(runs):
        assert last<stop<=GRID and abs(h)<UNIT
        last=stop
        peak=max(peak,abs(h))
        jump=h-(runs[i+1][1] if i+1<len(runs) else 0)
        target+=jump*(stop**K-stop**L*GRID**(K-L))
        if jump:
            for j,a in enumerate(ft._cdf_ints(D-1,stop)):
                moment[j]+=a*jump
    assert last==GRID and target>0
    t=F(target,GRID**K*UNIT)
    def charge(d,M,V):
        assert 0<=M<V
        return (F(M*M,V*V-M*M)-nu)/d
    price=max(F(0),charge(D,peak,UNIT))
    denom=GRID**(D-1)*UNIT
    for d in range(D-1,0,-1):
        price=max(price,charge(d,max(map(abs,moment)),denom))
        moment=[(d-1-i)*moment[i]+(i+1)*moment[i+1] for i in range(d-1)]
        denom*=d
    # Round the price upwards after all comparisons have been exact.
    price=F(-((-price*UNIT)//1),UNIT)
    lo=t*t/(4*(1+G*price+B*nu))
    return lo,dict(limit=D,runs=runs,price=str(price),offset=str(nu),target=str(t),
                   lower_sq=str(lo))

def blend(C,D):
    denom=lcm(comb(D,K),comb(D,L),*(UNIT*comb(D,d) for d in C))
    w=[comb(i,K-1)*(denom//comb(D,K))-comb(i,L-1)*(denom//comb(D,L)) for i in range(D)]
    for d,vec in C.items():
        for i in range(D):
            w[i]-=sum(x*comb(i,j)*comb(D-i-1,d-1-j) for j,x in enumerate(vec) if x)*(denom//(UNIT*comb(D,d)))
    direct=F(sum(map(abs,w)),denom)
    if direct<F(1,10**5):
        return direct
    return ft.l1_box(w,denom,depth=13)[1]


def proxy_plan(d,s,cap):
    """Round a fractional Neyman allocation, keeping the score constraint hard."""
    ds=np.array(d,dtype=float)
    def plan(x):
        rel=s/np.sqrt(ds+x)
        return rel*G/(rel@ds)
    x=0.
    if plan(0.).sum()>cap:
        left,right=0.,2.e5
        for i in range(40):
            x=(left+right)/2
            if plan(x).sum()>cap:left=x
            else:right=x
        x=right
    r=plan(x)
    r*=min(1,cap/r.sum())
    n=np.maximum(1,np.floor(r).astype(int))
    while ds@n>G or n.sum()>cap:
        loss=s*s/n/np.maximum(n-1,1)/(ds+x)
        loss[n<=1]=np.inf
        if not np.isfinite(loss.min()):
            return
        n[loss.argmin()]-=1
    while n.sum()<cap:
        gain=s*s/n/(n+1)/(ds+x)
        gain[ds>G-ds@n]=0.
        if not gain.max():break
        n[gain.argmax()]+=1
    # Incremental local improvement that also respects integer remainders.
    def proxy(n):return (s*s/n).sum()
    for it in range(20):
        best=proxy(n)
        pick=None
        for j in np.flatnonzero(n>1):
            p=n.copy()
            p[j]-=1
            while p.sum()<cap:
                gain=s*s/p/(p+1)/(ds+x)
                gain[ds>G-ds@p]=0
                if not gain.max():break
                p[gain.argmax()]+=1
            val=proxy(p)
            if val < best-1.e-14:
                best=val
                pick=p
        if pick is None:break
        n=pick
    assert ds@n<=G and n.sum()<=cap
    return list(map(int,n))


def spend(d,s,cap):
    """Improve rounding by a resource recursion on nearby integer counts."""
    start=proxy_plan(d,s,cap)
    if not start:return
    costs=np.full(G+1,np.inf)
    costs[0]=0.
    path=[]
    for k,v,p in zip(d,s,start,strict=True):
        nxt=np.full(G+1,np.inf)
        chosen=np.zeros(G+1,dtype=int)
        for r in range(max(1,p-8),min(cap,p+8,G//k)+1):
            off=r*k
            comp=costs[:G+1-off]+(v*v/r)
            take=comp<nxt[off:]
            chosen[off:][take]=r
            nxt[off:][take]=comp[take]
        costs=nxt
        path.append(chosen)
    left=int(np.argmin(costs))
    n=[]
    for k,chosen in zip(d[::-1],path[::-1],strict=True):
        r=int(chosen[left])
        n.append(r)
        left-=k*r
    if not left and min(n)>0 and sum(n)<=cap:return n[::-1]
    return start


def scales(R,S,N):
    """Balance approximate shrinkage. Exact upper bound applies for any output."""
    s=np.array(S,float)
    n=np.array(N,float)
    low=0.
    high=float(R)+s.sum()
    for _ in range(35):
        mid=(low+high)/2
        e=np.zeros_like(n)
        other=np.ones_like(n)
        v=s/(mid*n)
        for i in range(29):
            t=.5*(e+other)
            small=t<v*(1-t*t)**2
            e=np.where(small,t,e)
            other=np.where(small,other,t)
        if float(R)+s@(e**3)>mid: low=mid
        else: high=mid
    return [F(round(a*UNIT),UNIT) for a in 1-e**2]


def risk(R,S,N,lambdas):
    """Maximum via x^2=max_t(2xt-t^2), breakpoints are all rational."""
    a=[(1-lam)*s for lam,s in zip(lambdas,S,strict=True)]
    b=[(lam*s)**2/n for lam,s,n in zip(lambdas,S,N,strict=True)]
    # Maximize 2tR-t²+sum b_i+max_{0..1}(2ta_i u-b_i u²).
    # On either side of b_i/a_i the inner maximum is a quadratic or a line.
    assert min(a)>=0 and min(b)>0
    right=R+sum(a)
    knots=sorted({F(0),right}|{q/p for p,q in zip(a,b) if p>0 and q<right*p})
    if len(knots)==1:
        return sum(b)/4
    best=F(0)
    for lo,hi in zip(knots,knots[1:]):
        const=sum(b)
        lin=2*R
        second=F(-1)
        for p,q in zip(a,b):
            if lo*p>=q:
                const-=q
                lin+=2*p
            else:
                second+=p*p/q
        choices=[lo,hi]
        if second<0 and lo<-lin/(2*second)<hi:
            choices.append(-lin/(2*second))
        best=max(best,*(const+lin*t+second*t*t for t in choices))
    return best/4


def schedule(c,cap):
    # Combining several nearly empty groups saves integer slots. Degree
    # elevation preserves the represented polynomial, apart from rounding.
    order=sorted(c,key=lambda d:-np.linalg.norm(c[d],1)*sqrt(d))
    opts=set()
    for r in [1,2,3,4,5,7,10,len(order)]:
        opts.add(tuple(sorted(set(order[:r]+[max(c)]))))
    best=None
    for kept in sorted(opts):
        z={d:np.zeros(d) for d in kept}
        for d,w in c.items():
            j=next(t for t in kept if t>=d)
            z[j]+=lift(d,j)@w
        C={d:[round(v*UNIT) for v in w] for d,w in z.items() if abs(w).sum()>1.e-9}
        ds=sorted(C)
        S=[F(sum(map(abs,C[d])),UNIT) for d in ds]
        N=spend(ds,np.array(S,float),cap)
        if N is None or min(S)<=0:continue
        R=blend(C,max(K,max(ds)))
        alphas=scales(R,S,N)
        hi=risk(R,S,N,alphas)
        if best is None or hi<best[0]:
            methods=[dict(d=d,n=n,C=C[d],alpha=str(a)) for d,n,a in zip(ds,N,alphas)]
            best=hi,dict(groups=methods,residual=str(R),upper_sq=str(hi))
    return best


def summary(cert):
    return [(v['d'],v['n']) for v in cert['groups']]


def main():
    job=events.progress(phase='polynomial',total=5,unit='menus',interval=0)
    best={G:None,B:None}
    def offer(x,cap):
        upper=schedule(x['c'],cap)
        if upper and (best[cap] is None or upper[0]<best[cap][0]):
            best[cap]=(*upper,x['z'],x['v'])
    for i,D in enumerate([48,60,72,88,104],1):
        try:
            free,cap=price_search(elevated(D))
        except ArithmeticError as exc:
            if not best[B]:raise
            print('No LP proposal at depth',D,exc)
            job.step(i)
            continue
        for n,x in [(G,free),(B,cap)]:
            offer(x,n)
            hi,cert,z,v=best[n]
            print('EXACT MENU',D,n,x['z'],x['v'],x['score']*50,
                  'best',100*sqrt(hi),summary(cert))
        job.step(i,achieved=100*sqrt(best[B][0]))
    docs=[]
    table=[]
    with job.phase('certificate',total=2,unit='budgets') as phase:
        cache={}
        for i,n in enumerate([G,B],1):
            hi,primal,z,v=best[n]
            low=F(0)
            for D,res in [(112,352),(192,464),(300,640)]:
                key=(D,res,z,v)
                if key not in cache:
                    try:
                        cache[key]=profile(*key)
                    except ArithmeticError as exc:
                        print('Omit optional proposal',D,exc)
                        if not low:raise
                        continue
                prop=cache[key]
                lower,w=dual(prop)
                if lower>low:
                    low,proof=lower,w
                assert low<=hi
                print('DUAL',n,D,res,'prices',z,v,'computed',50*prop['score'],
                      'certified',100*sqrt(lower),'limit',len(w['runs']))
                if sqrt(hi/low)<1.003:break
            hi,primal,_,_=best[n]
            counts=summary(primal)
            used=sum(d*k for d,k in counts)
            labels=sum(k for d,k in counts)
            assert 0<used<=G and 0<labels<=n and low<=hi
            row=dict(cap=n,used=used,labels=labels,groups=len(counts),
                     lower=100*sqrt(low),upper=100*sqrt(hi),factor=sqrt(hi/low))
            print('CERTIFIED',row,counts)
            docs.append(dict(cap=n,primal=primal,dual=proof))
            table.append(row)
            phase.row('brackets',**row)
            phase.step(i,gap=row['upper']-row['lower'])
    Path('out/mixed_certificates.json').write_text(json.dumps(dict(
        G=G,L=L,K=K,GRID=GRID,UNIT=UNIT,designs=docs),indent=1)+'\n')
    pl.write_csv(Path('out/mixed.csv'),table)


if __name__=='__main__':
    main()
