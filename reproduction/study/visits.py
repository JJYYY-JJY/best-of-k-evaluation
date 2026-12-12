"""Order testing on the same deterministic tables, using all visits to a row.

No numerical score scale is supplied to the test. All reported bounds use
integer arithmetic until the final conversion to printable decimal endpoints.
"""
from collections import Counter
from fractions import Fraction as F
from functools import lru_cache
from itertools import product
from math import comb, factorial
from pathlib import Path
import csv
import json
import sys
import numpy as np
from logging_api import events
from matched import records, groups, N, M, H, pl, rank_arrays

BITS = 80
ONE = 1 << BITS
STRIDE = 2*BITS//8 + 1
RES = 10**14


def polynomial(a,b):
    """Sparse coefficients P for a single row. P(exp(z)) is the EGF."""
    assert len(a)==len(b) and sorted(a)==sorted(b)
    edit = [x for x,y in zip(a,b) if x!=y]
    if not edit:
        return ((len(a),1),)
    lo,hi=min(edit),max(edit)
    active=Counter((x-lo,y-lo) for x,y in zip(a,b) if lo<=x<=hi)
    other=len(a)-sum(active.values())
    atoms=tuple((int(i),int(j),int(v)) for (i,j),v in sorted(active.items()))
    return tuple((other+u,v) for u,v in _chain(atoms))


@lru_cache(maxsize=8192)
def _chain(atoms):
    terms={}
    all_valid=Counter({0:1})
    for i,j,w in atoms:
        prior=Counter({0:1})
        for (a,b),hist in terms.items():
            if a<i and b<j:
                prior.update(hist)
        end=Counter()
        for k,v in prior.items():
            end[k+w]+=v
            end[k]-=v
        terms[i,j]={k:v for k,v in end.items() if v}
        all_valid.update(terms[i,j])
    assert sum(all_valid.values())==1
    return tuple(sorted((u,v) for u,v in all_valid.items() if v))


@lru_cache(maxsize=32768)
def valid(P,k):
    return sum(v*u**k for u,v in P)


def multiply(a,b,n):
    """Exact truncated convolution with downward rescaling.

    Each vector has l1 norm <= ONE, so integer convolution coefficients
    cannot carry across radix digits. Keep floors, never round to nearest.
    """
    assert min(a)>=0 and min(b)>=0 and max(sum(a),sum(b))<=ONE
    pack=lambda x:int.from_bytes(b''.join(t.to_bytes(STRIDE,'little') for t in x),'little')
    length=(len(a)+len(b)-1)*STRIDE
    data=(pack(a)*pack(b)).to_bytes(length,'little')
    return [int.from_bytes(data[i:i+STRIDE],'little')>>BITS
            for i in range(0,min(length,(n+1)*STRIDE),STRIDE)]


@lru_cache(maxsize=128)
def settings(Q,n,m,H):
    # A union bound on seeing >T visits in any row.
    T=0
    while T<n and F(comb(n,T+1),Q**T)>F(1,1<<64):
        T+=1
    tail=F(comb(n,T+1),Q**T)
    # Integer weights proportional to (n/Q)^k/k!, k <= T.
    w=[(n**k)*(Q**(T-k))*(factorial(T)//factorial(k)) for k in range(T+1)]
    Z=sum(w)
    c=F(w[0],Z)
    condition=c**Q*F(n**n,factorial(n))
    # At most n+1 coefficients can be rounded at any leaf or merge.
    drop=F((2*Q-1)*(n+1),ONE)
    assert condition>F(1,1000)
    return T,tuple(w),Z,condition,tail,drop


@lru_cache(maxsize=32768)
def rowpoly(P,Q,n,m,H):
    T,w,Z,_,_,_=settings(Q,n,m,H)
    out=[]
    for k in range(T+1):
        s=valid(P,k*m)
        assert 0<=s<=H**(k*m)
        out.append(ONE*w[k]*s//(Z*H**(k*m)))
    return tuple(out)


def bracket(rows,n,m,H):
    Q=len(rows)
    T,w,Z,condition,tail,drop=settings(Q,n,m,H)
    level=[rowpoly(p,Q,n,m,H) for p in rows]
    while len(level)>1:
        upper=[multiply(a,b,n) for a,b in zip(level[::2],level[1::2])]
        if len(level)%2:
            upper.append(level[-1])
        level=upper
    v=F(level[0][n],ONE)
    lower,upper=v/(2*condition),((v+drop)/condition+tail)/2
    assert 0<=lower<=upper and upper-lower<F(1,10**15)
    return lower,upper,T


def test():
    # Each expands all choices of question, tuple of IDs and visited rows.
    attempted=0
    for tbl in [
        [([0,0,1],[1,0,0]),([0,1,2],[0,1,2])],
        [([0,1,2],[2,1,0]),([1,1,2],[2,1,1]),([0,1,1],[1,0,1])],
        [([0,1,1],[0,1,1])],
    ]:
        Q,H=len(tbl),3
        polys=[polynomial(a,b) for a,b in tbl]
        for m,n in [(1,3),(2,2),(2,3)]:
            possible=list(product(range(Q),product(range(H),repeat=m)))
            successes=0
            for history in product(possible,repeat=n):
                byrow=[[] for _ in tbl]
                for q,ids in history:
                    byrow[q].extend(ids)
                successes+=all((a[i]<=a[j])==(b[i]<=b[j]) for (a,b),ids in zip(tbl,byrow)
                               for i in ids for j in ids)
            attempted+=len(possible)**n
            risk=F(successes,2*len(possible)**n)
            lo,hi,t=bracket(polys,n,m,H)
            assert t==n and lo<=risk<=hi
    # A large independent check. Only one row differs. Its two disjoint
    # levels of sizes 1 and b conflict. Direct inclusion-exclusion counts it.
    for Q in (164,500,708):
        for b in (1,7):
            a=[0]*b+[1]+[2]*(100-b-1)
            p=polynomial(a,[1]*b+[0]+[2]*(100-b-1)) if b==1 else ((100-1,1),(100-b,1),(100-b-1,-1))
            u=lambda k:F((Q-1)*100**8+(100-k)**8,Q*100**8)**500
            risk=(u(1)+u(b)-u(b+1))/2
            lo,hi,_=bracket([p]+[((100,1),)]*(Q-1),500,8,100)
            assert lo<=risk<=hi
    return attempted

def bound(level,plan,ref):
    Q=len(level)
    rows=[((H,1),)]*Q
    for r,moves in plan:
        a=level[r].tolist()
        b=list(a)
        assert len(moves)==len(set(moves))
        for i,j in zip(moves[::2],moves[1::2]):
            b[i],b[j]=b[j],b[i]
        rows[r]=polynomial(a,b)
    # Cross-check the k=m counts against an independent direct recursion.
    q=sum(valid(p,M) for p in rows)
    assert q==int(ref['order_ub_num']) and int(ref['den'])==Q*H**M
    lo,hi,t=bracket(rows,N,M,H)
    # Outward integer bounds in units of 10^-14, also saved as integers.
    low=(lo.numerator*RES)//lo.denominator
    high=-((-hi.numerator*RES)//hi.denominator)
    assert high-low<=2
    assert F(high,RES)>=F(int(ref['fixed_num'])**N,2*(Q*H**M)**N)
    assert F(low,RES)<=F(q**N,2*(Q*H**M)**N)
    assert (high<=RES//20)==(low<=RES//20)
    return dict({k:ref[k] for k in ('domain','key','panel','scorer','named_robust','gap',
                                     'word_lb','fixed','order_ub')},
                rows=Q,truncation=t,scale=RES,lower_int=low,upper_int=high,
                lower=low/RES,upper=high/RES,le05=int(high<=RES//20))


def summarize(rows,domain):
    x=[a for a in rows if a['domain']==domain]
    z=dict(domain=domain,n=len(x))
    for k in ('lower','upper'):
        v=[r[k] for r in x]
        z[k+'_min']=min(v)
        z[k+'_median']=float(np.median(v))
        z[k+'_max']=max(v)
    z['worst']=max(x,key=lambda r:r['upper'])['key']
    z['le05']=sum(r['le05'] for r in x)
    z['le05_before']=sum(float(r['order_ub'])<=.05 for r in x)
    z['le05_robust']=sum(r['le05']*int(r['named_robust']) for r in x)
    z['widest_int']=max(r['upper_int']-r['lower_int'] for r in x)
    print('ALL_VISITS',z)
    return z


def main(code,pool,designs,ident,matched):
    job=events.progress(phase='check',total=1,unit='suite',interval=0)
    print('BRUTE',test(),'histories checked, plus 6 inclusion-exclusion controls')
    job.step(1)
    reference=records(matched/'matched.csv')
    panels,common,_=pl.inputs(pool,designs)
    assert len(reference)==119
    i=0
    rows=[]
    with job.phase('order',total=75,unit='reversals') as stage:
        for kind,panel,_,info in groups(code,pool,panels,common):
            for scorer,y,s,_ in info:
                z=reference[i]
                i+=1
                assert [z['domain'],z['panel'],z['scorer']]==[kind,panel,scorer]
                if not int(z['named']):
                    continue
                _,ends=rank_arrays(y,s)
                levels=np.cumsum(ends,axis=1)-ends
                table=json.loads((ident/'deterministic'/(z['key']+'.json')).read_bytes())
                r=bound(levels,table[str(N)]['plan'],z)
                rows.append(r)
                stage.step(len(rows),worst_current=max(q['upper'] for q in rows))
        assert i==119 and len(rows)==75
        pl.write_csv(Path('out/order_all_visits.csv'),rows)
    with job.phase('report',total=2,unit='domains') as stage:
        stats=[]
        for i,k in enumerate(['choice','code'],1):
            s=summarize(rows,k)
            stats.append(s)
            stage.row('effect',domain=k,num=s['n'],before=s['le05_before'],after=s['le05'],worst=s['upper_max'])
            stage.step(i)
        pl.write_csv(Path('out/order_summary.csv'),stats)


if __name__=='__main__':
    main(*map(Path,sys.argv[1:]))
