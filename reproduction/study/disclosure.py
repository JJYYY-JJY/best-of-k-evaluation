"""Ablate information for the same row-indexed alternatives at 500 logs.

All bounds on the two-system minimax testing error are computed independently
of the word search. Only reported endpoints and descriptive quantiles use
floats. Scores for distinct measured positions can coincide.
"""
import ctypes
from fractions import Fraction as F
from functools import lru_cache
from itertools import product
import json
from math import isqrt
from pathlib import Path
import sys
import numpy as np
from logging_api import events
from matched import H, M, N, rank_arrays, reconstruct, groups, records, pl
import visits

BASE=H**M
PREC=1<<48
OUT=10**14
LIB=ctypes.CDLL(str(Path.cwd()/'out/weak.so'))
u8=np.ctypeslib.ndpointer(dtype=np.uint8,flags=('C_CONTIGUOUS','ALIGNED'))
u64=np.ctypeslib.ndpointer(dtype=np.uint64,flags=('C_CONTIGUOUS','ALIGNED'))
LIB.weakrow.argtypes=[ctypes.c_int,ctypes.c_int,u8,u8,u64,ctypes.c_int]
LIB.weakrow.restype=ctypes.c_int
LIB.weakpair.argtypes=[ctypes.c_int,ctypes.c_int,ctypes.c_int,u8,u8,u8,u64]
LIB.weakpair.restype=ctypes.c_int


def packed(a):
    return np.ascontiguousarray(a,dtype=np.uint8)


def affinity(u,v,e,m):
    assert u.shape==v.shape==e.shape
    result=np.zeros((len(e),2),np.uint64)
    assert LIB.weakpair(len(e),e.shape[1],m,packed(u),packed(v),packed(e),result)==0
    return list(map(int,result[:,0])),list(map(int,result[:,1]))


@lru_cache(None)
def patterns(m):
    if m==0:return [()]
    return [t+((r,s),) for r in range(1,m+1) for s in range(r+1)
            for t in patterns(m-r)]


def brute(y,ends,m):
    # Directly enumerate all H^m ordered draws on tiny tables.
    lev=np.cumsum(ends)-ends
    hist=dict.fromkeys(patterns(m),0)
    for tup in product(range(len(y)),repeat=m):
        counts={}
        for i in tup:
            a,b=counts.get(lev[i],(0,0))
            counts[lev[i]]=(a+1,b+y[i])
        hist[tuple(counts[a] for a in sorted(counts))]+=1
    dest=np.zeros(len(hist),np.uint64)
    assert LIB.weakrow(len(y),m,packed(y),packed(ends),dest,len(hist))==len(hist)
    assert list(map(int,dest))==list(hist.values())
    return list(hist.values())


def check():
    total=0
    for h in [2,3,4]:
        for n in range(1,9 if h<4 else 6):
            for v in product([0,1],repeat=h-1):
                y=np.arange(h)%2
                e=np.array(list(v)+[1])
                a=brute(y,e,n)
                b=brute(y[::-1],e,n)
                total+=2*h**n
                p=[int(x)*int(w) for x,w in zip(a,b)]
                low=sum(isqrt(z) for z in p)
                high=min(h**n,low+sum(z!=isqrt(z)**2 for z in p))
                assert affinity(y[None,:],y[::-1][None,:],e[None,:],n)==([low],[high])
    # All hits and all misses must both contribute exact self-affinity.
    for e in (np.ones(H,int),np.arange(H)==H-1,np.arange(H)%4==3):
        for y in (np.zeros(H,int),np.ones(H,int),np.arange(H)%2):
            assert score_bounds(y,y,e)==((H*PREC)**M,)*2
    z=np.zeros(H,int)
    assert score_bounds(z,1-z,np.ones(H,int))==(0,0)
    x=np.arange(H)%2
    t=x.copy()
    t[0],t[1]=1,0
    assert score_bounds(t,x,np.ones(H,int))==(((H-2)*PREC)**M,)*2
    print('BRUTE',total,'ordered draws',len(patterns(M)),'weak-order signatures')
    return total


def enclosure(row,tag,lo,hi):
    assert F(0)<=lo<=hi<=F(1,2)
    a=lo*OUT
    b=hi*OUT
    row[tag+'_lo']=a.numerator//a.denominator/OUT
    row[tag+'_hi']=-((-b.numerator)//b.denominator)/OUT
    row[tag+'_pass']=int(hi<=F(1,20))
    row[tag+'_fail']=int(lo>F(1,20))
    row[tag+'_hard']=int(lo>=F(2,5))


def via_affinity(row,tag,lower,upper):
    assert 0<=lower<=upper<=1
    assert upper-lower<F(1,10**10)
    # Bayes lower bound with the uniform prior via TV, minimax upper
    # bound valid for every prior by sqrt(pi*(1-pi)) <= 1/2.
    a=1-lower**(2*N)
    z=isqrt((a.numerator*OUT**2)//a.denominator)
    lo=max(F(0),F(OUT-z-1,2*OUT))
    hi=upper**N/2
    enclosure(row,tag,lo,hi)
    row[tag+'_rho_min']=float(lower)
    row[tag+'_rho_max']=float(upper)


def relabel(old,y,v):
    """Among all ways of assigning the new scores to the fixed identities.

    First two relabelings maximize unchanged positions for each label and
    level. Then match residual supplies and demands sorted or reverse-sorted.
    Third preserves the ordering of IDs within each correctness class.
    """
    asc=old.copy()
    rev=old.copy()
    mono=old.copy()
    minimum=0
    for z in (0,1):
        a=np.flatnonzero(y==z)
        b=np.flatnonzero(v==z)
        assert len(a)==len(b)
        mono[a]=old[b]
        tally=np.bincount(old[a],minlength=H)-np.bincount(old[b],minlength=H)
        demand=np.repeat(np.arange(H),np.maximum(0,-tally))
        extra=[]
        for k in np.flatnonzero(tally>0):
            extra.extend(a[old[a]==k][:tally[k]])
        assert len(extra)==len(demand)
        minimum+=len(extra)
        if extra:
            asc[extra]=demand
            rev[extra]=demand[::-1]
    for new in [asc,rev,mono]:
        assert np.all(np.sort(new)==old) and np.all(np.sort(new[y==1])==old[v==1])
    assert np.count_nonzero(asc!=old)==np.count_nonzero(rev!=old)==minimum
    return minimum,asc,rev,mono


def score_bounds(u,v,e):
    start=0
    lo=hi=0
    for t in np.flatnonzero(e):
        stop=int(t)+1
        w=stop-start
        x,y=int(u[start:stop].sum()),int(v[start:stop].sum())
        for prod in (x*y,(w-x)*(w-y)):
            assert type(prod) is int
            k=isqrt(prod*PREC*PREC)
            lo+=k
            hi+=k+int(k*k!=prod*PREC*PREC)
        start=stop
    assert start==H
    return lo**M,min(H*PREC,hi)**M

def evaluate(y,s,ref,plan):
    u,e=rank_arrays(y,s)
    u=np.asarray(u,dtype=int)
    v=reconstruct(u,plan)
    lev=np.cumsum(e,axis=1)-e
    Q=len(y)
    denom=Q*BASE
    ix=np.flatnonzero(np.any(u!=v,axis=1))
    assert len(ix)>0 and len(ix)<=len(plan)
    a,b=affinity(u[ix],v[ix],e[ix],M)
    row={k:ref[k] for k in ('key','domain','panel','scorer','named_robust','gap',
                              'word_lb','fixed','changed_ids','order_ub')}
    row['altered_rows']=len(ix)
    assert float(ref['word_lb'])>=.4
    via_affinity(row,'ties',F((Q-len(ix))*BASE+sum(a),denom),F((Q-len(ix))*BASE+sum(b),denom))
    # The remaining rows have identical weak orders and score-label counts.
    low=high=(Q-len(ix))*(H*PREC)**M
    minimum=0
    fixed=(Q-len(ix))*BASE
    maps={k:[((H,1),)]*Q for k in ['asc','rev','mono']}
    for t in ix:
        lo,hi=score_bounds(u[t],v[t],e[t])
        low+=lo
        high+=hi
        old=lev[t].astype(int)
        nc,*z=relabel(old,u[t],v[t])
        minimum+=nc
        fixed+=(H-nc)**M
        for k,new in zip(maps,z,strict=True):
            maps[k][t]=visits.polynomial(old.tolist(),new.tolist())
    # Independent of where the changed scores are attached within each label.
    size=Q*(H*PREC)**M
    floor=1<<65
    via_affinity(row,'scores',F(low*floor//size,floor),F(-(-high*floor//size),floor))
    row['min_ids']=minimum
    row['fixed_max_num']=fixed
    assert minimum<=int(ref['changed_ids']) and int(ref['fixed_num'])<=fixed
    f=F(fixed,denom)**N/2
    enclosure(row,'maxfixed',f,f)
    for tag,p in maps.items():
        l,h,_=visits.bracket(p,N,M,H)
        enclosure(row,tag,l,h)
    assert row['scores_hi']+1.e-12>=row['maxfixed_lo']
    assert row['scores_rho_max']<=row['ties_rho_max']+3.e-12
    assert row['ties_hi']+1.e-12>=row['scores_lo']
    return row


def summary(data,domain):
    sample=[r for r in data if r['domain']==domain]
    mean=lambda k:float(np.mean([float(r[k]) for r in sample]))
    z=dict(domain=domain,pairs=len(sample),any_extra=sum(int(r['changed_ids'])>r['min_ids'] for r in sample),
           mean_moves=mean('changed_ids'),mean_min=mean('min_ids'))
    print('REALIZATION',z)
    for t in ['ties','scores','maxfixed','asc','rev','mono']:
        vals=lambda k:[r[t+'_'+k] for r in sample]
        fields=dict(le05=sum(vals('pass')),gt05=sum(vals('fail')),
                    ambiguous=len(sample)-sum(vals('pass'))-sum(vals('fail')),
                    hard=sum(vals('hard')),
                    lo_median=float(np.median(vals('lo'))),
                    hi_median=float(np.median(vals('hi'))),
                    lo_min=min(vals('lo')),hi_max=max(vals('hi')))
        z.update({t+'_'+k:v for k,v in fields.items()})
        print('DISCLOSURE',domain,t,fields)
    return z


def main(code,pool,designs,ident,matched):
    job=events.progress(phase='check',total=1,unit='suite',interval=0)
    job.step(1,enumerated=check())
    reference=records(matched/'matched.csv')
    panels,common,_=pl.inputs(pool,designs)
    i=0
    rows=[]
    with job.phase('compare',total=75,unit='reversals') as phase:
        for kind,panel,_,info in groups(code,pool,panels,common):
            for scorer,y,s,_ in info:
                z=reference[i]
                i+=1
                assert [z['domain'],z['panel'],z['scorer']]==[kind,panel,scorer]
                if not int(z['named']):continue
                tab=json.loads((ident/'deterministic'/(z['key']+'.json')).read_bytes())
                r=evaluate(y,s,z,tab[str(N)]['plan'])
                rows.append(r)
                phase.step(len(rows),checked=len(rows))
    assert i==119 and len(rows)==75
    pl.write_csv(Path('out/disclosure.csv'),rows)
    with job.phase('report',total=2,unit='domains') as phase:
        stats=[]
        for k,domain in enumerate(['choice','code'],1):
            z=summary(rows,domain)
            stats.append(z)
            phase.row('modes',domain=domain,num=z['pairs'],ties=z['ties_le05'],
                      scores=z['scores_le05'],fixed=z['maxfixed_le05'],
                      direct=z['asc_le05'],reverse=z['rev_le05'],sorted=z['mono_le05'])
            phase.step(k,checked=len(rows))
        pl.write_csv(Path('out/disclosure_summary.csv'),stats)


if __name__=='__main__':
    main(*map(Path,sys.argv[1:]))
