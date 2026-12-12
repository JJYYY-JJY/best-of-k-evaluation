"""Cancel signed coefficients separately at each slate depth.

LP fits here use the contrast and budgets only. Quadratic risk certificates
are exact rational bounds. The comparison at the end uses each frozen law.
"""
from fractions import Fraction as F
from math import comb, lcm, sqrt
from pathlib import Path
import csv
import json
import sys
import numpy as np
from scipy.optimize import linprog, minimize_scalar
from logging_api import events
import mixed as mx
import mixed_transfer as mt
import merged
import nonuniform as nu
import pools
from mixed import G,K,L,B,UNIT,GRID


def solve(rows, target, eps, bounds, cache):
    """Separation over pairs. One maximally violated pair per depth suffices."""
    D=len(eps)
    initial=range(2,D+1)
    if not cache:
        for d in initial:
            if d in (16,24,26,D) or d<=4:
                cache.update((d,d-1,i) for i in range(d-1))
    index=mx.depths(D)
    start=np.arange(D)*(np.arange(D)+1)//2
    small=np.arange(1,D+1)
    for step in range(65):
        pairs=sorted(cache)
        k,i,j=np.array(pairs,dtype=int).T
        x=start[k-1]
        M=(rows[x+i]-rows[x+j])/2
        res=linprog(-target,A_ub=np.r_[M,-M],b_ub=np.tile(eps[k-1],2),
                    bounds=bounds,method='highs-ds',options=mx.OPTS)
        if not res.success:
            raise ArithmeticError(res.message)
        y=rows@res.x
        excess=np.maximum.reduceat(y,start)-np.minimum.reduceat(y,start)-2*eps
        if max(excess)<5e-7:
            costs=res.ineqlin.marginals
            z=np.zeros(len(index))
            v=(costs[len(pairs):]-costs[:len(pairs)])/2
            np.add.at(z,x+i,v)
            np.add.at(z,x+j,-v)
            return res.x,-res.fun,mx.unpack(index,z)
        old=len(cache)
        for d in small[excess>1.e-7]:
            values=y[start[d-1]:start[d-1]+d]
            pos,neg=int(values.argmax()),int(values.argmin())
            cache.add((int(d),max(pos,neg),min(pos,neg)))
        if len(cache)==old:
            raise ArithmeticError('pair proposal stalled')
    raise ArithmeticError('no LP proposal')


def matrices(d,r):
    if r:
        edges=np.unique(np.rint(GRID*(.5-.5*np.cos(np.pi*np.arange(r+1)/r))).astype(np.int64))
        x=edges/GRID
        stack=[np.diff(mx.ft.betacdf(d,x),axis=0).T]
        for k in range(d-1,0,-1):
            p=np.arange(1,k+1)[:,None]/(k+1)
            stack.append((1-p)*stack[-1][:-1]+p*stack[-1][1:])
        return np.vstack(stack[::-1]), np.diff(x**K-x**L),edges[1:]
    return (np.vstack([mx.lift(i,d).T for i in range(1,d+1)]),
            mx.lift(K,d)[:,-1]-mx.lift(L,d)[:,-1],None)


def fit(d,r=0):
    rows,target,_=matrices(d,r)
    cache=set()
    def query(z):
        _,val,c=solve(rows,target,mx.prices(d,z,0.),(-1.,1.),cache)
        return val/sqrt(1+z),c
    best=minimize_scalar(lambda z:-query(z)[0],bounds=(4.,25.),method='bounded',
                         options={'xatol':.04})
    val,c=query(best.x)
    return best.x,val,c


def integral(C,D):
    """De Casteljau with one common integer denominator per level."""
    denom=lcm(comb(D,K),comb(D,L),*(UNIT*comb(D,d) for d in C))
    w=[comb(i,K-1)*(denom//comb(D,K))-comb(i,L-1)*(denom//comb(D,L)) for i in range(D)]
    for d,vec in C.items():
        for i in range(D):
            w[i]-=sum(x*comb(i,j)*comb(D-i-1,d-1-j) for j,x in enumerate(vec)
                      if x)*(denom//(UNIT*comb(D,d)))
    if sum(map(abs,w))*100000<denom:
        return F(sum(map(abs,w)),denom)
    def subdivide(u,level):
        a,b=sum(map(abs,u)),abs(sum(u))
        if level==0 or a==b:
            return a<<(level*D)
        left,right=[],[]
        for i in range(D):
            left.append(u[0]<<(D-i-1))
            right.append(u[-1]<<(D-i-1))
            u=[a+b for a,b in zip(u,u[1:])]
        return subdivide(left,level-1)+subdivide(right[::-1],level-1)
    return F(subdivide(w,11),denom<<(11*D))


def menu(z):
    order=sorted(z,key=lambda d:-np.linalg.norm(z[d],1)*sqrt(d))
    opts={tuple(sorted(set(order[:r]+[max(z)]))) for r in (1,2,4,8,len(z))}
    best=None
    for kept in sorted(opts):
        vec={d:np.zeros(d) for d in kept}
        for d,v in z.items():
            t=next(i for i in kept if i>=d)
            vec[t]+=mx.lift(d,t)@v
        C={}
        for d,x in vec.items():
            w=[round(v*UNIT) for v in x]
            w[int(abs(x).argmax())]-=sum(w)
            if any(w):
                C[d]=w
        if not C:
            continue
        ds=sorted(C)
        S=[F(sum(map(abs,C[d])),UNIT) for d in ds]
        n=mx.spend(ds,np.array(S,float),B)
        if not n:
            continue
        R=integral(C,max(K,max(ds)))
        scale=mx.scales(R,S,n)
        risk=mx.risk(R,S,n,scale)
        if best is None or risk<best[0]:
            rows=[dict(d=d,n=count,C=C[d],alpha=str(t))
                  for d,count,t in zip(ds,n,scale,strict=True)]
            best=risk,dict(groups=rows,residual=str(R),upper_sq=str(risk))
    return best


def lower(D,res,z):
    rows,target,stops=matrices(D-1,res)
    eps=mx.prices(D,z,0.)
    h,value,_=solve(rows,target,eps[:-1],(-eps[-1],eps[-1]),set())
    runs=[]
    for stop,v in zip(stops,h,strict=True):
        h0=round(UNIT*v)
        if runs and h0==runs[-1][1]:
            runs[-1][0]=int(stop)
        else:
            runs.append([int(stop),h0])
    peak=max(abs(v) for _,v in runs)
    vals=[0]*(D-1)
    target=0
    for i,(stop,v) in enumerate(runs):
        step=v-(runs[i+1][1] if i+1<len(runs) else 0)
        target+=step*(stop**K-stop**L*GRID**(K-L))
        for j,a in enumerate(mx.ft._cdf_ints(D-1,stop)):
            vals[j]+=step*a
    target=F(target,UNIT*GRID**K)
    assert target>0
    def price(d,x,y):
        assert x<y
        return F(x*x,d*(y*y-x*x))
    p=price(D,peak,UNIT)
    den=UNIT*GRID**(D-1)
    for d in range(D-1,0,-1):
        p=max(p,price(d,max(vals)-min(vals),2*den))
        vals=[(d-1-j)*vals[j]+(j+1)*vals[j+1] for j in range(d-1)]
        den*=d
    p=F(-((-p*UNIT)//1),UNIT)
    risk=target**2/(4*(1+G*p))
    return risk,dict(runs=runs,limit=D,price=str(p),offset='0',target=str(target),
                       lower_sq=str(risk))


def usage(mass,freq,r):
    C=np.asarray(r['C'],float)
    assert C.sum()==0 and abs(C).sum()<4.e15
    amounts=np.empty(len(mass))
    status=merged.lib.active(*mass.shape,len(C),np.ascontiguousarray(mass),C,amounts)
    if status:
        raise ArithmeticError('invalid active probability')
    return float(freq@amounts)*r['n']


def trial(groups,code,pool,baseline,fresh,prior):
    merged.lib.active.argtypes=merged.lib.blocknorm.argtypes
    merged.lib.active.restype=merged.lib.blocknorm.restype
    with (prior/'merged.csv').open(newline='') as f:
        refs={(r['domain'],r['panel'],r['score']):r for r in csv.DictReader(f)}
    assert len(refs)==135
    comps=[(v['n'],np.array(v['C'])*float(F(v['alpha']))/UNIT) for v in groups]
    for key,y,s,p in mt.load_cells(code,pool,baseline,fresh):
        x,delta,*_=mt.population(y,s,p)
        if p is None:
            p=np.full(y.shape,1/y.shape[1])
        mass,_=nu._groups(y,s,p)
        vals,freq=np.unique(mass,axis=0,return_counts=True)
        freq=freq/freq.sum()
        a,v,count=mt.integrate(comps,x,False)
        raw=(a-delta)**2+v
        gain,_=merged.advantages(vals,freq,comps)
        labels=sum(usage(vals,freq,g) for g in groups)
        assert -1e-12<=labels<=count+1e-10 and -1e-12<=gain<=v+1.e-12
        ref=refs.pop(key)
        yield dict(domain=key[0],panel=key[1],score=key[2],delta=delta,raw=raw,
                   tied=raw-gain,labels=labels,bias=a-delta,
                   **{k:float(ref[k]) for k in ('direct24','affine26','eight','zero')})
    assert not refs


def main(code,pool,baseline,fresh,prior):
    configs=[(32,0),(48,0),(72,0),(36,144),(48,216),(72,256)]
    job=events.progress(phase='candidate',total=len(configs),unit='menus',interval=0)
    best=None
    for i,(d,r) in enumerate(configs,1):
        try:
            z,val,c=fit(d,r)
            hi,primal=menu(c)
            if best is None or hi<best[0]:
                best=hi,primal,z
            print('UPPER',d,r,z,val*50,100*sqrt(hi),mx.summary(primal))
        except ArithmeticError as exc:
            print('NO_PROPOSAL',d,r,exc)
        job.step(i)
    assert best
    hi,primal,z=best
    counts=mx.summary(primal)
    with job.phase('lower',total=2,unit='profiles') as stage:
        low=F(0)
        for i,(d,r) in enumerate([(96,256),(240,448)],1):
            try:
                value,dual=lower(d,r,z)
                if value>low:
                    low,proof=value,dual
                print('LOWER',d,r,100*sqrt(value))
            except ArithmeticError as exc:
                print('NO_PROFILE',d,r,exc)
            stage.step(i)
        assert 0<low<=hi
        scores=sum(d*n for d,n in counts)
        N=sum(n for d,n in counts)
        assert scores<=G and N<=B and all(sum(g['C'])==0 for g in primal['groups'])
        print('BRACKET',100*sqrt(low),100*sqrt(hi),sqrt(hi/low),'spent',scores,N,counts)
        Path('out/balanced.json').write_text(json.dumps(dict(G=G,B=B,L=L,K=K,UNIT=UNIT,
            GRID=GRID,primal=primal,dual=proof),indent=1)+'\n')
    with job.phase('transfer',total=135,unit='policies') as stage:
        data=[]
        for i,row in enumerate(trial(primal['groups'],code,pool,baseline,fresh,prior),1):
            data.append(row)
            stage.step(i,checked=len(data))
        assert len(data)==135
        stats=[]
        for dom in ('choice','code','fresh'):
            records=[r for r in data if r['domain']==dom]
            def mean(k):return float(np.mean([r[k] for r in records]))
            def better(k):return sum(r['tied']<r[k]-1.e-14 for r in records)
            summary=dict(domain=dom,cells=len(records),labels=mean('labels'),
                         rank=mean('raw')*1e5,aware=mean('tied')*1e5,
                         beats_common=better('affine26'),beats_direct=better('direct24'),
                         beats_mix=better('eight'),beats_zero=better('zero'))
            print('SUMMARY',summary)
            stage.row('balanced',**summary)
            stats.append(summary)
        pools.write_csv(Path('out/balanced.csv'),data)
        pools.write_csv(Path('out/balanced_summary.csv'),stats)


if __name__=='__main__':
    main(*map(Path,sys.argv[1:]))
