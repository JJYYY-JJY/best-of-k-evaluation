"""Only transfer a negative rank when its score is below the winner's.

A slate can supply at most one label. Every tied block in the deep slate
gets its exact adjustment for the corresponding event on a random subset.
The depth schedule, signed coefficients and rule use no benchmark data.
"""
import csv
import json
from math import comb, sqrt
from fractions import Fraction as F
from itertools import combinations, product
from pathlib import Path
import sys
import numpy as np
from logging_api import events
import mixed_transfer as mt
import nonuniform as nu
import pools
from skip import N1,N2,N,M,D,R,A,LIB

LIB.jointnorm.argtypes=LIB.adjusted.argtypes
LIB.jointnorm.restype=LIB.adjusted.restype


def envelope():
    # Degree elevation in the within-prefix atom frequency.
    k=90
    bound=F(13,10)
    largest=F(0)
    for j in range(1,k+1):
        prob=F(sum((9 if i<5 else 10)*comb(j,i)*comb(k-j,15-i)
                   for i in range(3,16)),10*comb(k,15))
        denom=1-F(comb(k-j,3),comb(k,3))
        largest=max(largest,prob/denom)
    assert largest<bound
    sigma=R+R*R/(1-R)*F(3,8)
    tau=3*R-R*R/(1-R)
    assert tau>0
    root=F(4,7)*sigma/(sigma+tau)
    upper=F(29875,10**6)
    assert root**4*(3*sigma/7)**3<upper**3
    inc=upper*bound
    # Square and rationalize the target comparison.
    rmse=F(206411,10**7)
    v=((1+inc)/(9*rmse**2)-(1+N))/2
    assert v>0 and v*v<N
    print('BOUND',float(largest),float(inc),100*sqrt(1+float(inc))/(3*(1+sqrt(N))))
    return dict(degree=k,largest=str(largest),bound=str(bound),sigma=str(sigma),
                tau=str(tau),peak_ninth=str(root),inflation=str(inc),upper=str(rmse))


def offsets(v,d,a):
    """Amount removed from the block of ranks i-j+1,...,i, one-based."""
    m=len(v)
    missing=np.r_[0.,v[::-1].cumsum()]
    out=np.zeros((d+1,d+1))
    for i in range(1,d+1):
        for j in range(1,i+1):
            out[i,j]=a*sum(missing[k]*comb(j,k)*comb(i-j,m-k)
                            for k in range(1,min(j,m)+1))/comb(d,m)
    return out


def joint(mass,c,off):
    out=np.empty((len(mass),2))
    assert off.shape==(len(c)+1,len(c)+1)
    status=LIB.jointnorm(*mass.shape,len(c),np.ascontiguousarray(mass,dtype=float),
                         np.ascontiguousarray(c,dtype=float),np.ascontiguousarray(off,dtype=float),out)
    if status:
        raise ArithmeticError(f"transfer DP status {status}")
    return out


def tiny():
    total=0
    for d,m,v in [(6,4,[.2,.8,0.,0.]),(5,3,[0.,1.,0.])]:
        v=np.array(v)
        c=mt.lift(4,d)[:,-1]-mt.lift(2,d)[:,-1]
        a=.15
        long=c+a*(mt.lift(m,d)@v)
        off=offsets(v,d,a)
        p=np.array([.5,.2,.3])
        verify=np.zeros(2)
        for draw in product(range(len(p)),repeat=d):
            arr=np.sort(draw)
            short=np.zeros(len(p))
            for indices in combinations(arr,m):
                w=v*(np.asarray(indices)<indices[-1])
                short-=a*np.bincount(indices,weights=w,minlength=len(p))/comb(d,m)
            size=np.bincount(arr,minlength=len(p))
            deep=np.bincount(arr,weights=long,minlength=len(p))-off[size.cumsum(),size]
            np.testing.assert_allclose(short+deep,np.bincount(arr,weights=c,minlength=len(p)),
                                       rtol=0,atol=2e-15)
            norm=abs(deep).sum()
            verify+=p[arr].prod()*np.array([norm,norm*norm])
            total+=1
        np.testing.assert_allclose(joint(p[None],long,off)[0],verify,rtol=0,atol=1e-13)
    print('CHECKED',total)


def tops(mass,d):
    s=np.zeros_like(mass)
    s[:,1:]=mass[:,:-1].cumsum(axis=1)
    q,j=np.nonzero(mass)
    z=np.arange(1,d+1)
    law=mass[q,j,None]**z*s[q,j,None]**(d-z)*np.array([comb(d,k) for k in z])
    law/=len(mass)
    assert abs(law.sum()-1)<2e-12
    return law


def evaluate(code,pool,base,fresh,prior,original):
    a=float(A)
    v=np.zeros(M)
    v[[10,12]]=(.1,.9)
    short=-a*v
    long=mt.weights(D)+a*(mt.lift(M,D)@v)
    assert long[:-1].max()<=1e-15 and abs(long[-1]-1/3)<1e-15
    off=offsets(v,D,a)
    removed=v[::-1].cumsum()
    with (prior/'merged.csv').open(newline='') as f:
        ref={(r['domain'],r['panel'],r['score']):r for r in csv.DictReader(f)}
    with (original/'skip.csv').open(newline='') as f:
        skip={(r['domain'],r['panel'],r['score']):r for r in csv.DictReader(f)}
    lam=sqrt(N)/(1+sqrt(N))
    for key,y,s,p in mt.load_cells(code,pool,base,fresh):
        x,delta,*_=mt.population(y,s,p)
        if p is None:
            p=np.full(y.shape,1/y.shape[1])
        mass,labels=nu._groups(y,s,p)
        values,freq=np.unique(mass,axis=0,return_counts=True)
        freq=freq/freq.sum()
        # Compute mean correction from maximum multiplicity. The direct
        # expression weights by the conditional label at that maximum.
        law=tops(mass,M)
        q,j=np.nonzero(mass)
        score=labels[q,j,1]-.5
        adjust=a*float(score@(law@removed))
        mu1=(mt.lift(M)@short)@x+adjust
        mu2=(mt.lift(D)@long)@x-adjust
        assert abs(mu1+mu2-delta)<1e-12
        p1=law.sum(axis=0)
        p2=tops(mass,D).sum(axis=0)
        active1=float(p1[:4].sum())
        active2=float(p2[:16].sum())
        norm=a*a*float(p1@(1-removed)**2)
        first,deep=freq@joint(values,long,off)
        # Independent check of mean absolute coefficient. The sole
        # positive block is the top, unchanged by the transfer.
        pos=np.array([(comb(D-z,8)-comb(D-z,16))/comb(D,8) for z in range(1,D+1)])
        assert abs(first-(2*p2@pos-a*(p1@(1-removed))))<1e-12
        var=(norm/4-mu1*mu1)/N1+(deep/4-mu2*mu2)/N2
        risk=lam*lam*var+(1-lam)**2*delta**2
        count=N1*active1+N2*active2
        old=skip.pop(key)
        assert var>=-1e-14 and count<=float(old['labels'])+1e-10
        assert risk<(.0206411)**2
        info=ref.pop(key)
        yield dict(domain=key[0],panel=key[1],score=key[2],delta=delta,paid15=active1,
                   paid24=active2,labels=count,unbiased=var,shrunk=risk,
                   constant=float(old['shrunk']),**{k:float(info[k])
                   for k in ('direct16','direct24','affine26','two','eight','zero')})
    assert not skip and not ref


def main(*paths):
    job=events.progress(phase='proof',total=1,unit='suite',interval=0)
    tiny()
    doc=envelope()
    Path('out/top_certificate.json').write_text(json.dumps(doc,indent=1)+'\n')
    job.step(1)
    data,stats=[],[]
    with job.phase('transfer',total=135,unit='configurations') as phase:
        for i,row in enumerate(evaluate(*paths),1):
            data.append(row)
            phase.step(i,checked=i)
        assert len(data)==135
        for dom in ('choice','code','fresh'):
            rows=[r for r in data if r['domain']==dom]
            def mean(k):return float(np.mean([v[k] for v in rows]))
            def wins(k):return int(sum(v['shrunk']<v[k]-1e-14 for v in rows))
            summary=dict(domain=dom,cells=len(rows),labels=mean('labels'),paid15=mean('paid15'),
                         paid24=mean('paid24'),unbiased=1e5*mean('unbiased'),shrunk=1e5*mean('shrunk'),
                         beats_mix=wins('eight'),beats_two=wins('two'),beats_direct=wins('direct24'),
                         beats_common=wins('affine26'),beats_zero=wins('zero'),beats_skip=wins('constant'))
            print('TOP',summary)
            stats.append(summary)
            phase.row('comparison',**summary)
        pools.write_csv(Path('out/top.csv'),data)
        pools.write_csv(Path('out/top_summary.csv'),stats)


if __name__=='__main__':
    main(*map(Path,sys.argv[1:]))
