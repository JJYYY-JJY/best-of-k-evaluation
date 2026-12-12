"""Account for omitted all-tie slates using the larger depth.

The coefficients are fixed before inspecting any population. The lower-bound
search is independent of those populations. All rounded profiles are verified
as exact rational witnesses before any comparison.
"""
import csv
import json
from math import comb, sqrt
from fractions import Fraction as F
from pathlib import Path
import sys
import numpy as np
from scipy.stats import binom
from scipy.optimize import minimize_scalar

from logging_api import events
import mixed_transfer as mt
import frontier as ft
import nonuniform as nu
import pools
import merged


N1,N2,M,D=104,135,15,24
N=N1+N2
R=F(N1,N)
A=2*R/3
W=(2,3,4,3,2)
J=(-2,-1,0,1,2)
LIB=merged.lib
LIB.adjusted.argtypes=LIB.blocknorm.argtypes+[merged.F64]
LIB.adjusted.restype=LIB.blocknorm.restype


def envelope():
    # The variance inflation is bounded by 1 + sum_s F(p_s).
    # For all p<=1/2, F(p)<=small*p. At most one p can exceed 1/2.
    coef=[F(0)]*(D+1)
    coef[M]+=R
    for j in range(2*M-D,M+1):
        w=F(comb(M,j)*comb(D-M,M-j),comb(D,M))
        coef[2*M-j]+=R**2*w/(1-R)
    coef[D]-=1/(1-R)
    small=sum(max(c,F(0))/2**(i-1) for i,c in enumerate(coef) if c)
    def val(t):
        return sum(c*t**i for i,c in enumerate(coef))
    # Taylor upper bound using a global bound for the second derivative.
    samples=4096
    h=F(1,samples)
    mx,k=max((val(j*h),j) for j in range(samples//2,samples+1))
    curvature=sum(abs(c)*i*(i-1) for i,c in enumerate(coef))
    # Linear interpolation has error <= max|F''| h^2 / 8.
    upper=mx+curvature*h*h/8+small/2
    assert 0<mx<upper<F(15,1000) and small<upper
    print('INFLATION',float(mx),float(k*h),float(small),float(upper))
    print('SKIP_RMSE',100*sqrt(1+float(mx))/(3*(1+sqrt(N))),
          100*sqrt(1+float(upper))/(3*(1+sqrt(N))))
    return dict(low=str(mx),p=str(k*h),high=str(upper),grid=samples)


def posterior(n,e):
    # A rational lower bound on the five-point Bayes risk.
    a,b=e.numerator,e.denominator
    den=4*sum(W)*(4*b)**n
    u=1<<96
    value=0
    for k in range(n+1):
        probs=[w*(2*b+j*a)**k*(2*b-j*a)**(n-k) for w,j in zip(W,J)]
        q=sum(probs)
        z=sum(i*t for i,t in zip(J,probs))
        v=sum(i*i*t for i,t in zip(J,probs))
        value+=u*comb(n,k)*(v*q-z*z)//(den*q)
    return F(value,u)


def coinrisk(n,e):
    x=np.array(J)/2
    mass=binom.pmf(np.arange(n+1)[:,None],n,(1+e*x)/2)*np.array(W)[None,:]
    return (((mass@(x*x))-(mass@x)**2/mass.sum(axis=1)).sum()/sum(W))


def step(d):
    n=4800//d
    def score(e):
        E=int(round(e*ft.EPS))
        try:
            _,runs=ft.solve_lp(d,8,16,E,grid=200,refine=1)
        except ArithmeticError:
            return 0.
        val,_=ft.dual_lower(d,8,16,E,runs)
        return -50*float(val)*sqrt(coinrisk(n,e))
    opt=minimize_scalar(score,bounds=(.18,.48),method='bounded',options={'xatol':.001})
    result=None
    for E in {round(opt.x*ft.EPS),round(opt.x*100)*1000000}:
        try:
            _,runs=ft.solve_lp(d,8,16,E,grid=640,refine=2)
        except ArithmeticError:
            continue
        val,scale=ft.dual_lower(d,8,16,E,runs)
        e=F(E,ft.EPS)
        prior=posterior(n,e)
        assert abs(float(prior)-coinrisk(n,float(e)))<3.e-14
        lo=prior*(val/2)**2
        proof=dict(d=d,n=n,E=E,eps_denom=ft.EPS,runs=runs,
                   scale=str(scale),lower=str(val/2),risk=str(lo))
        if result is None or result[0]<lo:
            result=(lo,proof)
    if result is None:
        raise ArithmeticError('no five-point certificate')
    lo,proof=result
    print('STRENGTH',d,n,proof['E'],100*sqrt(lo))
    return proof


def adjusted(mass,c,offset):
    out=np.empty((len(mass),2))
    status=LIB.adjusted(*mass.shape,len(c),np.ascontiguousarray(mass,dtype=float),
                        np.ascontiguousarray(c,dtype=float),np.ascontiguousarray(offset,dtype=float),out)
    if status:
        raise ArithmeticError(f"block law failed {status}")
    return out


def check():
    # All short subsets of one observed deep slate are equally likely.
    # Use reduced depths and tied scores to check the compensation identity.
    from itertools import combinations,product
    d,m=5,3
    v=np.array([.2,.8,0])
    c=mt.lift(4,d)[:,-1]-mt.lift(2,d)[:,-1]
    a=.3
    long=c+a*mt.lift(m,d)@v
    offset=a*np.array([comb(t,m)/comb(d,m) for t in range(d+1)])
    p=np.array([.5,.2,.3])
    total=np.zeros(2)
    for draw in product(range(len(p)),repeat=d):
        arr=np.sort(draw)
        short=np.zeros(len(p))
        for b in combinations(arr,m):
            if b[0]!=b[-1]:
                short-=a*np.bincount(b,weights=v,minlength=len(p))/comb(d,m)
        deep=np.bincount(arr,weights=long,minlength=len(p))-offset[np.bincount(arr,minlength=len(p))]
        np.testing.assert_allclose(short+deep,np.bincount(arr,weights=c,minlength=len(p)),
                                   rtol=0,atol=2.e-15)
        size=abs(deep).sum()
        total+=p[arr].prod()*np.array([size,size*size])
    np.testing.assert_allclose(adjusted(p[None,:],long,offset)[0],total,rtol=0,atol=2.e-14)


def evaluate(code,pool,baseline,fresh,prior):
    a=float(A)
    v=np.zeros(M)
    v[[10,12]]=[.1,.9]
    short=-a*v
    long=mt.weights(D)+a*(mt.lift(M,D)@v)
    off=a*np.array([comb(t,M)/comb(D,M) for t in range(D+1)])
    with (prior/'merged.csv').open(newline='') as f:
        reference={(r['domain'],r['panel'],r['score']):r for r in csv.DictReader(f)}
    lam=sqrt(N)/(1+sqrt(N))
    for key,y,s,p in mt.load_cells(code,pool,baseline,fresh):
        ref=reference.pop(key)
        x,delta,*_=mt.population(y,s,p)
        if p is None:
            p=np.full(y.shape,1/y.shape[1])
        mass,labels=nu._groups(y,s,p)
        values,freq=np.unique(mass,axis=0,return_counts=True)
        freq=freq/freq.sum()
        f=float(np.sum(mass**M*(labels[...,1]-.5))/len(y))
        z1=float(np.sum(mass**M)/len(y))
        z2=float(np.sum(mass**D)/len(y))
        mu1=(mt.lift(M)@short)@x+a*f
        mu2=(mt.lift(D)@long)@x-a*f
        assert abs(mu1+mu2-delta)<2e-12
        deep=float(freq@adjusted(values,long,off)[:,1])
        var=(a*a*(1-z1)/4-mu1*mu1)/N1+(deep/4-mu2*mu2)/N2
        assert var>=-2.e-14
        risk=lam**2*var+(1-lam)**2*delta**2
        use=N1*(1-z1)+N2*(1-z2)
        yield dict(domain=key[0],panel=key[1],score=key[2],delta=delta,skip15=z1,
                   skip24=z2,labels=use,unbiased=var,shrunk=risk,
                   **{k:float(ref[k]) for k in ('direct24','affine26','two','eight','zero')})
    assert not reference


def main(code,pool,baseline,fresh,prior):
    job=events.progress(phase='envelope',total=1,unit='proof',interval=0)
    check()
    env=envelope()
    job.step(1)
    profiles=[]
    with job.phase('prior',total=7,unit='depths') as phase:
        for i,d in enumerate(range(24,31),1):
            proof=step(d)
            profiles.append(proof)
            phase.step(i,checked=i)
        Path('out/skip_certificate.json').write_text(json.dumps(
            dict(envelope=env,profiles=profiles),indent=1)+'\n')
    data,stats=[],[]
    with job.phase('transfer',total=135,unit='configurations') as stage:
        for i,row in enumerate(evaluate(code,pool,baseline,fresh,prior),1):
            data.append(row)
            stage.step(i,checked=i)
        assert len(data)==135
        for domain in ('choice','code','fresh'):
            a=[r for r in data if r['domain']==domain]
            def avg(k):return float(np.mean([v[k] for v in a]))
            def wins(k):return int(sum(v['shrunk']<v[k]-1e-14 for v in a))
            report=dict(domain=domain,cells=len(a),labels=avg('labels'),skip15=avg('skip15'),
                        skip24=avg('skip24'),unbiased=1.e5*avg('unbiased'),shrunk=1.e5*avg('shrunk'),
                        beats_mix=wins('eight'),beats_two=wins('two'),beats_direct=wins('direct24'),
                        beats_common=wins('affine26'),beats_zero=wins('zero'))
            print('TRANSFER',report)
            stats.append(report)
            stage.row('rates',**report)
        pools.write_csv(Path('out/skip.csv'),data)
        pools.write_csv(Path('out/skip_summary.csv'),stats)


if __name__=='__main__':
    main(*map(Path,sys.argv[1:]))
