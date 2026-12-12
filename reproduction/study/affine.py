"""Nonadaptive affine one-label minimax estimation at every relevant common depth."""
from fractions import Fraction as F
from math import sqrt, ceil
from pathlib import Path
import json
import sys
import numpy as np
from scipy.special import softmax

from logging_api import events
import frontier as ft
import pools as pl
from finite import L, K, G, START, STOP, DEN, res
from matched import records


def affine_bound(n,S,R):
    """Choose shrinkage for this proposal, then maximize an exact quadratic."""
    if not S:
        return F(1),R**2/4
    # A rough numerical root suffices. The next bound applies to ANY alpha.
    ratio=float(R/S)
    lo,hi=0.,1/sqrt(1+sqrt(n))
    for _ in range(40):
        z=(lo+hi)/2
        if 1-2*z*z-(n-1)*z**4>n*ratio*z:
            lo=z
        else:
            hi=z
    alpha=F(round((1-lo**2)*10**12),10**12)
    U,V=S*(1-alpha),S*alpha
    def risk(x):
        return ((R+U*x)**2+V**2*(1-x*x)/n)/4
    candidates=[risk(F(0)),risk(F(1))]
    den=V**2/n-U**2
    if den>0:
        t=R*U/den
        if 0<t<1:
            candidates.append(risk(t))
    return alpha,max(candidates)


def proposal(d,n,E,grid,refine):
    C,h=ft.solve_lp(d,L,K,E,grid=grid,refine=refine)
    S=F(sum(map(abs,C)),DEN)
    e=F(E,ft.EPS)
    H,scale=ft.dual_lower(d,L,K,E,h)
    lo=(H/2)**2*(1-e**2)/(1+(n-1)*e**2)
    _,R=ft.l1_box(*res(d,C))
    alpha,hi=affine_bound(n,S,R)
    assert lo<=hi and lo>0
    target=S*(1-2*e**2-(n-1)*e**4)-n*e*R
    return dict(E=E,C=C,h=h,S=S,R=R,lower=lo,upper=hi,scale=scale,value=H/2,
                derivative=target,alpha=alpha)


def design(tag,d,n):
    # Bisection localizes the stationary point. Feasibility of the final
    # primal and dual witnesses, independent of all bisection choices,
    # proves the reported continuous risk interval.
    start=1
    end=ceil(ft.EPS/sqrt(1+sqrt(n)))
    best_lo=best_hi=None
    count=0
    trials=[(192,0)]*7+[(384,1)]*4+[(768,2)]*4+[(1536,2)]*4+[(2048,3)]*4
    for idx,(grid,refine) in enumerate(trials):
        E=(start+end)//2
        try:
            a=proposal(d,n,E,grid,refine)
        except ArithmeticError:
            continue
        count+=1
        if best_lo is None or a['lower']>best_lo['lower']:
            best_lo=a
        if best_hi is None or a['upper']<best_hi['upper']:
            best_hi=a
        if a['derivative']>0:
            start=E
        else:
            end=E
        if best_hi['upper']-best_lo['lower']<F(1,10**10):
            break
        # Reopen a small window at transitions to finer LP meshes, where
        # an approximate subgradient may have pointed the wrong way.
        if idx in (6,10,14,18):
            pad=max(1,(end-start)//2)
            start=max(1,start-pad)
            end=min(ceil(ft.EPS/sqrt(1+sqrt(n))),end+pad)
    if not best_hi or not best_lo:
        raise ArithmeticError('No witness')
    x,y=best_lo,best_hi
    lo,hi=x['lower'],y['upper']
    assert 0<lo<=hi and y['S']>0
    proof=dict(tag=tag,d=d,L=L,K=K,n=n,E=x['E'],C=y['C'],runs=x['h'],grid=ft.GRID,
               denom=DEN,eps_denom=ft.EPS,scale=str(x['scale']),lower=str(x['value']),
               alpha=str(y['alpha']))
    record=dict(tag=tag,d=d,n=n,lo=sqrt(float(lo)),hi=sqrt(float(hi)),
                width=sqrt(float(hi))-sqrt(float(lo)),certified_lower_sq=str(lo),
                certified_upper_sq=str(hi),alpha=float(y['alpha']),S=float(y['S']),
                R=float(y['R']),e=x['E']/ft.EPS,steps=count)
    return record,proof


def fresh(root,proof):
    """Transfer the short-log design to all 16 fixed categorical systems."""
    assert (proof['d'],proof['n'],proof['tag'])==(8,500,'short')
    coef=np.array(proof['C'])*float(F(proof['alpha']))/DEN
    S=abs(coef).sum()
    results=[]
    for r in records(root/'prospective_curves.csv'):
        panel=r['panel']
        with np.load(root/(panel+'_'+r['generator']+'.npz'),allow_pickle=False) as f:
            y=f['y']
            p=softmax(np.where(f['legal'],f['logits'],-np.inf),axis=1)
        with np.load(root/(panel+'_'+r['source']+'.npz'),allow_pickle=False) as f:
            score=f[r['ranker']]
        # Integrate over each original score interval without using the
        # labels or score probabilities to select the rank distribution.
        order=np.argsort(score,axis=1,kind='stable')
        x=np.zeros(8)
        for yy,pp,ss,jj in zip(y,p,score,order):
            starts=np.r_[0,1+np.flatnonzero(np.diff(ss[jj])!=0)]
            weight=np.add.reduceat(pp[jj],starts)
            hits=np.add.reduceat((pp*(yy-.5))[jj],starts)
            cdf=np.minimum(1.,np.r_[0.,np.cumsum(weight)])
            average=np.divide(hits,weight,out=np.zeros_like(hits),where=weight>0)
            x+=average@np.diff(ft.betacdf(8,cdf),axis=0)
        x/=len(y)
        assert abs(x[-1]+.5-float(r['A8']))<1.e-12
        delta=float(r['delta'])
        mu=float(coef@x)
        risk=(mu-delta)**2+(S**2/4-mu**2)/500
        results.append({k:r[k] for k in ('panel','generator','source','ranker')}|
                       dict(delta=delta,center=mu,bias=mu-delta,mse=risk,rmse=sqrt(risk)))
    assert len(results)==16
    print('SHORT TRANSFER',float(np.mean([r['rmse'] for r in results])),
          'mean RMSE, fraction')
    pl.write_csv(Path('out/affine_fresh.csv'),results)

def main(root):
    jobs=[('short',8,500),('shallow_bound',8,G),('capped_bound',15,300)]+[
        ('depth',d,G//d) for d in range(START,STOP)]
    job=events.progress(phase='certify',total=len(jobs),unit='designs',interval=0)
    cert=[]
    rows=[]
    for j,(tag,d,n) in enumerate(jobs,1):
        row,witness=design(tag,d,n)
        cert.append(witness)
        rows.append(row)
        print('AFFINE',{k:v for k,v in row.items() if not k.endswith('_sq')})
        job.step(j,risk=100*row['hi'])
    pl.write_csv(Path('out/affine.csv'),rows)
    Path('out/affine_certificates.json').write_text(
        json.dumps(dict(G=G,depth_min=START,depth_stop=STOP,designs=cert),indent=1)+'\n')
    with job.phase('check',total=2,unit='budgets') as phase:
        def lower(r):return F(r['certified_lower_sq'])
        def upper(r):return F(r['certified_upper_sq'])
        # d>=48 has at most 100 slates. The dual h=e sign(g), e^2=1/11,
        # gives RMSE >= ||g||_1 / (2*(1+sqrt(100))) = 1/44 for doubling.
        deep=F(1,44**2)
        for i,cap in enumerate([G,300],1):
            cases=[r for r in rows[3:] if r['n']<=cap]
            chosen=min(cases,key=upper)
            rival=min([lower(r) for r in cases if r is not chosen]+[deep,lower(rows[i])])
            runner=min([r for r in cases if r is not chosen],key=lower)
            strict=upper(chosen)<rival
            print('OPTIMUM',cap,chosen['d'],chosen['n'],chosen['lo'],chosen['hi'],
                  'runner',runner['d'],sqrt(float(rival)),'strict',strict)
            if not strict:
                print('OVERLAP',[r['d'] for r in cases if lower(r)<=upper(chosen)])
            phase.row('best',cap=cap,depth=chosen['d'],labels=chosen['n'],rmse=100*chosen['hi'],
                      competitor=100*sqrt(float(rival)),separate=int(strict))
            phase.step(i)
    with job.phase('transfer',total=1,unit='domain') as phase:
        fresh(root,cert[0])
        phase.step(1)


if __name__=='__main__':
    main(Path(sys.argv[1]))
