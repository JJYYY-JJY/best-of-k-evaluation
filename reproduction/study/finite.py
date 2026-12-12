"""Finite, distribution-free, common-depth certification of one-label testing.

One shared integer depth from one to G, with n=floor(G/d) independent logs.
The proof can give every depth as many labels as logs. A winning design
using <=300 labels automatically wins under the additional hard cap too.
"""
from decimal import Decimal
from fractions import Fraction as F
from math import comb, lcm
from pathlib import Path
import json

from logging_api import events
import frontier as ft
import pools as pl

L,K,G=8,16,4800
START,STOP=8,48
LEVEL=F(1,20)
DEN=ft.COEF


def res(d,c):
    """Write g-B_d c in the normalized rank basis at max(K,d)."""
    m=max(K,d)
    D=lcm(comb(m,L),comb(m,K),DEN*comb(m,d))
    nums=[]
    for i in range(m):
        u=comb(i,K-1)*(D//comb(m,K))-comb(i,L-1)*(D//comb(m,L))
        p=sum(a*comb(i,j)*comb(m-i-1,d-j-1) for j,a in enumerate(c))
        nums.append(u-p*(D//(DEN*comb(m,d))))
    if d<K:
        z,Z=ft.residual(d,L,K,c)
        assert [u*Z for u in nums]==[a*D for a in z]
    return nums,D


def tail(n):
    E=ft.coin_eps(n)
    # Positive terms only. Outward arithmetic brackets the two rational tails.
    a,_=ft.coin_bounds(n,E-1)
    _,b=ft.coin_bounds(n,E)
    assert F(Decimal(a))>LEVEL>F(Decimal(b))
    return E,a,b


def evaluate(d,n,tag):
    e,am,bm=tail(n)
    eps=F(e,ft.EPS)
    exact=None
    if d>=K:
        masses=[F(comb(i,K-1),comb(d,K))-F(comb(i,L-1),comb(d,L)) for i in range(d)]
        exact=sum(map(abs,masses))*eps/2
    # The attained primal upper bound and the scaled dual lower bound
    # are valid for the continuous problem independently of solver tolerances.
    best=None
    for grid,refine in [(768,2),(1536,3),(2048,2)]:
        try:
            C,h=ft.solve_lp(d,L,K,e,grid=grid,refine=refine)
        except ArithmeticError:
            continue
        if not sum(map(abs,C)):
            continue
        dual,scale=ft.dual_lower(d,L,K,e-1,h)
        _,residual=ft.l1_box(*res(d,C))
        S=F(sum(map(abs,C)),DEN)
        primal=residual+S*eps
        lo,hi=dual/2,primal/2
        assert lo<=hi and hi<F(1,4)
        if exact is not None:
            assert lo<=exact
        value=dict(tag=tag,d=d,n=n,unused=G-n*d if tag=='depth' else 0,
                   lower=float(lo),upper=float(hi),width=float(hi-lo),
                   exact=float(exact) if exact else '',e=e/ft.EPS,
                   residual=float(residual/2),amplitude=float(S),scale=float(scale))
        cert=dict(tag=tag,d=d,L=L,K=K,n=n,E=e,C=C,runs=h,grid=ft.GRID,denom=DEN,
                  eps_denom=ft.EPS,tail_low=am,tail_high=bm,
                  lower=str(lo),upper=str(hi),scale=str(scale))
        if best is None or hi-lo<best[0]:
            best=(hi-lo,value,cert)
        if hi-lo<F(1,5_000_000):
            break
    if best is None:
        raise ArithmeticError('No finite candidate for '+str((tag,d,n)))
    return best[1:]


def run():
    total=STOP-START+2
    job=events.progress(phase='certify',total=total,unit='designs',interval=0)
    rows=[]
    certificates=[]
    for i,(d,n,tag) in enumerate([(START,G,'shallow_bound'), (K-1,300,'capped_bound')]+
                                  [(d,G//d,'depth') for d in range(START,STOP)],1):
        row,cert=evaluate(d,n,tag)
        rows.append(row)
        certificates.append(cert)
        print('FINITE',row)
        job.step(i,margin=row['upper']*100)
    pl.write_csv(Path('out/common_depth.csv'),rows)
    with job.phase('exclude',total=1,unit='horizon') as stage:
        # Every d<8 is simulable with (8,G). At d>=48 there are at most
        # 100 logs. The dual e*sign(g) gives margin >= e/4 for doubling.
        E,a,b=tail(G//STOP)
        deep=F(E-1,4*ft.EPS)
        candidates=certificates[2:]
        winner=min(candidates,key=lambda z:F(z['upper']))
        up=F(winner['upper'])
        rival=min([F(z['lower']) for z in certificates if z is not winner]+[deep])
        print('BEST',winner['d'],winner['n'],float(up),'nearest lower',float(rival),
              'shallow bound',float(F(certificates[0]['lower'])),'deep bound',float(deep))
        capped=[v for v in candidates if v['n']<=300]
        win_cap=min(capped,key=lambda z:F(z['upper']))
        competitor=min([F(z['lower']) for z in capped+[certificates[1]] if z is not win_cap]+[deep])
        # The 15-rank, 300-log experiment can simulate every shallower one
        # under the label cap. Distinguish the capped and uncapped optima.
        print('CAPPED',win_cap['d'],win_cap['n'],float(F(win_cap['upper'])),
              'nearest lower',float(competitor))
        assert up<rival and F(win_cap['upper'])<competitor
        print('WIDEST',max(r['width'] for r in rows))
        data=dict(G=G,depth_min=START,depth_stop=STOP,tail_E=E,tail_low=a,tail_high=b,
                  deep_lower=str(deep),rival_lower=str(rival),winner=winner['d'],
                  cap_rival=str(competitor),cap_winner=win_cap['d'],
                  designs=certificates)
        Path('out/common_certificates.json').write_text(json.dumps(data,indent=1)+'\n')
        for r in rows[2:]:
            stage.row('designs',depth=r['d'],logs=r['n'],margin=r['upper']*100,
                      bound=r['lower']*100)
        stage.step(1,optimal=winner['d'],margin=float(up)*100)


if __name__=='__main__':
    run()
