"""Sharp worst-case and observed risks for every feasible depth in [K,4K]."""
import csv,sys
from pathlib import Path
from functools import lru_cache
from math import comb
import numpy as np
from scipy.stats import binom
import pools as pl
from verify_blocks import groups
from rawcheck import direct_c
from hard import Limit
from logging_api import events

K,L,G,H=16,8,4800,150
DEPTHS=[d for d in range(K,4*K+1) if G%d==0]

def exact_checks():
    # All edges use a common combinatorial denominator. Check every binary cut.
    cases=0;words=0
    for d in range(2,12):
        for k in range(2,d+1):
            for l in range(1,k):
                T=comb(d,k)*comb(k,l)
                F=np.zeros((d,d),dtype=np.int64)
                for i in range(k,d+1):
                    for j in range(l,i):
                        F[i-1,j-1]=comb(j-1,l-1)*comb(i-l-1,k-l-1)
                c=F.sum(1)-F.sum(0)
                C=c[c>0].sum()
                assert np.allclose(c/T,direct_c(d,l,k),rtol=0,atol=1e-15)
                assert F.sum()*k==(k-l)*T and (d*C==(k-l)*T)==(d<=k+l)
                assert d*C>=(k-l)*T
                # All d and k are small enough for signed int64, even after scaling by C.
                P=np.outer(c.clip(min=0),(-c).clip(min=0))
                y=(np.arange(2**d)[:,None]>>np.arange(d))&1
                def costs(B):
                    return ((y@B)*(1-y)+(y@B.T)*(1-y)).sum(1)
                assert (costs(P)<=C*costs(F)).all()
                assert np.all(np.diff(np.sign(c)[l-1:])>=0)
                words+=len(y);cases+=1
    print('BINARY_CUTS',cases,'triples',words,'cuts through d=11.')

@lru_cache(None)
def order_pairs(d,size=100):
    # For two independent rank choices and x<=y, condition on the number
    # of draws below y. The count below x is conditionally binomial.
    c=direct_c(d,L,K)
    C=c[c>0].sum()
    pos=np.clip(c,0,None)/C
    neg=np.clip(-c,0,None)/C
    assert abs(sum(pos)-1)<1e-12 and abs(sum(neg)-1)<1e-12
    a=np.arange(size+1)/size
    rows=np.zeros((size+1,size+1))
    q=np.r_[0.,neg.cumsum()]
    for j in range(1,size+1):
        p=binom.pmf(np.arange(d+1),d,a[j])*np.r_[0.,pos.cumsum()]
        rows[j:,j]=p.sum()
        for t in np.flatnonzero(p):
            rows[1:j,j]+=p[t]*(binom.pmf(np.arange(t+1),t,(a[1:j]/a[j])[:,None])@q[:t+1])
    mat=np.diff(np.diff(rows,axis=0),axis=1)
    assert mat.min()>-1e-11 and abs(mat.sum()-1)<1e-11 and np.max(abs(np.tril(mat,-1)))<1e-11
    B=pl.rank_weights(size,d)
    assert max(np.max(abs(B@pos-mat.sum(0))),np.max(abs(B@neg-mat.sum(1))))<1e-11
    return C,mat,rows

def generate(y,s):
    Y=pl.by_rank(y,s)
    n,b=Y.shape
    z=Y.mean(0)
    prod=Y.T@Y/n
    avg=z[:,None]+z[None,:]-2*prod
    target=z@(pl.curve_weights(b,K)-pl.curve_weights(b,L))
    ss=np.sort(s,axis=1)
    q,i=np.where(np.column_stack([np.ones(n,bool),np.diff(ss,axis=1)!=0]))
    j=i+np.diff(np.r_[q*b+i,Y.size])
    cnt=np.bincount(i*(b+1)+j,minlength=(b+1)**2)/(n+0.)
    u=Y[q,i]
    mix=np.bincount(i*(b+1)+j,2*u*(1-u),minlength=(b+1)**2)/n
    i,j=np.indices((b+1,b+1)).reshape(2,-1)
    rows={}
    for d in DEPTHS:
        C,P,F=order_pairs(d,b)
        match=F[j,j]-F[i,j]-F[j,i]+F[i,i]
        r=1-cnt@match
        blind=(P*avg).sum()
        v=C*C*(blind-mix@match)
        assert abs(C*(z@(P.sum(0)-P.sum(1)))-target)<1e-11
        assert 0<r<=1+1e-11 and 0<v<=r*C*C+1e-11
        rows[d]=dict(d=d,c=C,delta=target,r=float(min(r,1.)),v=v,blind=C*C*blind)
    return rows

def capped(rec,g,h):
    # pi and u are unused outside the optional conditional comparison.
    r=rec|dict(pi=rec['r'],u=rec['v'])
    result=Limit(r,g).report(h)
    return {k:result[k] for k in ('mse','labels','wrong','loss')}

def inspect(y,s,ref):
    dd=generate(y,s)
    stats={}
    for d,rec in dd.items():
        C=rec['c']
        a=C/dd[K]['c']
        gamma=a*d/K
        b=rec['blind']-rec['delta']**2
        blind=b/min(G//d,H)
        r=capped(rec,G,H)
        if d==K:
            v0=r['mse']
            b0=blind
        sd=dict(**rec,**r,ratio=r['mse']/v0,continuous=blind/b0,guarantee=gamma,
            continuous_bound=a*min(G//K,H)/min(G//d,H),eligibility_bound=a/dd[K]['r'])
        assert sd['ratio']<=gamma+1e-10 and sd['continuous']<=sd['continuous_bound']+1e-10
        assert rec['r']*a<=dd[K]['r']+1e-11 and rec['v']<=dd[K]['v']*a+1e-11
        if G//d>=H and a<=dd[K]['r']:
            assert sd['ratio']<=sd['eligibility_bound']+1e-10
        if d in [K,K+L]:
            method='split_' if d==K else 'signed_'
            for key in ['mse','labels','loss','wrong']:
                assert abs(float(ref[method+key])-r[key])<(1e-8 if key=='labels' else 1e-10)
        stats[d]=sd
    # One frozen 8 percent pilot, preserving the two caps.
    beta=dd[2*K]['c']/dd[K]['c']
    threshold=next(i for i in range(25) if binom.sf(i-1,24,beta)<=.05)
    p=binom.sf(threshold-1,24,dd[K]['r'])
    pilot=capped(dd[K],384,12)
    main={d:capped(dd[d],G-384,138) for d in [K,K+L,2*K]}
    var=.08**2*pilot['mse']+.92**2*((1-p)*main[K+L]['mse']+p*main[2*K]['mse'])
    cost=pilot['labels']+(1-p)*main[K+L]['labels']+p*main[2*K]['labels']
    block=.08**2*pilot['mse']+.92**2*main[K]['mse']
    assert var<=block*(1+.05*(stats[2*K]['guarantee']-1))+1e-11 and cost<=2*H+1e-9
    choice=dict(kmin=threshold,alpha=beta,probability=p,pilot_mse=var,pilot_labels=cost,blocked_mse=block,
                base=stats[K]['mse'],robust=stats[K+L]['mse'],deep=stats[2*K]['mse'],
                min_of_two=min(stats[K+L]['mse'],stats[2*K]['mse']))
    return list(stats.values()),choice

def counterexamples():
    out=[]
    for p in [.5,.2,.05,.01,.001,.00001]:
        # p is the high-block-winner score probability. The corresponding
        # high candidate probability is 1-(1-p)**(1/L). Mirrored label rules.
        e=p*(1-p)
        for d in DEPTHS:
            C=order_pairs(d)[0]
            r=e/C
            rec=dict(d=d,c=C,r=r,delta=0.,v=C*e)
            v=capped(rec,G,H)['mse']
            if d==K: v0=v
            out.append(dict(p=p,d=d,ratio=v/v0,guarantee=d*C/(K-L),
                            continuous=C*min(G//K,H)/(order_pairs(K)[0]*min(G//d,H))))
            if p in [.5,.01] and d in [K,K+L,2*K]:print('MIRROR',out[-1])
    return out

def main(croot,wroot,designs,reference):
    job=events.progress(phase='proof',total=1,unit='combinatorial check',interval=0)
    out=Path('out')
    exact_checks()
    pl.write_csv(out/'mirror.csv',counterexamples())
    job.step(1)
    panels,common,_=pl.inputs(wroot,designs)
    ref={(r['panel'],r['scorer']):r for r in csv.DictReader((reference/'capped_cells.csv').open())
            if r['split'] in ('choice','code') and r['K']=='16' and r['h']=='150'}
    allrows=[];allchoices=[]
    with job.phase('replay',total=8,unit='panels') as phase:
        for idx,(kind,panel,ids,fields) in enumerate(groups(croot,wroot,panels,common),1):
            for name,y,s,full in fields:
                rows,pilot=inspect(y,s,ref[panel,name])
                allrows.extend(dict(split=kind,panel=panel,scorer=name,**r) for r in rows)
                allchoices.append(dict(split=kind,panel=panel,scorer=name,**pilot))
            phase.step(idx)
    with job.phase('summaries',total=2,unit='domains') as phase:
        total=[];pilots=[]
        for idx,sub in enumerate(['choice','code'],1):
            for d in DEPTHS:
                rr=[r for r in allrows if r['split']==sub and r['d']==d]
                avg=lambda k:float(np.mean([r[k] for r in rr]))
                if d==K:v0=avg('mse')
                if d==K+L:v1=avg('mse')
                r=dict(split=sub,d=d,num=len(rr),size=G//d,ratio=avg('mse')/v0,
                       better=sum(int(r['ratio']<1-1e-12) for r in rr),low=min(r['ratio'] for r in rr),high=max(r['ratio'] for r in rr),
                       **{k:avg(k) for k in ['mse','labels','wrong','loss','guarantee','continuous_bound','r','c']})
                total.append(r)
                print('DEPTH',r)
                phase.row('scenarios',setting=sub+' '+str(d),relative=r['ratio'])
            rr=[r for r in allchoices if r['split']==sub]
            z=dict(split=sub,**{k:avg(k) for k in ['kmin','alpha','probability','pilot_mse','pilot_labels','blocked_mse',
                'base','robust','deep','min_of_two']})
            z.update(relative_K=avg('pilot_mse')/v0,relative_D=avg('pilot_mse')/v1)
            print('PILOT',z)
            pilots.append(z)
            phase.step(idx,relative=z['relative_K'])
        print('CHECKED',len(allrows),'depth choices and',len(allchoices),'pilot designs')
        for f,data in [('sharp_cells',allrows),('sharp',total),('pilot_cells',allchoices),('pilot',pilots)]:
            pl.write_csv(out/(f+'.csv'),data)
if __name__=='__main__': main(*map(Path,sys.argv[1:]))
