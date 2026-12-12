"""Analytic same-slate two-label tests with identical total draws and expected labels.

The standard comparator labels the winners of a size K draw and its first K/2
members when these differ. The proposed design always scores two opposite-signed
ranks from a draw of 2K. Both use two labels on average per 2K generations.
"""
from pathlib import Path
import sys
import numpy as np
from scipy.stats import binom
from scipy.special import betainc
from functools import lru_cache
import pools as pl
from depth import paired_risk
from rawcheck import direct_c
from logging_api import events

@lru_cache(None)
def pair_kernel(h,L):
    """Compute the exact joint bin law for negative and positive rank samples.

    Sorted score percentiles fall in h equal bins. Conditional on X_(j+)<=y
    and t candidates strictly below y, the number below x<=y is Bin(t,x/y).
    """
    K=2*L
    d=2*K
    c=direct_c(d,L,K)
    C=c[c>0].sum()
    neg=np.maximum(-c,0)/C
    pos=np.maximum(c,0)/C
    assert abs(neg.sum()-1)<1e-11 and np.max(np.flatnonzero(neg))<np.min(np.flatnonzero(pos))
    cpos=np.r_[0.,np.cumsum(pos)]
    cneg=np.r_[0.,np.cumsum(neg)]
    a=np.arange(h+1)/h
    rows=np.zeros((h+1,h+1))
    for j in range(1,h+1):
        py=binom.pmf(np.arange(d+1),d,a[j])*cpos
        rows[j:,j]=py.sum()
        for t in np.flatnonzero(py):
            mid=binom.pmf(np.arange(t+1),t,(a[:j]/a[j])[:,None])@cneg[:t+1]
            rows[1:j,j]+=py[t]*mid[1:]
    P=np.diff(np.diff(rows,axis=0),axis=1)
    assert P.min()>-2e-12 and abs(P.sum()-1)<1e-11 and np.max(abs(np.tril(P,-1)))<1e-12
    B=pl.rank_weights(h,d)
    assert np.max(abs(P.sum(0)-B@pos))<2e-12 and np.max(abs(P.sum(1)-B@neg))<2e-12
    return P,C

def stats(Y,L):
    """Y[q,i] is the label probability for q in equal-mass percentile bin i."""
    h=Y.shape[1];K=2*L
    lo=Y@pl.curve_weights(h,L)
    hi=Y@pl.curve_weights(h,K)
    P,C=pair_kernel(h,L)
    delta=(hi-lo).mean()
    old_mismatch=np.mean(lo*(1-lo))
    # The two independently labeled order statistics are different draws even in a tie.
    neg=Y@P.sum(1)
    pos=Y@P.sum(0)
    mismatch=pos+neg-2*((Y@P)*Y).sum(1)
    assert np.max(abs(C*(pos-neg)-(hi-lo)))<1e-11
    assert mismatch.min()>-1e-11 and mismatch.max()<1+1e-11
    new_mismatch=np.clip(mismatch.mean(),0,1)
    return float(delta),float(C),float(old_mismatch),float(new_mismatch)

def record(statistics,t):
    """t independent K slates vs t/2 independent 2K slates."""
    delta,C,q0,q1=statistics
    assert t%2==0
    a=abs(delta)
    e0=paired_risk(t,a,q0)
    e1=paired_risk(t//2,a/C,q1)
    v0=(q0-a*a)/t
    v1=(q1*C*C-a*a)/(t//2)
    return dict(t=t,delta=delta,C=C,pair_zero=1-q0,rank_zero=1-q1,
                pair_mse=v0,rank_mse=v1,pair_loss=e0*a,rank_loss=e1*a,pair_wrong=e0,rank_wrong=e1)

def summarize(rows):
    avg=lambda k:float(np.mean([r[k] for r in rows]))
    return dict(n=len(rows),better=sum(z['rank_mse']<z['pair_mse']-1e-14 for z in rows),
           fewer_wrong=sum(z['rank_wrong']<z['pair_wrong']-1e-14 for z in rows),
           ratio=avg('rank_mse')/avg('pair_mse'),lo=min(r['rank_mse']/r['pair_mse'] for r in rows if r['pair_mse']>1e-15),
           hi=max(r['rank_mse']/r['pair_mse'] for r in rows if r['pair_mse']>1e-15),
           **{key:avg(key) for key in ['pair_mse','rank_mse','pair_wrong','rank_wrong','pair_loss','rank_loss']})

def monte_carlo(y,s,L,rng,count=300000):
    """Test both joint probabilities directly, with independent priorities."""
    K=2*L
    d=2*K
    c=direct_c(d,L,K)
    p=np.maximum(c,0);n=np.maximum(-c,0)
    hits=np.zeros(4)
    for t in range(0,count,4096):
        m=min(count-t,4096)
        q=rng.integers(0,len(y),size=(m,1))
        idx=rng.integers(0,y.shape[1],size=(m,d))
        S=s[q,idx]
        Y=y[q,idx].astype('int8')
        # The prefix is determined by draw positions. A stable argmax would
        # give that prefix an advantage in ties. Randomize a separate priority
        # per occurrence, shared across the prefix and its larger superset.
        priority=rng.random(S.shape)
        order=np.lexsort((priority,S),axis=-1)
        lab=np.take_along_axis(Y,order,axis=1)
        def winner(r):
            return np.lexsort((priority[:,:r],S[:,:r]),axis=-1)[:,-1]
        a=Y[np.arange(m),winner(K)]-Y[np.arange(m),winner(L)]
        b=lab[np.arange(m),rng.choice(d,size=m,p=p/p.sum())]-lab[np.arange(m),rng.choice(d,size=m,p=n/n.sum())]
        hits+=[a.sum(),abs(a).sum(),b.sum(),abs(b).sum()]
    return hits/count

def main(root,designs):
    run=events.progress(phase='setup',total=1,unit='ledger',interval=0)
    panels,common,grid=pl.inputs(root,designs)
    for L in (4,8,16,32):
        P,C=pair_kernel(100,L)
        print('K',2*L,'d',4*L,'P sum',P.sum(),'C',C)
    run.step(1)
    rows=[];mc=[]
    with run.phase('paired',total=7,unit='panels') as p:
        for i,(panel,meta) in enumerate(panels.items(),1):
            y,q,names,S=pl.verify_one(root,panel,meta)
            for name,s in zip(names,S):
                split=('math' if panel.startswith('MATH') else 'choice') if name in common else 'extra'
                Y=pl.by_rank(y,s)
                for L in [4,8,16,32]:
                    z=stats(Y,L)
                    for t in [300,1200,4800]:
                        r=record(z,t)
                        rows.append(dict(panel=panel,scorer=name,split=split,K=2*L,**r))
                    if L==8 and name=='QwenPRM_max_scores':
                        v,C,q0,q1=z
                        observed=monte_carlo(y,s,L,np.random.default_rng(310078+i))
                        target=np.array([v,q0,v/C,q1])
                        scales=np.sqrt((np.array([q0,q0,q1,q1])-target**2)/300000)
                        print('Raw',panel,'mismatch test',observed.tolist(),'expected',target.tolist())
                        mc.append(dict(panel=panel,absmax=np.abs(observed-target).max(),zmax=(np.abs(observed-target)/scales).max()))
            subset=[r for r in rows if r['panel']==panel and r['split']!='extra' and r['K']==16 and r['t']==300]
            a=summarize(subset)
            print('PANEL',panel,a)
            p.row('panels',model=panel,relative=a['ratio'])
            p.step(i,relative=a['ratio'])
    out=Path('out')
    with run.phase('assemble',total=1,unit='summary') as p:
        s=[]
        for subset in ['choice','math','all']:
            for k in (8,16,32,64):
                for t in (300,1200,4800):
                    r=[z for z in rows if z['K']==k and z['t']==t and (z['split']==subset or subset=='all')]
                    a=dict(subset=subset,K=k,t=t,**summarize(r))
                    if t==300 or (subset=='choice' and k==16):print('PAIRED',a)
                    s.append(a)
        pl.write_csv(out/'paired.csv',rows)
        pl.write_csv(out/'pairs_summary.csv',s)
        pl.write_csv(out/'pairs_checks.csv',mc)
        print('MC n=300000 across 7 panels. Max standard errors',max(z['zmax'] for z in mc),'max abs',max(z['absmax'] for z in mc))
        assert max(z['zmax'] for z in mc)<5
        p.step(1)
if __name__=='__main__': main(*map(Path,sys.argv[1:]))
