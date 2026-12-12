"""Additional evaluation protocol allowing the two rules to skip score ties."""
import numpy as np
import pools as pl
import paired
import tiecheck
from depth import paired_risk

def quantities(Y,s,L):
    """Buy neither label if both draws have the same score.

    q0 is the mismatch probability for nested prefix versus full sample.
    q1 is the mismatch probability for signed pairing. Both refer to the
    protocols after skipping ties. The half-vs-half mismatch rate is 2*q0.
    """
    h=Y.shape[1]
    assert s.shape==Y.shape
    delta,C,old0,old1=paired.stats(Y,L)
    a=np.sort(s,axis=1)
    first=np.ones_like(a,dtype=bool)
    first[:,1:]=a[:,1:]!=a[:,:-1]
    j,i=np.where(first)
    lens=np.diff(np.r_[j*h+i,h*len(Y)])
    end=i+lens
    z=Y[j,i]
    # Block masses for two independent L-subset winners.
    p0=((end/h)**L-(i/h)**L)**2
    # Mass on each same-score square for the two sampled order statistics.
    P=paired.pair_kernel(h,L)[0]
    F=np.pad(np.cumsum(np.cumsum(P,axis=0),axis=1),((1,0),(1,0)))
    p1=F[end,end]+F[i,i]-F[i,end]-F[end,i]
    assert p1.min()>-1e-11
    r0,r1=1-p0.sum()/len(Y),1-p1.sum()/len(Y)
    q0=old0-(p0@(z*(1-z)))/len(Y)
    q1=old1-2*(p1@(z*(1-z)))/len(Y)
    assert -1e-10<=2*q0<=r0+1e-10 and -1e-10<=q1<=r1+1e-10
    assert r0<=1+1e-10 and r1<=1+1e-10
    return (float(delta),float(C),*map(float,np.clip([r0,r1,q0,q1],0,1)))

def control(stats,t):
    delta,C,r0,r1,q0,q1=stats
    # Expected labels per K draws, before thinning: r0, 2*r0, r1.
    same=min(2*r0,r1)
    result=dict(delta=delta,r0=r0,r1=r1,q0=q0,q1=q1,
                budget_same=t*same,nested_skip_mse=(q0-delta**2)/t,
                split_labels=t*min(1,2*r0),signed_labels=t*r1)
    for tag,cap in [('cap',1.),('same',same)]:
        for name,m,fac,prob,cost in [('split',t,.5,2*q0,2*r0),('signed',t//2,C,q1,r1)]:
            take=min(1.,cap/cost) if cost>1e-13 else 1.
            assert take>1e-13 or abs(delta)<1e-11
            if take<1e-13: take=1.
            result[name+'_'+tag+'_mse']=(prob*fac**2/take-delta**2)/m
            e=paired_risk(m,take*abs(delta)/fac,take*prob)
            result[name+'_'+tag+'_loss']=e*abs(delta)
            result[name+'_'+tag+'_wrong']=e
    return result

def simulate(y,s,L,stats,seed,count=200000):
    delta,C,r0,r1,q0,q1=stats
    sim=tiecheck.simulate(y,s,L,np.random.default_rng(seed),count)
    z=[]
    for name,mu,scale in [('nested',[delta,q0,r0/2],1.),('split',[delta,2*q0,r0],.5),
                          ('signed',[delta,q1,r1],C)]:
        se=np.sqrt(np.maximum([scale**2*mu[1]-delta**2,mu[1]*(1-mu[1]),mu[2]*(1-mu[2])],0)/count)
        diff=np.abs(np.array(mu)-np.array(sim[name]))
        z.append(float(np.max(diff/np.maximum(se,1e-12))))
        print('Raw check',name,'expected',mu,'observed',sim[name],'max_z',z[-1])
    return max(z)

def aggregate(rows):
    mean=lambda k:float(np.mean([r[k] for r in rows]))
    d={k:mean(k) for k in ['nested_skip_mse','split_labels','signed_labels','budget_same']}
    for tag in ['cap','same']:
        def val(method,key):
            return mean(method+'_'+tag+'_'+key)
        for a in ['mse','wrong','loss']:
            for b in ['signed','split']:
                d[b+'_'+tag+'_'+a]=val(b,a)
        d[tag+'_ratio']=val('signed','mse')/val('split','mse')
        d[tag+'_wins']=sum(int(r['signed_'+tag+'_mse']<r['split_'+tag+'_mse']-1e-14) for r in rows)
    return d
