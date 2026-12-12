"""Independent checks and equal-generation comparisons of one-label collection."""
import json,sys
from pathlib import Path
from math import comb
from fractions import Fraction as F
from functools import lru_cache
import numpy as np
from scipy.stats import binom
from scipy.special import betainc
import frontier as f
import pools as pl
import rawcheck
from logging_api import events

@lru_cache(None)
def mass(d,K,L):
    a,b=comb(d,K),comb(d,L)
    t=sum(abs(comb(j,K-1)*b-comb(j,L-1)*a) for j in range(d))
    return F(t,a*b)

def exhaust(limit):
    count=0
    selected=[]
    for k in range(2,limit+1):
        for l in range(1,k):
            D=k+l
            pivot=F(2*(k-l),D)
            assert mass(D,k,l)==pivot
            for d in range(k,3*D+1):
                a=mass(d,k,l)
                if d<=D: assert a==F(2*(k-l),d)
                if d!=D:
                    assert d*a*a>D*pivot*pivot
                    assert (6*d+D)*a*a>7*D*pivot*pivot
                count+=1
                if (k,l) in {(8,4),(16,8),(32,16),(16,4),(16,15),(32,8)}:
                    selected.append(dict(L=l,K=k,d=d,amp=float(a),ratio=float(d*a*a/(D*pivot*pivot)),ratio_to_K=float(d*a*a/(k*mass(k,k,l)**2))))
    return count,selected

def paired_risk(s,magnitude,nonzero):
    """Two labels on differing winners, zero on coincident ones, when K=2L."""
    if nonzero<1e-14:return .5
    assert magnitude<=nonzero+1e-12
    i=np.arange(s+1)
    a=(i+1)//2
    w=binom.pmf(i,s,nonzero)
    assert abs(w.sum()-1)<1e-11
    cond=np.r_[.5,betainc(a[1:],a[1:],max(0.,(1-magnitude/nonzero)/2))]
    return w@cond

def fresh(v,by_question,L,t):
    """t is the number of new independent slates when d=K."""
    K=2*L
    D=K+L
    lower=by_question@pl.curve_weights(len(v),L)
    delta=v@(pl.curve_weights(len(v),K)-pl.curve_weights(len(v),L))
    mag=abs(delta)
    s=float(mass(K,K,L));u=float(mass(D,K,L))
    b=t*K//D
    nz=np.mean(lower*(1-lower))
    e1=f.err(t,2*mag/s)
    e2=f.err(b,2*mag/u)
    ep=paired_risk(t,mag,nz)
    # The squared errors of the unbiased estimates average over question draws.
    return dict(L=L,K=K,t=t,b=b,G=K*t,delta=delta,nonzero=nz,
                err_K=e1,err_D=e2,err_pair=ep,loss_K=mag*e1,loss_D=mag*e2,loss_pair=mag*ep,
                mse_K=(s*s/4-mag**2)/t,mse_D=(u*u/4-mag**2)/b,
                mse_pair=(nz-mag**2)/t)

def summary(rows,subset,t,K):
    sub=[z for z in rows if z['t']==t and z['K']==K and (z['split']==subset or subset=='all')]
    assert sub
    avg=lambda k:float(np.mean([z[k] for z in sub]))
    p=dict(subset=subset,t=t,b=sub[0]['b'],G=sub[0]['G'],cells=len(sub),K=K,
           better=sum(int(z['loss_D']<z['loss_K']-1e-14) for z in sub),
           ratio=avg('mse_D')/avg('mse_K'),paired_ratio=avg('mse_pair')/avg('mse_K'))
    for k in ['K','D','pair']:
        p['wrong_'+k]=avg('err_'+k)
        p['loss_'+k]=avg('loss_'+k)
        p['rmse_'+k]=avg('mse_'+k)**.5
    return p

def main(root,designs):
    out=Path('out')
    run=events.progress(phase='setup',total=1,unit='ledger',interval=0)
    panels,common,grid=pl.inputs(root,designs)
    print('Fresh collection, depths matched on total draws. For 250 at K there is an unused remainder at K+L.')
    print('Per-slate labels fixed at one, except for a flexible paired benchmark with mean one per slate at K.')
    run.step(1)
    with run.phase('identities',total=1,unit='grid') as p:
        count,selected=exhaust(32)
        pl.write_csv(out/'depth_curve.csv',selected)
        print('Depth grid exact rational checks',count,'at 2<=K<=32, 1<=L<K, K<=d<=3(K+L), label surcharge 0 and (K+L)/6')
        for k,l in [(16,8),(32,8),(16,15)]:
            for d in [k,k+l,2*k,2*(k+l)]:
                a=mass(d,k,l)
                print('FIXED',k,l,d,'mass',str(a),'cost proxy',str(d*a*a/4),'ratio to K',float(d*a*a/(k*mass(k,k,l)**2)))
        dense=[dict(m=m,K=k,width=float(f.width(m,k)) if k>m else 0.) for m in (2,4,8,16,32) for k in range(1,513)]
        pl.write_csv(out/'width_curve.csv',dense)
        xs=.5+.5*np.cos(np.arange(10)*np.pi/9)
        pl.write_csv(out/'alternation.csv',[dict(j=i,u=x) for i,x in enumerate(xs)])
        p.step(1)
    with run.phase('direct',total=len(panels),unit='panels') as p:
        outcome=[]
        for i,(panel,meta) in enumerate(panels.items(),1):
            y,q,names,S=pl.verify_one(root,panel,meta)
            for nm,s in zip(names,S):
                split=('math' if panel.startswith('MATH') else 'choice') if nm in common else 'extra'
                Y=pl.by_rank(y,s)
                v=Y.mean(0)
                for L in [4,8,16,32]:
                    for d in (2*L,3*L):
                        c=rawcheck.direct_c(d,L,2*L)
                        exact=v@(pl.curve_weights(100,2*L)-pl.curve_weights(100,L))
                        assert abs(pl.means(v,d)@c-exact)<1e-11
                    for t in [250,300,1200,4800]:
                        outcome.append(dict(panel=panel,name=nm,split=split,**fresh(v,Y,L,t)))
            z=[r for r in outcome if r['panel']==panel and r['split']!='extra' and r['K']==16 and r['t']==300]
            assert len(z)==19
            a,b=[float(np.mean([v['loss_'+w] for v in z]))*100 for w in ['K','D']]
            p.row('directs',panel=panel,base=a,proposed=b)
            p.step(i,base=a,proposed=b)
            print('PANEL',panel,'t300 K16 mean loss (pp)',a,b)
        pl.write_csv(out/'fresh.csv',outcome)
        aggreg=[]
        for t in [250,300,1200,4800]:
            for K in [8,16,32,64]:
                for subset in ['choice','math','all']:
                    row=summary(outcome,subset,t,K)
                    aggreg.append(row)
                    if t==300 or K==16 and subset=='choice':
                        print('FRESH',json.dumps(row))
        pl.write_csv(out/'fresh_summary.csv',aggreg)
    with run.phase('simulate',total=12,unit='checks') as p:
        checks=[]
        for i,(panel,name) in enumerate(rawcheck.CELLS):
            y,q,names,S=pl.verify_one(root,panel,panels[panel])
            s=S[names.index(name)]
            v=pl.by_rank(y,s).mean(0)
            a=v@pl.curve_weights(len(v),8)
            b=v@pl.curve_weights(len(v),16)
            sign=int(np.sign(b-a))
            for d,n,c in rawcheck.designs(designs/'frontiers.json'):
                seed=[734901,i,d]
                z=rawcheck.simulate(y,s,c,sign,d,n,seed)
                mu=(2*pl.means(v,d)-1)@c/np.sum(abs(c))
                wrong=float(f.err(n,mu*sign))
                r=dict(panel=panel,scorer=name,seed=str(seed),**z)
                for key,target in [('A8',a),('A16',b),('p_plus',.5+.5*mu),('signed_wrong',wrong)]:
                    r[key+'_true']=target
                    trials=z['episodes'] if key=='signed_wrong' else z['trials']
                    r[key+'_z']=(r[key]-target)/max(1e-15,(target*(1-target)/trials)**.5)
                checks.append(r)
                print('RAW',panel,name,d,'n',n,'episodes',z['episodes'],'predicted observed MCSE',wrong,z['signed_wrong'],z['signed_wrong_se'])
                p.step(len(checks))
        pl.write_csv(out/'raw.csv',checks)
        for key in ['A8','A16','p_plus','signed_wrong']:
            maxz=max(abs(z[key+'_z']) for z in checks)
            print('RAW max abs z',key,maxz,'max discrepancy',max(abs(z[key]-z[key+'_true']) for z in checks))
        print('Checks finished',len(checks),'cells x rules',sum(z['episodes'] for z in checks),'majority decisions')

if __name__=='__main__': main(*map(Path,sys.argv[1:]))
