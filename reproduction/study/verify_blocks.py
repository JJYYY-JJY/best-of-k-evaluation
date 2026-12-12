"""Independent block-winner law, sensitivity to ties and question weights.

This check does not use rank weights, the distribution of the number of ties at
the top of a slate, or Monte Carlo to reproduce any core variance result.
"""
import csv,json,sys
from pathlib import Path
from decimal import Decimal
from fractions import Fraction
import numpy as np
from scipy.stats import binom
from scipy.special import betainc
import pools as pl
import frontier
from logging_api import events

def block(y,s,L):
    # Compute the probability p and pass rate z by each distinct score.
    order=s.argsort(axis=1,kind='stable')
    scores=np.take_along_axis(s,order,axis=1)
    correct=np.take_along_axis(y,order,axis=1).astype(float)
    ends=np.column_stack([scores[:,1:]!=scores[:,:-1],np.ones(len(y),bool)])
    endpoints=np.maximum.accumulate(np.where(ends,np.arange(1,s.shape[1]+1),0),axis=1)
    step=np.diff(np.column_stack([np.zeros(len(y)),endpoints]),axis=1)
    count=np.cumsum(correct,axis=1)
    total=np.maximum.accumulate(np.where(ends,count,0),axis=1)
    z=np.diff(np.column_stack([np.zeros(len(y)),total]),axis=1)/np.maximum(1,step)
    F=(endpoints/s.shape[1])**L
    p=np.diff(np.column_stack([np.zeros(len(y)),F]),axis=1)
    assert np.max(abs(p.sum(1)-1))<1e-11 and np.max(abs((z*step).sum(1)-y.sum(1)))<1e-11
    # For score i < j the probability of (min=i,max=j) with three iid
    # winners is 3 p_i p_j [(F_j+F_{j-1}) - (F_i+F_{i-1})].
    x=2*F-p
    a=p*z;b=p*(1-z)
    def before(u):return np.cumsum(u,axis=1)-u
    def after(u):return np.cumsum(u[:,::-1],axis=1)[:,::-1]-u
    summ=lambda u:u.sum(axis=1)
    mismatch=a*before(b)+b*before(a)
    v2=summ(mismatch)*.5
    v3=summ(x*mismatch-a*before(x*b)-b*before(x*a))/3
    delta=summ(a*before(b)-b*before(a))
    alt=6*summ(before(a)*b*after(a)+before(b)*a*after(b))
    three=6*summ(before(p)*p*after(p))
    r2=1-summ(p**2);r3=1-summ(p**3)
    assert max(np.max(abs(r3-1.5*r2+three*.5)),np.max(abs(v2-1.5*v3-alt/6)))<1e-12
    # As if priority were an indivisible part of the score. The target
    # does not change. Labels are then bought even on equal score values.
    v2paid=v2+summ(p**2*z*(1-z))/2
    v3paid=v3+2*summ(p**3*z*(1-z))/9
    assert np.max(abs(v2paid-.5*summ(a)*(1-summ(a))))<1e-12
    return np.array([delta,r2,r3,v2,v3,alt,three,v2paid,v3paid]).T

def cap(n,r,h):
    # Closed form by truncation of a size-biased binomial.
    if h>=n: return np.ones_like(r)
    return 1+((n-1)*r*betainc(h-1,n-h,r)-(h-1)*betainc(h,n-h,r))/h

def risks(z,h=150):
    d,r,s,v,u,e3,t,p2,p3=np.moveaxis(z,-1,0)
    A,B=cap(300,r,h),cap(200,s,h)
    v2=(v*A-(1+(A-1)/r)*d**2)/300
    v3=(u*B-(1+(B-1)/s)*d**2)/200
    base=.5*d*d/300
    throttle=(A-B)*(v-d*d/r)/300
    alt=B*e3/(6*300)
    diverse=(B-1)*d*d*t/(2*r*s*300)
    assert min(np.min(a) for a in [base,throttle,alt,diverse])>-1e-12
    assert np.max(abs((v2-v3)-(base+throttle+alt+diverse)))<1e-12
    return dict(split=v2,signed=v3,change=d,split_r=r,signed_r=s,alt=e3,three=t,
                mean_gap=base,cap_gap=throttle,alt_gap=alt,diversity_gap=diverse,
                blind_split=(p2-d*d)/min(300,h),blind_signed=(p3-d*d)/min(200,h))

def brackets(designs):
    table=[]
    for w in designs:
        n,E=w['n'],w['E']
        a,b=frontier.coin_bounds(n,E-1)
        c,d=frontier.coin_bounds(n,E)
        assert Decimal(a)>Decimal('.05')>=Decimal(d)
        lo,hi,_,_=frontier.certify(w['m'],w['L'],w['K'],E,w['C'],w['runs'])
        lower=lo*Fraction(E-1,2*E)
        upper=hi/2
        table.append({k:w[k] for k in ('m','L','K','n')}|dict(E=E,tail_at_lower=a,tail_at_upper=d,
            dlo=float(lower),dhi=float(upper),gap=float(upper-lower),lower_exact=str(lower),upper_exact=str(upper)))
        if (w['m'],w['L'],w['K'],n)==(8,8,16,500):
            print('TARGET',float(lower),float(upper),a,d,'rank coefficients',w['C'],'denom',w['denom'])
    print('BRACKETS',len(table),'max_gap',max(r['gap'] for r in table))
    return table

def groups(croot,wroot,panels,common):
    for panel,info in panels.items():
        y,q,names,S=pl.verify_one(wroot,panel,info)
        if panel.startswith('MATH'): continue
        fields=[(name,s) for name,s in zip(names,S) if name in common]
        qkeys=[panel.split('_')[0]+'_'+str(t) for t in q]
        yield 'choice',panel,qkeys,[(name,y,s,np.ones(len(y),bool)) for name,s in fields]
    collected={}
    for info in csv.DictReader((croot/'code_manifest.csv').open()):
        cell=info['cell']
        a=np.load(croot/(cell+'.npz'),allow_pickle=False)
        y,s,q,full=a['y'],a['s'],a['q'],a['missing']==0
        assert pl.digest(y.tobytes())==info['label_hash'] and pl.digest(s.tobytes())==info['score_hash']
        b=info['benchmark']
        order=np.argsort(q)
        ids=[b+'_'+str(t) for t in q[order]]
        oldids,rows=collected.setdefault(b,(ids,[]))
        assert ids==oldids
        rows.append((cell,y[order],s[order],full[order]))
    for b,(ids,rows) in collected.items():
        yield 'code',b,ids,rows

def average(agg):
    m=lambda a:np.mean([r[a] for r in agg])
    d=m('split')-m('signed')
    return dict(cells=len(agg),split=m('split'),signed=m('signed'),ratio=m('signed')/m('split'),
        tie_blind=m('blind_signed')/m('blind_split'),r2=m('split_r'),r3=m('signed_r'),alt=m('alt'),three=m('three'),
        **{k:m(k)/d for k in ('mean_gap','cap_gap','alt_gap','diversity_gap')})

def main(croot,wroot,designs,reference):
    job=events.progress(phase='brackets',total=1,unit='certificate set',interval=0)
    panels,common,grid=pl.inputs(wroot,designs)
    out=Path('out')
    pl.write_csv(out/'thresholds.csv',brackets(grid))
    job.step(1)
    ref={(row['split'],row['panel'],row['scorer'],int(row['K']),int(row['h'])):row for row in
         csv.DictReader((reference/'capped_cells.csv').open()) if row['split'] in ('choice','code')}
    rng=np.random.default_rng(730251)
    reps=2000
    collections=list(groups(croot,wroot,panels,common))
    labels=sorted(set(v for _,_,ids,_ in collections for v in ids))
    cluster={v:i for i,v in enumerate(labels)}
    # Identical question keys get the same weights across generators and scorers.
    weights=rng.exponential(size=(reps,len(labels)))
    allrows=[];boot={'choice':[],'code':[]};nchecked=0;errors=[];summary=[]
    with job.phase('groups',total=8,unit='benchmarks') as phase:
        for ind,(kind,panel,ids,fields) in enumerate(collections,1):
            lookup=np.array([cluster[key] for key in ids])
            ww=weights[:,lookup]
            ww=ww/ww.sum(1,keepdims=True)
            keep=np.unique(lookup,return_index=True)[1]
            joint=np.logical_and.reduce([full for name,y,s,full in fields])
            print('INPUT',kind,panel,len(fields),len(ids),'unique',len(keep),'common checks',sum(joint))
            assert joint.sum()>0
            cc=[]
            for name,y,s,full in fields:
                for L in (8,4,16,32):
                    a=block(y,s,L)
                    z=a.mean(axis=0)
                    for h in (30,75,150,200,300):
                        r=risks(z,h)
                        comp=ref[kind,panel,name,2*L,h]
                        err=max(abs(float(comp[k])-r[key]) for k,key in [
                            ('split_mse','split'),('signed_mse','signed'),('delta','change'),('split_r','split_r'),('signed_r','signed_r')])
                        errors.append(err)
                        nchecked+=1
                    if L!=8: continue
                    r=risks(z)
                    cc.append(r)
                    extra=risks(a[keep if kind=='choice' else joint].mean(axis=0))
                    row=dict(kind=kind,panel=panel,scorer=name,**r,restricted_split=extra['split'],restricted_signed=extra['signed'])
                    allrows.append(row)
                    b=risks(ww@a)
                    boot[kind].append(np.array([b['split'],b['signed']]))
            d=average(cc)
            print('GROUP',panel,d)
            phase.row('results',panel=panel,relative=d['ratio'])
            phase.step(ind,relative=d['ratio'])
    with job.phase('aggregate',total=1,unit='decomposition') as p:
        for kind,items in boot.items():
            sub=[r for r in allrows if r['kind']==kind]
            u,v=np.mean(items,axis=0)
            d=dict(subset=kind,**average(sub),restricted=np.mean([r['restricted_signed'] for r in sub])/np.mean([r['restricted_split'] for r in sub]))
            q=np.quantile(v/u,[.025,.5,.975])
            d.update(perturb_low=q[0],perturb_mid=q[1],perturb_high=q[2])
            print('DECOMP',d)
            print('BUDGET_DIAGNOSTICS',kind,'num_negative',sum(r['change']<0 for r in sub),
                  'no_ties split_mse',np.mean([r['blind_split'] for r in sub]),'no_ties signed_mse',np.mean([r['blind_signed'] for r in sub]))
            summary.append(d)
        print('RECONCILED',nchecked,'max_abs',max(errors),'sensitivity draws',reps,'unique keys',len(labels))
        assert nchecked==len(ref)==2380 and max(errors)<3e-11
        pl.write_csv(out/'block_cells.csv',allrows)
        pl.write_csv(out/'block_summary.csv',summary)
        p.step(1)
if __name__=='__main__': main(*map(Path,sys.argv[1:]))
