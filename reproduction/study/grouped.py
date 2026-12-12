"""Capped conditional estimation. Reuse frozen sufficient moments, no new labels."""
import csv
import math
import sys
from fractions import Fraction as F
from itertools import product
from math import comb as C
from pathlib import Path
import numpy as np
from scipy.stats import binom

import conditional
from logging_api import events
from pools import write_csv


def pieces(n,h):
    t=min(n,h)
    k,r=divmod(n,t)
    return [(k,t-r),(k+1,r)]


def blocked(n,h,pi,r,v,w,delta):
    pairs = sum(m*k*(k-1) for k,m in pieces(n,h))
    var = (w-delta**2)/n + pairs*(r*v-delta**2)/n**2
    labels = 2*sum(m*(1-(1-pi)**k) for k,m in pieces(n,h))
    return var,labels


def check_blocks():
    atoms=[(F(1,6),F(0),F(0)), (F(1,3),F(1,5),F(-1,3)),
           (F(1,6),F(1,2),F(0)), (F(1,3),F(1),F(1,3))]
    pi = sum(a for a,b,x in atoms if b)
    r = sum(a*b for a,b,x in atoms)
    v = sum(a*b*x*x for a,b,x in atoms)
    w = sum(a*b*b*x*x for a,b,x in atoms)
    delta = sum(a*b*x for a,b,x in atoms)
    for n in range(1,6):
        for h in range(1,n+2):
            ex,var,e=0,0,0
            for k,m in pieces(n,h):
                if not m:
                    continue
                y,z,t=0,0,0
                for rows in product(atoms,repeat=k):
                    p = math.prod(a for a,b,x in rows)
                    S = sum(b for a,b,x in rows)
                    if not S:
                        continue
                    for _,b,x in rows:
                        y += p*b/S*(S*x)
                        z += p*b/S*(S*x)**2
                        t += p*b/S*2
                ex += m*y
                var += m*(z-y**2)
                e += m*t
            assert ex==n*delta and (var/n**2,e)==blocked(n,h,pi,r,v,w,delta)


def check_coeff(L):
    """Clear a hypergeometric denominator by multiplying by C(2L,z)."""
    h = [F(C(L,z),C(2*L,z)) for z in range(2*L+1)]
    for z in range(1,2*L+1):
        a = F(C(2*L,z),C(3*L,z))
        t = a*(1-h[z])
        u = sum(C(L,s)*C(L,z-s)*h[s] for s in range(max(1,z-L),min(L,z)+1))
        phi = 4*u-C(2*L,z)*(3*t*(1-h[z])+h[z])
        assert 0<=t<=F(1,3) and phi>=0 and (phi==0)==(z==1)


def binary(L,d):
    """Low level probability 2/5. Its label is 1 on half the prompts, 0 otherwise."""
    C_d=F(L,d)
    m1=m2=p=0
    for j in range(L,d):
        share=F(C(d,j)*2**j*3**(d-j),5**d)
        t=F(C(j,L),C(d,L))-F(C(j,2*L),C(d,2*L))
        assert 0<t<=C_d
        p+=share
        m1+=share*t
        m2+=share*t*t
    assert m1==F(2,5)**L-F(2,5)**(2*L)
    return dict(d=d,c=float(C_d),pi=float(p),r=float(m1/C_d),delta=0.,
                v=float(m1*C_d),u=float(m2),b2=float(m2/C_d**2))


def stress(L):
    G,h=600*L,150
    row=dict(L=L)
    cases=[]
    for j in (2,3):
        d=j*L
        u=binary(L,d)
        result=conditional.from_moments(u,G,h)
        n=G//d
        pi,r,v,w=(u[x] for x in ['pi','r','v','u'])
        block,labels=blocked(n,h,pi,r,v,w,0.)
        # F is the difference quotient of the expected capped count per slate.
        # Compute its complement from the expected overflow to avoid cancellation.
        # J is the expected overflow at r divided by n*r.
        i=np.arange(h+1,n+1)
        overflow=lambda a:(i-h)@binom.pmf(i,n,a)/n
        fail=(overflow(pi)-overflow(r))/(pi-r)
        full=overflow(r)/r
        kernel=np.arange(h,n)
        extra=(kernel+1-h)@binom.pmf(kernel,n-1,r)/h
        stable=(w+fail*(v-w)+extra*v-full*(r-u['b2'])*v/(h*r))/n
        assert abs(result['prefix_mse']-stable)<2.e-12*v/n
        cases.append(dict(raw=result['raw_mse'],prefix=stable,block=block,
                          unlimited=w/n,pi=pi,r=r,labels=labels))
        row.update({k+str(j):a for k,a in cases[-1].items()})
    for a in ['raw','prefix','block','unlimited']:
        row[a+'_ratio']=cases[1][a]/cases[0][a]
    assert row['raw_ratio']<=1+1e-12 and row['unlimited_ratio']<=2 and row['block_ratio']<=2
    return row


def read(path):
    with path.open() as f:
        return list(csv.DictReader(f))


def recover(row):
    d=int(row['depth'])
    return dict(d=d,c=8/d,pi=float(row['pi']),r=float(row['r']),v=float(row['v']),
                delta=float(row['delta']),u=float(row['w']),b2=float(row['u']))


def policies(x,y):
    a,b=map(recover,(x,y))
    assert (a['d'],b['d'])==(16,24) and x['panel']==y['panel'] and x['domain']==y['domain']
    assert abs(a['delta']-b['delta'])<1.e-11
    out=dict(domain=x['domain'],panel=x['panel'],score=x.get('scorer') or
             ('/'.join(x[k] for k in ['generator','source','ranker'])))
    for r,t in [(x,a),(y,b)]:
        d=t['d']
        pre=conditional.from_moments(t,4800,150)
        for mode in ['prefix','raw']:
            for metric in ['mse','labels']:
                k=mode+'_'+metric
                assert abs(float(r[k])-pre[k])<1.e-10
                out[k+str(d)]=pre[k]
        var,labels=blocked(4800//d,150,*[t[k] for k in ['pi','r','v','u','delta']])
        out['block_mse'+str(d)]=var
        out['block_labels'+str(d)]=labels
        assert 0<=var <= 2*pre['raw_mse']+1.e-14 and 0<=labels<=300+1e-9
    assert out['block_mse24']<=2*out['block_mse16']+1.e-14
    f=lambda z:conditional.from_moments(z,4416,138)
    pilot=conditional.from_moments(a,384,12)
    p=float(binom.sf(12,24,a['r']))
    lo,hi=f(a),f(b)
    out['p24']=p
    for key,e in [('mse',2),('labels',0)]:
        term='prefix_'+key
        u=.08**e*pilot[term]+.92**e*((1-p)*lo[term]+p*hi[term])
        out['pilot_'+key]=u
    out['oracle_mse']=min(out['prefix_mse16'],out['prefix_mse24'])
    return out


def main(archive,fresh):
    job=events.progress(phase='check',total=128,unit='integer certificates',interval=0)
    root=Path('out')
    check_blocks()
    for L in range(1,129):
        check_coeff(L)
        job.step(L)
    print('PASS small exact grouping laws and hypergeometric coefficients',sum(2*j for j in range(1,129)))
    rows=[]
    with job.phase('stress',total=7,unit='doublings') as stage:
        for t in range(1,8):
            row=stress(2**t)
            rows.append(row)
            print('STRESS',row)
            stage.step(t)
        write_csv(root/'stress.csv',rows)
    data=read(archive/'enhanced_cells.csv')+read(fresh/'prospective_estimators.csv')
    assert len(data)==270
    matches=[]
    with job.phase('policies',total=135,unit='configurations') as stage:
        for t,(x,y) in enumerate(zip(data[::2],data[1::2]),1):
            matches.append(policies(x,y))
            stage.step(t)
        write_csv(root/'policies.csv',matches)
    summary=[]
    with job.phase('report',total=3,unit='domains') as stage:
        for t,domain in enumerate(['choice','code','fresh'],1):
            pool=[r for r in matches if r['domain']==domain]
            assert len(pool)==[95,24,16][t-1]
            cols=list(pool[0])[3:]
            a=dict(domain=domain,n=len(pool))|{k:float(np.mean([r[k] for r in pool])) for k in cols}
            for mode in ['prefix','raw','block']:
                key=mode+'_mse'
                a[mode+'_ratio']=a[key+'24']/a[key+'16']
                a[mode+'_deeper_worse']=sum(r[key+'24']>r[key+'16']+1e-14 for r in pool)
            a['pilot_oracle']=a['pilot_mse']/a['oracle_mse']
            print('ANALYSIS',a)
            summary.append(a)
            stage.row('designs',domain=domain,blocked=a['block_ratio'],prefix=a['prefix_ratio'],
                      pilot=a['pilot_oracle'])
            stage.step(t)
        write_csv(root/'policy_summary.csv',summary)


if __name__=='__main__':
    main(*map(Path,sys.argv[1:]))
