"""Integrated one-label risk on the same finite laws as the paired comparison.

Every method has the same hard limits of 4,800 scores and 300 labels. Rank
policies use randomized priorities and one label per slate. Two additional
procedures can use the score tie boundaries. This is a descriptive comparison
on fixed populations and uses no fitted coefficients from these populations.
"""
import csv
from fractions import Fraction as Q
from functools import lru_cache
from itertools import product
import json
from math import comb, sqrt
from pathlib import Path
import sys

import numpy as np
from scipy.special import softmax
from scipy.stats import binom

from frontier import betacdf
from logging_api import events
import nonuniform as nu
import pools
from verify_blocks import groups

L, K, G, D = 8, 16, 4800, 72
METHODS = ('zero', 'direct16', 'direct24', 'affine26', 'two_raw', 'two', 'eight',
           'ties16', 'ties24')


@lru_cache(None)
def lift(d, degree=D):
    """Order statistic of a uniformly selected subset, in the full rank basis."""
    e = np.array([[comb(i, j)*comb(degree-i-1, d-j-1)/comb(degree, d)
                   for j in range(d)] for i in range(degree)])
    np.testing.assert_allclose(e.sum(0), 1., rtol=0, atol=2e-15)
    return e


def weights(d):
    return lift(K, d)[:, -1] - lift(L, d)[:, -1]


def designs(affine, mixed, finite):
    doc = json.loads((mixed/'mixed_certificates.json').read_bytes())
    packed = next(r['primal']['groups'] for r in doc['designs'] if r['cap'] == 300)
    z8 = [(r['n'], np.array(r['C'])*float(Q(r['alpha']))/doc['UNIT']) for r in packed]
    def selected(root, stem, d):
        obj = json.loads((root/(stem+'_certificates.json')).read_bytes())
        r = next(r for r in obj['designs'] if r['tag']=='depth' and r['d']==d)
        assert (r['L'], r['K'], r['n']) == (L,K,G//d)
        return np.array(r['C'])*float(Q(r.get('alpha','1')))/r['denom']
    c25, c26 = selected(finite,'common',25), selected(affine,'affine',26)
    v = np.zeros(15)
    v[[10, 12]] = [1/10, 9/10]
    a = 208/717
    tickets = [(104, -a*v), (135, weights(24)+a*(lift(15,24)@v))]
    assert sum(n*len(c) for n,c in tickets) == sum(n*len(c) for n,c in z8) == G
    assert sum(n for n,c in z8) == 239
    assert max(abs(abs(c).sum()/(2*n)-1/717) for n,c in tickets) < 1.e-15
    np.testing.assert_allclose(sum(lift(len(c))@c for _,c in tickets),
                               weights(D), rtol=0, atol=5e-16)
    lam = sqrt(239)/(1+sqrt(239))
    methods = dict(direct16=[(300,weights(16))], direct24=[(200,weights(24))],
                   affine26=[(184,c26)], two_raw=tickets,
                   two=[(n,lam*c) for n,c in tickets], eight=z8)
    return methods, [(192,c25)]


def load_cells(code, pool, designs, fresh):
    panels, common, _ = pools.inputs(pool,designs)
    for domain,panel,_,fields in groups(code,pool,panels,common):
        for name,y,s,_ in fields:
            yield (domain,panel,name),y,s,None
    with (fresh/'prospective_curves.csv').open(newline='') as f:
        for r in csv.DictReader(f):
            panel = r['panel']
            with np.load(fresh/f"{panel}_{r['generator']}.npz",allow_pickle=False) as data:
                y = data['y']
                p = softmax(np.where(data['legal'],data['logits'],-np.inf),axis=1)
            with np.load(fresh/f"{panel}_{r['source']}.npz",allow_pickle=False) as data:
                score = data[r['ranker']]
            name = '/'.join(r[k] for k in ['generator','source','ranker'])
            yield ('fresh',panel,name),y,score,p


@lru_cache(None)
def grid(H):
    return betacdf(D,np.arange(H+1)/H)


def population(y,s,p):
    base = p is None
    if base:
        p = np.full(y.shape, 1./y.shape[1])
    mass, labels = nu._groups(y,s,p)
    ends = np.cumsum(mass,axis=1)
    lower = np.zeros_like(ends)
    lower[:,1:] = ends[:,:-1]
    # Average signed accuracy on each score interval, then integrate all
    # rank densities at one high degree. No CDF is supplied to the policy.
    q,j = np.nonzero(mass)
    r,b = lower[q,j],np.minimum(ends[q,j],1.)
    u = labels[q,j,1]-.5
    if base:
        H = y.shape[1]
        # Every endpoint belongs to the same grid. Sum before integrating.
        h = np.rint(r*H).astype(int)
        k = np.rint(b*H).astype(int)
        a = np.bincount(k,u,minlength=H+1)-np.bincount(h,u,minlength=H+1)
        x = (a@grid(H))/len(y)
    else:
        x = (u@(betacdf(D,b)-betacdf(D,r)))/len(y)
    delta = float(u@(b**K-r**K-b**L+r**L)/len(y))
    np.testing.assert_allclose(x@weights(D),delta,rtol=0,atol=3e-13)
    return x, delta, r, mass[q,j], len(y)


def coalesced(r,w,nq,d):
    # Top score occurs exactly z times. Remaining scores must lie below it.
    z = np.arange(1,d-L+1)
    p = np.array([comb(d,int(i)) for i in z])*(w[:,None]**z)*(r[:,None]**(d-z))
    p = p.sum(axis=0)/nq
    t = np.array([comb(d-int(i),L)/comb(d,L)-comb(d-int(i),K)/comb(d,K) for i in z])
    assert t.min()>0 and t.max()<=L/d+1e-14 and p.sum()<=1+2e-12
    return float(p@t**2), float(p.sum())


def integrate(groups, x, decision):
    counts = 0
    center,variance = 0.,0.
    if decision:
        pmf = np.ones(1)
    for n,c in groups:
        norm = abs(c).sum()
        mean = float((lift(len(c))@c)@x)
        assert norm>0 and abs(mean)<=norm/2+1e-13
        center += mean
        variance += max(0.,norm**2/4-mean**2)/n
        counts += n
        if decision:
            p = np.clip(.5+mean/norm,0.,1.)
            pmf = np.convolve(pmf,binom.pmf(np.arange(n+1),n,p))
    if decision:
        assert abs(pmf.sum()-1)<1e-12
        return float(pmf[counts//2+1:].sum()+.5*(counts%2==0)*pmf[counts//2])
    return center,variance,counts


def report(key, y, s, p, ref, methods, c25):
    x,delta,r,w,nq = population(y,s,p)
    check = abs(delta-float(ref['delta']))
    assert check < 2.e-12
    row = dict(zip(('domain','panel','score'),key), questions=nq, delta=delta)
    def add(method,center,var,labels):
        bias = center-delta
        loss = bias*bias+var
        assert var>=-1e-15 and 0<=labels<=300+1.e-9
        row.update({method+'_'+k:float(v) for k,v in dict(
            mse=loss, rmse=np.sqrt(max(0.,loss)), bias=bias, variance=var, labels=labels).items()})
    add('zero',0,0,0)
    for method, groups in methods.items():
        center,var,labels = integrate(groups,x,False)
        if method in ('direct16','direct24','two_raw'):
            check = max(check,abs(center-delta))
        add(method,center,var,labels)
    for d in (16,24):
        second,prob = coalesced(r,w,nq,d)
        n = G//d
        add('ties'+str(d),delta,max(0.,second-delta*delta)/n,n*prob)
        assert second+2e-13>=delta**2
        assert row[f'ties{d}_mse']<=row[f'direct{d}_mse']+1e-14
    for tag,up in [('always',1.),('common25',integrate(c25,x,True)),
                   ('two',integrate(methods['two_raw'],x,True))]:
        row[tag+'_up']=up
        row[tag+'_regret']=max(0.,delta)*(1-up)+max(0.,-delta)*up
    assert check < 2.e-12
    row['unbiased_check']=check
    return row


def self_test():
    # Enumerate uniform tiny slates, independently of the top mass formula.
    for d in (4,6):
        for scores in [(0,0,0),(0,0,1),(0,1,2)]:
            second,active=0.,0.
            values,counts=np.unique(scores,return_counts=True)
            mass=counts/3
            for draw in product(scores,repeat=d):
                z=draw.count(max(draw))
                a=comb(d-z,2)/comb(d,2)-comb(d-z,4)/comb(d,4)
                second+=a*a/3**d
                active+=(a>0)/3**d
            joint=np.repeat(mass[:,None],d,axis=1)
            below=(np.cumsum(mass)-mass)[:,None]
            z=np.arange(1,d+1)
            prob=(joint**z*below**(d-z)*np.array([comb(d,i)for i in z])).sum(axis=0)
            a=np.array([comb(d-i,2)/comb(d,2)-comb(d-i,4)/comb(d,4) for i in z])
            np.testing.assert_allclose([prob@a**2,prob[a>0].sum()],[second,active],
                                       rtol=0,atol=2.e-13)
    # A two-point distribution with unequal probabilities and deterministic labels.
    for p in (.2,.5,.8):
        y=np.array([[0,1]])
        x,delta,r,w,nq=population(y,y,np.array([[p,1-p]]))
        np.testing.assert_allclose(delta,p**8-p**16,atol=1.e-13,rtol=0)
        for d in (16,24):
            q=np.arange(d+1)
            mass=binom.pmf(q,d,1-p)
            t=np.array([comb(d-i,L)/comb(d,L)-comb(d-i,K)/comb(d,K) for i in q])
            np.testing.assert_allclose(coalesced(r,w,nq,d),[mass@t**2,mass[t>0].sum()],
                                       atol=1.e-13,rtol=0)


def main(code,pool,baseline,fresh,finite,affine,mixed,prefix):
    job=events.progress(phase='inputs',total=1,unit='suite',interval=0)
    self_test()
    methods,decision=designs(affine,mixed,finite)
    with (prefix/'prefix_sensitivity_cells.csv').open(newline='') as f:
        ref={(r['domain'],r['panel'],r['score']):r for r in csv.DictReader(f)
             if (r['sample'],r['L'],r['h'])==('all','8','150')}
    assert len(ref)==135
    job.step(1)
    rows=[]
    with job.phase('policies',total=135,unit='configurations') as phase:
        for i,(key,y,s,p) in enumerate(load_cells(code,pool,baseline,fresh),1):
            rows.append(report(key,y,s,p,ref.pop(key),methods,decision))
            phase.step(i,checked=len(rows))
        assert len(rows)==135 and not ref
    summary=[]
    with job.phase('aggregate',total=3,unit='domains') as phase:
        for i,domain in enumerate(('choice','code','fresh'),1):
            sub=[r for r in rows if r['domain']==domain]
            assert len(sub)==[95,24,16][i-1]
            def mean(key):
                return float(np.mean([r[key] for r in sub]))
            def wins(left,right):
                return sum(r[left+'_mse'] < r[right+'_mse']-1e-14 for r in sub)
            for method in METHODS:
                line=dict(domain=domain,method=method,cells=len(sub),
                          mean_labels=mean(method+'_labels'),
                          mse=mean(method+'_mse'), mean_rmse=mean(method+'_rmse'),
                          mean_bias=mean(method+'_bias'),variance=mean(method+'_variance'),
                          beats_zero=wins(method,'zero'),beats_affine26=wins(method,'affine26'),
                          beats_eight=wins(method,'eight'),beats_ties24=wins(method,'ties24'))
                summary.append(line)
                print('ESTIMATE',domain,method,'labels',line['mean_labels'],
                      'MSE*1e5',1e5*line['mse'],'mean_RMSE_pp',100*line['mean_rmse'],
                      'beats_zero',line['beats_zero'],'beats_affine26',line['beats_affine26'],
                      'beats_eight',line['beats_eight'],'beats_ties24',line['beats_ties24'])
            print('DECISIONS',domain,'mean regret pp',*[(m,100*mean(m+'_regret'))
                  for m in ('always','common25','two')])
            phase.row('estimation',domain=domain,cells=len(sub),common=1e5*mean('affine26_mse'),
                      simple=1e5*mean('two_mse'),mixed=1e5*mean('eight_mse'),
                      ties=1e5*mean('ties24_mse'),zero=1e5*mean('zero_mse'))
            phase.step(i,checked=len(rows))
        print('UNBIASED',max(r['unbiased_check'] for r in rows))
        pools.write_csv(Path('out/mixed_transfer.csv'),rows)
        pools.write_csv(Path('out/mixed_transfer_summary.csv'),summary)


if __name__=='__main__':
    main(*map(Path,sys.argv[1:]))
