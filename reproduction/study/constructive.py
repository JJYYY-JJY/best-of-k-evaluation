"""Check one analytic construction across the existing 135 finite populations.

All comparisons reuse pre-existing policies and charges. The 246-vote
coefficients come solely from (K,L,G,B), including integer rounding.
Effect sizes have already been observed, so these are descriptive checks.
"""
from fractions import Fraction as Q
from math import sqrt, fsum
from pathlib import Path
import sys
import numpy as np
from scipy.stats import binom
from logging_api import events
import mixed_transfer as mt
import merged
import nonuniform as nu
from shrinkage import HEAD, read, save, END

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT/'release' if (ROOT/'release'/'allocation.py').exists() else ROOT))
import allocation as alloc
import check_mixture as cert

K, L, G, B = 16, 8, 4800, 300
COUNTS = {'choice':95,'code':24,'fresh':16}


def schedule():
    raw = alloc.equal_votes(K, L, G, B)
    N = sum(n for n,z in raw.values())
    used = sum(d*n for d,(n,z) in raw.items())
    assert (N,used)==(246,4784)
    assert all(alloc.norm(z)==Q(2*n,3*N) and sum(z)!=0 for n,z in raw.values())
    assert alloc.objective(raw)/4 == Q(1,9*N)
    full = [(n,np.array(z,dtype=float)) for d,(n,z) in sorted(raw.items())]
    short = []
    for n,tickets in zip((104,135),cert.design()):
        short.append((n,np.array(tickets,dtype=float)/sum(map(abs,tickets))*(2*n/717)))
    for groups in (full,short):
        check = sum(mt.lift(len(z))@z for n,z in groups)
        np.testing.assert_allclose(check,mt.weights(mt.D),rtol=0,atol=5e-16)
    # An envelope over all independent sign probabilities. Attainment by
    # an actual score law is not required for this sufficient margin.
    gamma=Q(349,10000)
    bound, argmax, ties, count = cert.worst_tail(N, (1+3*gamma)/2)
    assert bound < Q(1,20) and argmax==(0,N,0) and ties==1
    print('ENVELOPE', N, used, 'gamma', gamma, 'error', float(bound),
          'maximizer', argmax, 'extreme cases', count)
    save('third', [dict(depth=d,slates=n,rank=j,z=str(v),abs_error_bound=str(bound) if j==1 and d==24 else '',
                        margin='349/10000',cases=count)
                   for d,(n,z) in sorted(raw.items()) for j,v in enumerate(z,1)])
    return full,short


def probability(groups,x,delta):
    mass = np.ones(1)
    N = sum(n for n,c in groups)
    for n,z in groups:
        a = float((mt.lift(len(z))@z)@x)
        p = np.clip(.5+a/abs(z).sum(),0.,1.)
        mass = np.convolve(mass,binom.pmf(np.arange(n+1),n,p))
    assert abs(mass.sum()-1)<1.e-12
    net = 2*np.arange(N+1)-N
    assert abs(mass@net/(3*N)-delta)<1.e-12
    def measure(cost):
        higher = net*200-cost*3*N
        choose = float(mass@((higher>0)+0.5*(higher==0)))
        theta = delta-cost/200
        return choose, max(theta,0.)-theta*choose
    return measure(0),measure(1)


def main(code,pool,designs,fresh,grouped,transfer,top,shrink):
    job = events.progress(phase='certificate',total=1,unit='bound',interval=0)
    full,short = schedule()
    pairs = read(grouped/'policies.csv')
    archived = read(transfer/'mixed_transfer.csv')
    adjusted = read(top/'top.csv')
    assert pairs.keys()==archived.keys()==adjusted.keys() and len(pairs)==135
    import csv
    with (shrink/'shrinkage_cells.csv').open(newline='') as f:
        scales = {(tuple(r[h] for h in HEAD),r['method']):r for r in csv.DictReader(f)}
    assert len(scales)==135*6
    job.step(1)
    cells=[]
    N=246
    lam=sqrt(N)/(1+sqrt(N))
    with job.phase('evaluate',total=135,unit='configurations') as phase:
        for idx,(key,y,s,p) in enumerate(mt.load_cells(code,pool,designs,fresh),1):
            row = archived.pop(key)
            pair = pairs[key]
            adj = adjusted[key]
            x,delta,_,_,_ = mt.population(y,s,p)
            assert abs(delta-float(row['delta']))<1.e-13
            center,var,labels = mt.integrate(full,x,False)
            assert abs(center-delta)<2.e-13 and labels==N
            if p is None:
                p = np.full(y.shape,1./y.shape[1])
            mass,_ = nu._groups(y,s,p)
            keep,f = np.unique(mass,axis=0,return_counts=True)
            gain,_ = merged.advantages(keep,f/f.sum(),full)
            assert 0<=gain <= var+1.e-14
            zero = delta**2
            rank = lam**2*var+(1-lam)**2*zero
            merged_mse = rank-lam**2*gain
            assert -1e-14 <= merged_mse <= rank <= 1/(9*(1+sqrt(N))**2)+1.e-13
            ((p1,r1),(p2,r2)) = probability(full,x,delta)
            ((p3,r3),(p4,r4)) = probability(short,x,delta)
            assert abs(p3-float(row['two_up']))<2.e-13 and abs(r3-float(row['two_regret']))<2.e-13
            h = abs(delta)
            if h >= .0349:
                assert r1/h < .05
            split = float(pair['raw_mse24'])
            adjhalf = float(scales[key,'adjusted']['mse_half'])
            adjs = float(scales[key,'adjusted']['mse_train'])
            dir24s = float(scales[key,'direct24']['mse_train'])
            assert abs(adjhalf-(float(adj['unbiased'])+zero)/4)<1.e-14
            record = dict(zip(HEAD,key),delta=delta,zero=zero,rank=rank,rank239=float(row['two_mse']),
                          merged=merged_mse,merged239=float(adj['two']),half=(var-gain+zero)/4,
                          merged26=float(adj['affine26']),adjusted=float(adj['shrunk']),adjhalf=adjhalf,
                          split=split,split_half=(split+zero)/4,split_labels=float(pair['raw_labels24']),
                          adv_cross=dir24s-adjs,covered246=int(h>=.0349),covered239=int(h>=.03535),
                          risk246=r1,charged246=r2,risk239=r3,charged239=r4,
                          higher=max(0.,.005-delta),lower=max(0.,delta-.005))
            cells.append(record)
            phase.step(idx,checked=idx)
        assert not archived
    stats=[]
    with job.phase('report',total=3,unit='domains') as phase:
        for i,(domain,n) in enumerate(COUNTS.items(),1):
            sub=[r for r in cells if r['domain']==domain]
            assert len(sub)==n
            def avg(k):
                return fsum(r[k] for r in sub)/n
            def count(k):
                return sum(r[k] for r in sub)
            def beats(a,b):
                return sum(r[a]<r[b]-END for r in sub)
            summary = dict(domain=domain,cells=n,**{k:avg(k) for k in sub[0] if k not in HEAD
                         and k not in ('covered246','covered239')},
                         covered246=count('covered246'),covered239=count('covered239'),
                         maximum=max(abs(r['delta']) for r in sub),
                         cross_wins=sum(r['adv_cross']>END for r in sub),
                         better_rank=beats('rank','rank239'),better_merged=beats('merged','merged239'),
                         better_common=beats('merged','merged26'),better_adj=beats('merged','adjusted'),
                         better_zero=beats('merged','zero'),split_better=beats('split_half','adjhalf'))
            print('THIRD',summary)
            stats.append(summary)
            phase.row('designs',domain=domain,n=n,rank=1e5*avg('rank'),aware=1e5*avg('merged'),
                      half=1e5*avg('half'),split=1e5*avg('split_half'),cross=summary['cross_wins'])
            phase.step(i,checked=135)
    save('third_cells',cells)
    save('third_summary',stats)


if __name__=='__main__':
    main(*map(Path,sys.argv[1:]))
