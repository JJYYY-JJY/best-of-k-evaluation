"""Tie information for every one-label estimator in the rank comparison.

Probability-weighted enumeration on the finite laws of mixed_transfer.
Each merged rule preserves every per-question mean, including any bias.
"""
import ctypes
import csv
from itertools import product
from pathlib import Path
import sys

import numpy as np

from logging_api import events
import pools
import nonuniform as nu
import mixed_transfer as mt

F64 = np.ctypeslib.ndpointer(dtype=np.float64,flags=('C_CONTIGUOUS','ALIGNED'))
lib = ctypes.CDLL(str(Path.cwd()/'out/merge.so'))
lib.blocknorm.argtypes = [ctypes.c_int,ctypes.c_int,ctypes.c_int,F64,F64,F64]
lib.blocknorm.restype = ctypes.c_int


def norm(mass, c):
    assert mass.ndim == 2
    out = np.empty((len(mass),2))
    status=lib.blocknorm(*mass.shape,len(c),np.ascontiguousarray(mass,dtype=float),
                          np.ascontiguousarray(c,dtype=float),out)
    if status:
        raise ArithmeticError(f"block moment status {status}")
    bound = abs(c).sum()
    assert out[:,1].max() <= bound**2+1.e-11
    assert out[:,0].min() >= abs(c.sum())-1.e-11
    return out


def self_test():
    # Brute force every ordered draw, then sum signed coefficients by tie.
    checked = 0
    for masses in [[1.], [.2, .8], [.2,.3,.5], [.5,0.,.1,.4]]:
        p = np.array(masses)
        for c in ([1,-1],[.5,0,-.1,.2],[-.3,.2,.1,-.6,.2],[0.,-.25,0,.25,0,0]):
            c = np.array(c)
            means = np.zeros(2)
            for sample in product(range(len(p)),repeat=len(c)):
                a = np.asarray(sample)
                val = abs(np.bincount(np.sort(a),c,minlength=len(p))).sum()
                means += p[a].prod()*np.array([val,val*val])
                checked += 1
            np.testing.assert_allclose(norm(p[None],c)[0],means,rtol=0,atol=2e-13)
    return checked


def advantages(mass, freq, components):
    # Difference of second moments. The first moments agree for every
    # question, and groups of slates are independent.
    gain, floor = 0.,0.
    for n,c in components:
        s = abs(c).sum()
        if not (np.any(c<0) and np.any(c>0)):
            moment = s*s
        else:
            moment = float(freq@norm(mass,c)[:,1])
        gain += max(0.,s*s-moment)/(4*n)
        floor += max(0.,moment-c.sum()**2)/(4*n)
    return gain, floor


def main(code,pool,baseline,fresh,finite,affine,mixed,transfer):
    job = events.progress(phase='enumerate',total=1,unit='oracle',interval=0)
    count = self_test()
    methods,_=mt.designs(affine,mixed,finite)
    for name,components in methods.items():
        if not name.startswith('direct'):
            # If the sum of the coefficients is nonzero, the merged mass
            # cannot vanish. These designs always buy one label per row.
            assert all(abs(c.sum())>1e-7 for n,c in components)
    with (transfer/'mixed_transfer.csv').open(newline='') as f:
        lookup={(r['domain'],r['panel'],r['score']):r for r in csv.DictReader(f)}
    assert len(lookup)==135
    print('ORACLE',count)
    job.step(1)
    rows,errors=[],[]
    with job.phase('merge',total=135,unit='configurations') as phase:
        for i,(key,y,s,p) in enumerate(mt.load_cells(code,pool,baseline,fresh),1):
            row = lookup.pop(key)
            if p is None:
                p=np.full(y.shape,1/y.shape[1])
            mass,_=nu._groups(y,s,p)
            keep,counts=np.unique(mass,axis=0,return_counts=True)
            counts=counts/counts.sum()
            record=dict(zip(('domain','panel','score'),key),distributions=len(keep))
            for name,components in methods.items():
                if name=='two_raw':
                    continue
                gain,headroom=advantages(keep,counts,components)
                mse=float(row[name+'_mse'])-gain
                assert mse>=float(row[name+'_bias'])**2-1.e-12
                if name.startswith('direct'):
                    errors.append(abs(mse-float(row['ties'+name[-2:]+'_mse'])))
                record[name]=max(0.,mse)
                record[name+'_saved']=gain
                record[name+'_variable']=headroom
            record['zero']=float(row['zero_mse'])
            record['two_raw']=float(row['two_raw_mse'])-record['two_saved']*((1+239**.5)/239**.5)**2
            rows.append(record)
            phase.step(i,checked=len(rows))
        assert not lookup and max(errors)<5.e-14
        print('CHECKS',len(errors),max(errors),'distributions',sum(r['distributions'] for r in rows))
    stats=[]
    with job.phase('summary',total=3,unit='domains') as stage:
        for i,domain in enumerate(('choice','code','fresh'),1):
            subset=[r for r in rows if r['domain']==domain]
            def avg(k):
                return float(np.mean([r[k] for r in subset]))
            for name in list(methods)+['zero']:
                def beats(other):
                    return sum(int(r[name]<r[other]-1e-14) for r in subset)
                result=dict(domain=domain,method=name,cells=len(subset),mse=avg(name),
                            mean_rmse=float(np.mean([r[name]**.5 for r in subset])),
                            beats_zero=beats('zero'),beats_affine26=beats('affine26'),
                            beats_direct24=beats('direct24'),beats_eight=beats('eight'))
                stats.append(result)
                print('TIE_AWARE',domain,name,'MSE*1e5',result['mse']*1e5,
                      'beats_zero',beats('zero'),'beats_affine26',beats('affine26'),
                      'beats_direct24',beats('direct24'),'beats_eight',beats('eight'))
            stage.row('risks',domain=domain,cells=len(subset),direct24=1e5*avg('direct24'),
                      common26=1e5*avg('affine26'),two=1e5*avg('two'),eight=1e5*avg('eight'))
            stage.step(i,checked=len(rows))
        pools.write_csv(Path('out/merged.csv'),rows)
        pools.write_csv(Path('out/merged_summary.csv'),stats)


if __name__=='__main__':
    main(*map(Path,sys.argv[1:]))
