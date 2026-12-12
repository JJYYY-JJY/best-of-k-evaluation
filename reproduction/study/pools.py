"""Exact replay on finite distributions, with uniform tie averaging."""
from pathlib import Path
from math import comb
from functools import lru_cache
import hashlib,json,csv
import numpy as np
from frontier import betacdf,err

def digest(a):
    return hashlib.sha256(a).hexdigest()

def inputs(pools,designs):
    raw=(pools/'manifest.json').read_bytes()
    assert digest(raw) in ('15c47e692a66adb74391a5b2e66addbef84a39c421f69837ddaa2e891ba67556',
                           '14bdb0d43bffbdad8669736a0474b842eb0b5bb2f74a00e79e47f6633b64e890')
    manifest=json.loads(raw)
    common=set.intersection(*(set(v['score_hashes']) for v in manifest.values()))
    raw=(designs/'frontiers.json').read_bytes()
    assert digest(raw)=='6c91b917ad74e311a3ef905406d03fa57fe1afbedcab0e590288beaa72995aa6'
    return manifest,common,json.loads(raw)

def verify_one(root,panel,meta):
    z=np.load(root/(panel+'.npz'),allow_pickle=False)
    y,q,names,S=z['y'],z['q'],list(map(str,z['names'])),z['scores']
    assert y.shape==(meta['n'],100) and S.shape==(len(names),*y.shape)
    assert np.isfinite(S).all() and digest(y.tobytes())==meta['label_hash']
    if 'question_hash' in meta:
        assert digest(q.tobytes())==meta['question_hash']
    assert set(names)==set(meta['score_hashes'])
    for key,s in zip(names,S):
        assert digest(s.tobytes())==meta['score_hashes'][key]
    return y,q,names,S

def by_rank(y,s):
    """Fraction correct within each tied block in ascending order."""
    assert y.shape==s.shape
    o=np.argsort(s,axis=-1,kind='stable')
    a=np.take_along_axis(s,o,axis=-1)
    z=np.take_along_axis(y,o,axis=-1).astype(float)
    first=np.ones_like(a,dtype=bool)
    first[:,1:]=a[:,1:]!=a[:,:-1]
    ix=np.flatnonzero(first)
    freq=np.diff(np.r_[ix,z.size])
    vals=np.add.reduceat(z.ravel(),ix)/freq
    result=np.repeat(vals,freq).reshape(a.shape)
    assert np.allclose(result.sum(1),y.sum(1))
    return result

@lru_cache(None)
def curve_weights(size,K):
    return np.diff((np.arange(size+1)/size)**K)

@lru_cache(None)
def subset(size,k):
    """Weights on all ranks for a uniform subset of k out of size items."""
    assert 0<k<=size
    return np.array([comb(i,k-1)/comb(size,k) for i in range(size)])

@lru_cache(None)
def rank_weights(size,m):
    z=np.diff(betacdf(m,np.arange(size+1)/size),axis=0)
    assert np.max(abs(z.sum(0)-1))<1e-12 and np.min(z)>-1e-13
    assert np.max(abs(z[:,-1]-curve_weights(size,m)))<1e-12
    return z

def means(profile,m):
    return np.asarray(profile)@rank_weights(len(profile),m)

def score_means(y,s):
    """An independent calculation, using original empirical score CDF endpoints."""
    out=[]
    for score,label in zip(s,y):
        a=np.sort(score)
        lo=np.searchsorted(a,score,side='left')/len(score)
        hi=np.searchsorted(a,score,side='right')/len(score)
        out.append(np.mean((hi**16-lo**16)/(hi-lo)*label))
    return np.mean(out)

def reference_rules(m,L,K):
    # Comparison weights are on ascending ranks. Each comparator gets ONE label.
    a,b,c=subset(m,m),subset(m,m//2),subset(m,m//4)
    t=np.log2(K/m)
    # Forward quadratic fit on dyadic budgets (log2 budget coordinate).
    extrap=t*(a-b)+t*(t+1)*.5*(a-2*b+c)
    return dict(adjacent=a-subset(m,m-1),half=a-b,quadratic=extrap,
                shallow=a-subset(m,L if L<m else m//2))

def evaluate(v,d):
    m,L,K,n=[d[k] for k in ('m','L','K','n')]
    low=v@curve_weights(len(v),L)
    high=v@curve_weights(len(v),K)
    change=high-low
    if abs(change)<1e-13:change=0.
    result=dict(m=m,L=L,K=K,n=n,base=low,future=high,delta=change,
                guaranteed=int(abs(change)>=d['upper']),margin=d['upper'])
    z=means(v,m)
    assert max(abs(z@subset(m,k)-v@curve_weights(len(v),k)) for k in (1,L,m))<1e-12
    rules=reference_rules(m,L,K)
    rules['signed']=np.asarray(d['C'])/d['denom']
    result.update(up_wrong=float(change<0),stay_wrong=float(change>0),
                  up_loss=max(0.,-change),stay_loss=max(0.,change))
    for name,c in rules.items():
        s=np.sum(abs(c))
        mu=(2*z-1)@c/s
        result[name+'_mean']=mu
        e=float(err(n,mu*np.sign(change)))
        result[name+'_wrong']=e
        result[name+'_loss']=e*abs(change)
        if name=='signed':
            assert abs(s*mu/2-change)<=d['bias']+1e-11
            assert not result['guaranteed'] or e<=.05+1e-11
    n_direct=n*m//K
    e=float(err(n_direct,abs(change)/(1-L/K)))
    result['direct_wrong']=e
    result['direct_loss']=e*abs(change)
    return result

def write_csv(f,rows):
    with f.open('w',newline='') as h:
        w=csv.DictWriter(h,fieldnames=rows[0].keys())
        w.writeheader()
        w.writerows(rows)
