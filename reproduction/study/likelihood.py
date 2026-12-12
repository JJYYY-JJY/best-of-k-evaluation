"""A test using the known numerical levels and their labels, without IDs.

Use a discrete approximation to the log likelihood ratio only to define
the test. Its two directional error bounds are exact rational enclosures.
Tables may be unequal only on the rows in the archived ID plans.
"""
from collections import Counter
from fractions import Fraction as F
from itertools import product
import json
from pathlib import Path
import sys
from logging_api import events
from matched import N, H, M, records, rank_arrays, reconstruct, pl
import numpy as np

UNIT=1<<96
STRIDE=24
SCALE=16
CUT=16*SCALE
SIZE=2*CUT+1


def weight(a,b):
    """Nearest integer to SCALE*log2(a/b), using integer comparisons."""
    if a<b:return -weight(b,a)
    assert 0<b<=a
    p=(a**(2*SCALE))//(b**(2*SCALE))
    return p.bit_length()//2


def one_row(y,z,e,m):
    pop=[Counter(),Counter()]
    start=0
    for i in np.flatnonzero(e):
        t=int(i)+1
        a,b=int(y[start:t].sum()),int(z[start:t].sum())
        for u,v in ((a,b),(t-start-a,t-start-b)):
            if u and v:
                k=weight(u,v)
                pop[0][k]+=u
                pop[1][k]+=v
        start=t
    assert start==len(y)==len(z)
    for dist in pop:
        curr={0:1}
        for i in range(m):
            acc=Counter()
            for t,a in curr.items():
                for u,b in dist.items():
                    acc[t+u]+=a*b
            curr=acc
        assert sum(curr.values())<=len(y)**m
        yield curr


def pack(values):
    return int.from_bytes(b''.join(v.to_bytes(STRIDE,'little') for v in values),'little')


def prepare(counts):
    low,high=min(min(counts),0),max(max(counts),0)
    return low,high,pack([counts[v] for v in range(low,high+1)])


def advance(prev,poly,den):
    assert sum(prev)<=UNIT and den*UNIT<1<<(8*STRIDE)
    # Product digits cannot carry as the entire unscaled mass < radix.
    lo,hi,p=poly
    size=len(prev)+hi-lo
    out=(pack(prev)*p).to_bytes(size*STRIDE,'little')
    hist=[int.from_bytes(out[i:i+STRIDE],'little') for i in range(0,len(out),STRIDE)]
    rhs=hist[-lo:len(prev)-lo]
    rhs[0]+=sum(hist[:-lo])
    rhs[-1]+=sum(hist[len(prev)-lo:])
    return [x//den for x in rhs]


def integrate(counts,den,n,cut=CUT):
    assert 0<sum(counts.values())<=den
    p=prepare(counts)
    x=[0]*(2*cut+1)
    x[cut]=UNIT
    for _ in range(n):
        x=advance(x,p,den)
    # No pruning. Dropped mass bound includes all downward rounding.
    lost=n*len(x)
    assert sum(x)*den**n<=UNIT*sum(counts.values())**n<=(sum(x)+lost)*den**n
    return x


def test():
    for j in range(1,101):
        assert weight(j,j)==0
    assert weight(1,2)==-SCALE and weight(16,1)==4*SCALE
    n=5
    checked=0
    for cut in [2,4,10]:
        for values in [[-3,0,1,1],[-1,0,5],[1],[0,0],[-1,-7]]:
            den=len(values)+1
            p=integrate(Counter(values),den,n,cut)
            q=[0]*len(p)
            for path in product(values,repeat=n):
                u=0
                for v in path:
                    u=max(-cut,min(cut,u+v))
                q[u+cut]+=1
                checked+=1
            assert all(0<=UNIT*a-b*den**n<=n*len(p)*den**n for a,b in zip(q,p))
    return checked


def decide(a,b):
    """Above the cutoff choose A. On it choose A with probability p."""
    best=None
    s,t=0,sum(b)
    for j,(x,y) in enumerate(zip(a,b,strict=True)):
        s+=x
        t-=y
        p=min(F(1),max(F(0),F(s-t,x+y))) if x+y else F(0)
        ra,rb=(s-x*p+N*SIZE)/UNIT,(t+y*p+N*SIZE)/UNIT
        candidate=max(ra,rb),j-CUT,p,ra,rb
        if best is None or candidate[0]<best[0]:
            best=candidate
    return best


def main(pool,ident,channel):
    job=events.progress(phase='check',total=1,unit='suite',interval=0)
    print('BRUTE',test())
    refs=records(channel/'disclosure.csv')
    unknown=[r for r in refs if not (int(r['scores_pass'])+int(r['scores_fail']))]
    assert len(unknown)==1 and unknown[0]['key']=='w008'
    ref=unknown[0]
    meta=json.loads((pool/'manifest.json').read_text())
    y,_,names,fields=pl.verify_one(pool,ref['panel'],meta[ref['panel']])
    u,e=rank_arrays(y,fields[list(names).index(ref['scorer'])])
    plan=json.loads((ident/'deterministic'/f"{ref['key']}.json").read_bytes())[str(N)]['plan']
    v=reconstruct(u,plan)
    ix=np.flatnonzero(np.any(u!=v,axis=1))
    assert len(ix)==int(ref['altered_rows'])
    den=len(y)*H**M
    a,b=(Counter({0:(len(y)-len(ix))*H**M}) for _ in range(2))
    for j in ix:
        r,s=one_row(u[j],v[j],e[j],M)
        a.update(r)
        b.update(s)
    job.step(1)
    with job.phase('integrate',total=2,unit='laws') as phase:
        pa=integrate(a,den,N)
        phase.step(1)
        pb=integrate(b,den,N)
        worst,t,q,ra,rb=decide(pa,pb)
        print('TEST',ref['key'],'cutoff',t,'probability',q,'error bounds',float(ra),float(rb),
              'both below 0.05',worst<F(1,20))
        cert=dict(key=ref['key'],n=N,m=M,clip=CUT,scale=SCALE,unit=UNIT,denom=den,
                  first=sorted(a.items()),second=sorted(b.items()),
                  threshold=t,choose_first=str(q),first_bound=str(ra),second_bound=str(rb),
                  separates=bool(worst<F(1,20)))
        Path('out/likelihood.json').write_text(json.dumps(cert,indent=1)+'\n')
        phase.step(2,upper=100*float(worst))


if __name__=='__main__':
    main(*map(Path,sys.argv[1:]))
