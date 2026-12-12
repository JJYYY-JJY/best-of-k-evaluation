"""Post hoc matched information, estimation and pilot controls. No search."""
from collections import Counter
from fractions import Fraction
from functools import lru_cache
from itertools import product
from math import comb, log10
from pathlib import Path
import csv
import json
import sys
import numpy as np
from scipy.special import softmax

import pools as pl
from logging_api import events
from verify_blocks import groups
from word_certificate import denominator, numerators
from word_search import rank_arrays

N, M, H = 500, 8, 100


def records(path):
    with path.open(newline='') as f:
        return list(csv.DictReader(f))


@lru_cache(maxsize=8192)
def chains(atoms, m):
    """Number of length-k agreeing sequences for each k=0,...,m.

    An atom is an (old score, new score, multiplicity) triple. Atoms are
    lexicographically sorted. Distinct occupied atoms must form a strict
    chain in both coordinates. Condition on the maximal occupied atom and
    choose the slots filled with its IDs. All calculations are integers.
    """
    ends = {}
    total = [1]+[0]*m
    for x,y,w in atoms:
        prior = [1]+[0]*m
        for (a,b), hist in ends.items():
            if a < x and b < y:
                for j in range(1,m):
                    prior[j] += hist[j]
        counts = [0]
        for j in range(1,m+1):
            v = sum(comb(j,k)*w**(j-k)*prior[k] for k in range(j))
            counts.append(v)
            total[j] += v
        ends[x,y] = counts
    return total


def concordant(a,b,m):
    """Skip untouched levels outside the changed interval."""
    assert len(a)==len(b) and sorted(a)==sorted(b)
    edited = [x for x,y in zip(a,b) if x!=y]
    if not edited:
        return len(a)**m
    lo,hi = min(edited),max(edited)
    active = Counter((x-lo,y-lo) for x,y in zip(a,b) if lo<=x<=hi)
    other = len(a)-sum(active.values())
    atoms = tuple((int(x),int(y),int(v)) for (x,y),v in sorted(active.items()))
    ways = chains(atoms,m)
    return sum(comb(m,k)*other**(m-k)*ways[k] for k in range(m+1))


def test_chains():
    from itertools import permutations
    count=0
    for a in [(0,0,1,1),(1,1,1,2,3),(1,2,3,4),(0,0,0)]:
        for b in sorted(set(permutations(a))):
            for m in range(1,5):
                brute = sum(all((a[i]<=a[j])==(b[i]<=b[j]) for i in row for j in row)
                            for row in product(range(len(a)),repeat=m))
                assert concordant(a,b,m) == brute
                count += 1
    return count


def exposure(original, plan, total, risk, gap):
    """Use the actual deterministic disjoint swaps, with stable tied order."""
    fixed = order = total*H**M
    changed = 0
    for r, moves in plan:
        assert len(set(moves))==len(moves) and len(moves)%2==0
        old = original[r].tolist()
        new = list(old)
        for a,b in zip(moves[::2],moves[1::2]):
            new[a],new[b] = new[b],new[a]
        nc = sum(x!=y for x,y in zip(old,new))
        changed += nc
        fixed += (H-nc)**M-H**M
        order += concordant(old,new,M)-H**M
    den=total*H**M
    assert 0 < fixed <= order <= den and risk >= 0.4-1.e-14
    out=dict(changed_ids=changed,den=den)
    for k,a in [('fixed',fixed),('order_ub',order)]:
        exact=Fraction(a**N,2*den**N)
        out[k+'_num']=a
        out[k]=float(exact)
        out[k+'_log10']=N*log10(a/den)-log10(2)
        out[k+'_le05']=int(exact<=Fraction(1,20))
        out[k+'_lt40']=int(exact<Fraction(2,5))
    if gap>0:
        assert out['fixed_log10'] <= -log10(2)-N*gap*log10(np.e)/9 + 1.e-10
    return out


def value(y,ends,k):
    return Fraction(sum(numerators(y,ends,k)),len(y)*denominator(k))


def reconstruct(u,plan):
    result=u.copy()
    assert len(set(r for r,_ in plan))==len(plan)
    for r,moves in plan:
        assert 0<=r<len(u) and all(0<=t<H for t in moves)
        for i,j in zip(moves[::2],moves[1::2]):
            result[r,i]=u[r,j]
            result[r,j]=u[r,i]
    assert np.array_equal(result.sum(1),u.sum(1))
    return result


def check(y,s,tag,meta,obs,frozen):
    u,ends=rank_arrays(y,s)
    plan=frozen['plan']
    v=reconstruct(u,plan)
    base,alt=[value(a,ends,64)-value(a,ends,8) for a in (u,v)]
    risk=Fraction(frozen['bounds']['risk'])
    assert risk>=Fraction(2,5)
    assert base == Fraction(frozen['bounds']['initial']) and alt == Fraction(frozen['bounds']['alternate'])
    assert obs['key']==meta['key'] and len(plan)==int(obs['changed'])
    rev=int(base*alt<0)
    robust=int(rev and min(abs(base),abs(alt))>=Fraction(1,200))
    assert [rev,robust]==[int(obs[k]) for k in ('reversal','robust')]
    data=dict(tag, exact=int(meta['exact']),exact_robust=int(meta['exact_robust']),
              search=int(meta['finite']),search_robust=int(meta['robust']),
              pooled=max(rev,int(meta['finite'])),pooled_robust=max(robust,int(meta['robust'])),
              named=rev,named_robust=robust,word_lb=float(risk),initial=float(base),
              alternative=float(alt),gap=float(abs(alt-base)))
    lev=np.cumsum(ends,axis=1)-ends
    data.update(exposure(lev,plan,len(u),float(risk),data['gap']))
    return data


def summarize(rows):
    summary=[]
    for domain in ('choice','code'):
        selected=[r for r in rows if r['domain']==domain]
        z=dict(domain=domain,n=len(selected))
        z.update({k:sum(r[k] for r in selected) for k in
                  ['exact','exact_robust','search','search_robust','pooled','pooled_robust',
                   'named','named_robust']})
        print('UNION',z)
        for k in ('named','named_robust'):
            subset=[r for r in selected if r[k]]
            x={}
            for metric in ('word_lb','gap','fixed','order_ub','fixed_log10','order_ub_log10'):
                vals=[r[metric] for r in subset]
                for name,f in [('min',min),('median',np.median),('max',max)]:
                    x[metric+'_'+name]=float(f(vals)) if vals else None
            for metric in ('fixed','order_ub'):
                for q in ['_le05','_lt40']:
                    x[metric+q]=sum(r[metric+q] for r in subset)
            print('MATCHED',domain,k,len(subset),x)
            z.update({k+'_'+a:b for a,b in x.items()})
        summary.append(z)
    pl.write_csv(Path('out/matched_summary.csv'),summary)

def learn(x,t):
    """Solve the convex piecewise quadratic using its KKT conditions."""
    A=(1-1/N)*x.T@x/len(x)
    b=x.T@t/len(x)
    assert np.linalg.eigvalsh(A)[0]>0
    for nvars in range(1,M+1):
        from itertools import combinations
        for support in combinations(range(M),nvars):
            for signs in product((-1,1),repeat=nvars):
                y=np.zeros(M)
                p=list(support)
                A_s=A[np.ix_(p,p)]+np.outer(signs,signs)/(4*N)
                y[p]=np.linalg.solve(A_s,b[p])
                if np.min(y[p]*signs)<=0:
                    continue
                h=abs(y).sum()/(4*N)
                subgrad=A@y-b
                subgrad[p]+=h*np.array(signs)
                if np.max(abs(subgrad))<=h+1.e-13 and np.max(abs(subgrad[p]))<1.e-13:
                    return y
    raise ArithmeticError('No optimal sign pattern found')


def prediction(x,t,c):
    mean=x@c
    var=(abs(c).sum()**2/4-mean**2)/N
    assert np.min(var)>=-1.e-13
    return (t-mean)**2+var


def fresh(curves,root,trained):
    rows=[]
    for cell in curves:
        panel=cell['panel']
        with np.load(root/(panel+'_'+cell['generator']+'.npz'),allow_pickle=False) as f:
            y=f['y']
            p=softmax(np.where(f['legal'],f['logits'],-np.inf),axis=1)
        with np.load(root/(panel+'_'+cell['source']+'.npz'),allow_pickle=False) as f:
            s=f[cell['ranker']]
        a=(p[:,None,:]*(s[:,None,:]<s[:,:,None])).sum(axis=2)
        mass=(p[:,None,:]*(s[:,None,:]==s[:,:,None])).sum(axis=2)
        b=np.clip(a+mass,0.,1.)
        a=np.clip(a,0.,1.)
        z=np.divide(p,mass,out=np.zeros_like(p),where=mass>0)
        W=pl.betacdf(8,b)-pl.betacdf(8,a)
        x=((z*(y-.5))[:,:,None]*W).sum(axis=1).mean(axis=0)
        delta=float(cell['delta'])
        assert abs(x[-1]+.5-float(cell['A8']))<2.e-12
        half=pl.subset(8,8)-pl.subset(8,4)
        assert abs(prediction(x,delta,half)-float(cell['half_mse']))<1.e-12
        code={k:cell[k] for k in ['panel','generator','source','ranker']}
        rows.append(dict(code,delta=delta,zero=delta**2,trained=float(prediction(x,delta,trained)),
                         half=float(cell['half_mse']),signed=float(cell['signed_mse']),
                         known=float(cell['known_mse'])))
    pl.write_csv(Path('out/fresh_matched.csv'),rows)
    report={}
    for k in ('zero','trained','half','signed','known'):
        v=np.array([r[k] for r in rows])
        report[k+'_rmse']=float(np.sqrt(v).mean())
        report[k+'_mse']=float(v.mean())
        report[k+'_better_zero']=int(np.sum(v<np.array([r['zero'] for r in rows])))
    assert len(rows)==16
    print('ESTIMATION',report)
    pl.write_csv(Path('out/estimation.csv'),[report])
    return report


def pilots(root):
    data=records(root/'policies.csv')
    summary=[]
    for domain,size in [('choice',95),('code',24),('fresh',16)]:
        sel=[r for r in data if r['domain']==domain]
        assert len(sel)==size
        mean=lambda k:float(np.mean([float(r[k]) for r in sel]))
        opt=mean('oracle_mse')
        raw24=mean('raw_mse24')
        pre16=mean('prefix_mse16')
        pre24=mean('prefix_mse24')
        z=dict(domain=domain,cells=size,oracle=opt,depth16=pre16/opt,depth24=pre24/opt,
               split24_over_prefix16=raw24/pre16,pilot=mean('pilot_mse')/opt,p24=mean('p24'))
        print('PILOT',z)
        summary.append(z)
    pl.write_csv(Path('out/pilot_comparison.csv'),summary)


def main(code,pool,designs,word,ident,logits,group):
    job=events.progress(phase='checks',total=2,unit='suites',interval=0)
    n=test_chains()
    print('CHAINS',n,'tests of exact counts against enumeration')
    job.step(1)
    import check_conditional
    summary,rows=check_conditional.run(compare=True)
    print('CONDITIONAL',summary)
    pl.write_csv(Path('out/conditional_validation.csv'),rows)
    job.step(2)
    panels,common,_=pl.inputs(pool,designs)
    prior=records(word/'word_cells.csv')
    known=[r for r in records(ident/'observed_cells.csv') if r['nlogs']==str(N)]
    assert len(prior)==len(known)==119
    matched=[]
    x,t=[],[]
    with job.phase('matched',total=119,unit='configurations') as stage:
        for kind,panel,_,info in groups(code,pool,panels,common):
            for scorer,y,s,_ in info:
                i=len(matched)
                meta,obs=prior[i],known[i]
                assert all([r['domain'],r['panel'],r['scorer']]==[kind,panel,scorer] for r in [meta,obs])
                tag={k:meta[k] for k in ['domain','panel','scorer','key']}
                frozen=json.loads((ident/'deterministic'/(meta['key']+'.json')).read_bytes())[str(N)]
                matched.append(check(y,s,tag,meta,obs,frozen))
                profile=pl.by_rank(y,s).mean(axis=0)
                x.append(pl.means(profile,8)-.5)
                t.append(profile@(pl.curve_weights(H,16)-pl.curve_weights(H,8)))
                stage.step(i+1)
    assert len(matched)==119
    pl.write_csv(Path('out/matched.csv'),matched)
    with job.phase('report',total=3,unit='analyses') as stage:
        summarize(matched)
        for domain in ('choice','code'):
            z=[r for r in matched if r['domain']==domain]
            stage.row('union',domain=domain,pooled=sum(r['pooled'] for r in z),
                      named=sum(r['named'] for r in z),detectable=sum(r['named']*r['fixed_le05'] for r in z))
        stage.step(1)
        x,t=np.array(x),np.array(t)
        trained=learn(x,t)
        prior_err=prediction(x,t,trained)
        print('TRAINED',trained.tolist(),'train_mse',prior_err.mean(),'zero_mse',(t*t).mean())
        assert prior_err.mean() <= (t*t).mean()
        pl.write_csv(Path('out/learned_rule.csv'),[dict(rank=j+1,c=float(c)) for j,c in enumerate(trained)])
        report=fresh(records(logits/'prospective_curves.csv'),logits,trained)
        stage.step(2,estimate=100*report['trained_rmse'])
        pilots(group)
        stage.step(3)


if __name__=='__main__':
    main(*map(Path,sys.argv[1:]))
