"""Compare the same multiplicative shrinkage across estimators.

Exploratory. These are deterministic transformations of the released risk
integrals, never used to select questions, models or weights in the original
procedures. A fit holds out a whole domain. The oracle uses the evaluation
domain and is diagnostic only. All fits put equal weight on configurations.
"""
import csv
from math import fsum, sqrt
from pathlib import Path
from statistics import fmean
import sys
from logging_api import events

COUNTS = {'choice':95,'code':24,'fresh':16}
METHODS = ('direct16','direct24','two_raw','adjusted','affine26','eight')
HEAD = ('domain','panel','score')
END = 1.e-14


def read(path):
    out = {}
    with path.open(newline='') as f:
        for row in csv.DictReader(f):
            k = tuple(row[t] for t in HEAD)
            assert k not in out
            out[k] = row
    return out


def save(name, rows):
    with (Path('out')/(name+'.csv')).open('w', newline='') as f:
        writer = csv.DictWriter(f, fieldnames=tuple(rows[0]))
        writer.writeheader()
        writer.writerows(rows)


def moments(mix, merge, transfer):
    rank = read(mix/'mixed_transfer.csv')
    blocks = read(merge/'merged.csv')
    top = read(transfer/'top.csv')
    assert rank.keys() == blocks.keys() == top.keys()
    assert {d:sum(k[0]==d for k in rank) for d in COUNTS} == COUNTS
    tables = {}
    for key, r in rank.items():
        w,z = blocks[key],top[key]
        delta = float(r['delta'])
        assert abs(delta-float(z['delta']))<1e-13
        assert abs(float(w['zero'])-delta**2)<1e-14
        for decision in ('always','common25','two'):
            pu = float(r[decision+'_up'])
            regret = max(0.,delta)-delta*pu
            assert -1e-12<=pu<=1+1e-12 and abs(regret-float(r[decision+'_regret']))<1e-13
        for m in METHODS:
            if m == 'adjusted':
                labels = float(z['labels'])
                mu, var = delta,float(z['unbiased'])
            else:
                labels = float(r[{'direct16':'ties16','direct24':'ties24'}.get(m,m)+'_labels'])
                bias = float(r[m+'_bias'])
                if m in ('direct16','direct24','two_raw'):
                    assert abs(bias)<1e-12
                    bias=0.
                mu = delta+bias
                var = float(w[m])-bias*bias
                if m in ('direct16','direct24'):
                    assert abs(var-float(r['ties'+m[-2:]+'_variance']))<1e-13
                if m in ('affine26','eight'):
                    assert abs(float(w[m])+float(w[m+'_saved'])-float(r[m+'_mse']))<1e-13
            n = {'two_raw':239,'adjusted':239}.get(m,0)
            factor=sqrt(n)/(1+sqrt(n)) if n else 1.
            ref={'adjusted':'shrunk','two_raw':'two'}.get(m,m)
            assert abs(var*factor**2+(factor*mu-delta)**2-float(z[ref]))<1e-13
            assert var>=-1e-14 and 0<=labels<=300+1e-9
            tables[key,m] = dict(delta=delta,mu=mu,var=max(0.,var),labels=labels,nominal=factor)
    return rank,tables


def fit(inputs):
    numerator=fsum(x['delta']*x['mu'] for x in inputs)
    denom=fsum(x['var']+x['mu']**2 for x in inputs)
    assert denom>0.
    a = min(1.,max(0.,numerator/denom))
    if 0<a<1:
        deriv=fsum(a*x['var']+x['mu']*(a*x['mu']-x['delta']) for x in inputs)
        assert abs(deriv)<1e-14
    return a


def risks(x,a):
    return (x['mu']*a-x['delta'])**2+x['var']*a*a


def restricted(m,gamma):
    # Upper bound on the MSE of multiplying an unbiased rule by a.
    n,c,extra={'direct16':(300,1/4,0.),'direct24':(200,1/9,0.),
               'two_raw':(239,1/9,0.),'adjusted':(239,1/9,.029026624)}[m]
    return min(sqrt(n)/(1+sqrt(n)),gamma**2/(c*(1+extra)/n+(1-1/n)*gamma**2))


def main(*args):
    job = events.progress(phase='join',total=135,unit='configurations',interval=0)
    rank, tables = moments(*args)
    job.step(len(rank))
    print('JOIN',len(rank),len(tables),'moments and regrets checked')
    rows, cells, decisions = [],[],[]
    with job.phase('compare',total=3,unit='domains') as carry:
        for index,(domain,n) in enumerate(COUNTS.items(),1):
            keys = [k for k in rank if k[0]==domain]
            train = [k for k in rank if k[0]!=domain]
            assert not set(keys)&set(train)
            summary = dict(domain=domain,cells=n)
            for decision in ('always','common25','two'):
                summary[decision] = 100*fmean(float(rank[k][decision+'_regret']) for k in keys)
            summary['two_better'] = sum(float(rank[k]['two_regret'])<float(rank[k]['common25_regret'])-END
                                        for k in keys)
            decisions.append(summary)
            print('REGRET pp',summary)
            grand=fmean(tables[k,'direct24']['delta'] for k in train)
            naive=fmean((grand-tables[k,'direct24']['delta'])**2 for k in keys)
            for m in METHODS:
                test = [tables[k,m] for k in keys]
                trained = fit([tables[k,m] for k in train])
                oracle = fit(test)
                scales = {f'mult{i:02d}': i/20 for i in range(21)}
                scales.update(nominal=test[0]['nominal'],cross=trained,oracle=oracle)
                if m in METHODS[:4]:
                    for g in (1,2,4):
                        scales['bound'+str(g)] = restricted(m,g/100)
                def mean(a):
                    return fmean(risks(x,a) for x in test)
                for setting,a in scales.items():
                    values = [risks(x,a) for x in test]
                    assert mean(a)>=mean(oracle)-1e-14
                    direct = [risks(tables[k,'direct24'],a) for k in keys]
                    wins = sum(v < x['delta']**2-END for v,x in zip(values,test))
                    beat = sum(v < u-END for v,u in zip(values,direct))
                    out = dict(domain=domain,method=m,setting=setting,scale=a,train_count=len(train),
                               cells=n,labels=fmean(x['labels'] for x in test) if a else 0.,
                               mse=1e5*mean(a),bias2=1e5*fmean((x['mu']*a-x['delta'])**2 for x in test),
                               variance=1e5*a*a*fmean(x['var'] for x in test),
                               beats_zero=wins,beats_same_scale_direct24=beat,
                               carry_mean=grand,carry_mse=1e5*naive)
                    assert abs(out['mse']-out['bias2']-out['variance'])<1e-11
                    rows.append(out)
                note = dict(domain=domain,method=m,half=1e5*mean(.5),cross=1e5*mean(trained),
                            nominal=1e5*mean(test[0]['nominal']),oracle=1e5*mean(oracle),factor=trained,
                            better=sum(risks(x,.5)<risks(tables[k,'direct24'],.5)-END for k,x in zip(keys,test)),
                            improved=sum(risks(x,.5)<x['delta']**2-END for x in test))
                if m in METHODS[:4]:
                    assert abs(mean(.5)-(mean(1.)+mean(0.))/4)<1e-14
                print('MSE',note)
                carry.row('shrinkage',**note)
                for k,x in zip(keys,test):
                    cells.append({**dict(zip(HEAD,k)), 'method':m, **x,'factor':trained,
                                  'mse_half':risks(x,.5),'mse_train':risks(x,trained),
                                  'mse_nominal':risks(x,x['nominal'])})
            carry.step(index,checked=sum(list(COUNTS.values())[:index]))
    save('shrinkage',rows)
    save('shrinkage_cells',cells)
    save('regret',decisions)


if __name__=='__main__':
    main(*map(Path,sys.argv[1:]))
