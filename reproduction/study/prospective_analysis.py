"""Exact categorical target and pair risks on freshly recorded legal logits."""
import json
from pathlib import Path
import numpy as np
from scipy.special import softmax
import nonuniform as nu
import pools as pl
import frontier as ft
from controls import report, DEPTHS, FILTERS, summaries


def measures(y, s, p, rule):
    # A second calculation keeps every draw index, without aggregating ties.
    score_i = s[:, :, None]
    score_j = s[:, None, :]
    a = np.sum(p[:, None, :]*(score_j < score_i),axis=-1)
    t = np.sum(p[:, None, :]*(score_j == score_i),axis=-1)
    excess = a.max()-1
    if excess > 0:
        print('CDF_ROUNDOFF',excess, 'affected',int((a>1).sum()),'max p',p[a>1].max())
    assert excess < 1e-12 and (a+t).max() < 1+1e-12
    a = np.minimum(a,1.)
    q = np.divide(p,t,out=np.zeros_like(p),where=t>0)
    b = np.minimum(1.,a+t)
    acc = {}
    for k in [1,4,8,16,32,64]:
        simple = np.sum((b**k-a**k)*q*y,axis=1)
        z = nu.curve(y,s,p,k)
        assert np.max(np.abs(z-simple)) < 1e-11
        acc['A'+str(k)] = float(z.mean())
    # Knowing the score CDF of every option enables an unbiased single-label
    # solution. Ranking-only procedures do not get this extra information.
    x0, x1 = a**8, b**8
    win = (x1-x0)*q
    wt = x1+x0-1
    delta = acc['A16']-acc['A8']
    oracle = np.sum(win*(y-.5)*wt,axis=1).mean()
    assert abs(oracle-delta) < 2.e-12
    v = np.sum(win*wt**2,axis=1).mean()/4-delta**2
    # One randomly requested label in each of 500 logs of depth eight.
    coeffs = dict(signed=np.array(rule['C'])/rule['denom'], half=pl.subset(8,8)-pl.subset(8,4))
    W = ft.betacdf(8,b)-ft.betacdf(8,a)
    means = np.sum((y*q)[...,None]*W,axis=1).mean(axis=0)
    assert abs(means[-1]-acc['A8']) < 2.e-12
    acc['known_mse'] = v/500
    for name,c in coeffs.items():
        S = abs(c).sum()
        mu = c@(2*means-1)/S
        acc[name+'_vote'] = mu
        e = float(ft.err(500,mu*np.sign(delta)))
        acc[name+'_err'] = e
        acc[name+'_regret'] = abs(delta)*e
        acc[name+'_mse'] = (mu*S/2-delta)**2+(1-mu**2)*(S/2)**2/500
    return acc


def blocks(y, s, p):
    """Independent enumeration of two and three L-winner probabilities."""
    m,l = nu._groups(y,s,p)
    F = np.cumsum(m,axis=1)**8
    u = np.diff(F,axis=1,prepend=0)
    z = l[...,1]
    # Off-diagonal extreme pairs (low index i, high index j).
    I,J = np.triu_indices(p.shape[1],1)
    wd = u[:,I]*u[:,J]
    x = 2*F-u
    W = 3*wd*(x[:,J]-x[:,I])
    prob = z[:,J]+z[:,I]-2*z[:,I]*z[:,J]
    out = []
    for num,w in [(2,2*wd),(3,W)]:
        mean = lambda v: np.sum(v,axis=1).mean()
        out.append(dict(r=mean(w), v=mean(w*prob)/num**2, delta=mean(w*(z[:,J]-z[:,I]))/num))
    return out


def run(root, progress):
    nu.test_enumeration()
    config = json.loads(Path('study/prospective_sources.json').read_text())
    rule = json.loads(Path('study/primary_rule.json').read_text())
    assert (rule['m'],rule['L'],rule['K'],rule['n']) == (8,8,16,500)
    allrows = []
    curves = []
    errors = []
    for panel in config['datasets']:
        data = {k:np.load(root/(panel+'_'+k+'.npz'),allow_pickle=False) for k in config['models']}
        for gen,G in data.items():
            y = G['y']
            p = softmax(np.where(G['legal'],G['logits'],-np.inf),axis=1)
            assert np.all(p[G['legal']]>0)
            for source,S in data.items():
                assert np.array_equal(G['legal'],S['legal']) and np.array_equal(y,S['y'])
                for ranker in ['logits','verifier']:
                    s = S[ranker]
                    c = measures(y,s,p,rule)
                    delta = c['A16']-c['A8']
                    cell = dict(domain='fresh',panel=panel,generator=gen,source=source,ranker=ranker,
                                obs=len(y), relation='self' if gen == source else 'cross')
                    curves.append(cell | dict(delta=delta) | c)
                    out = []
                    for d,check in zip(DEPTHS,blocks(y,s,p)):
                        m = nu.moments(y,s,p,L=8,K=16,d=d)
                        errors.extend(abs(m[k]-check[k]) for k in ('r','v','delta'))
                        errors.append(abs(m['delta']-delta))
                        t = report(m)
                        allrows.append(cell | t)
                        out.append(t)
                    ratio = out[1]['raw_mse']/out[0]['raw_mse']
                    idx = len(curves)
                    print('FRESH',panel,gen,source,ranker,'A1,8,16,64',*[c['A'+str(k)] for k in [1,8,16,64]],
                          'delta',delta,'ratio',ratio,'eligibility',out[0]['r'],
                          'net_losses',out[0]['cost_loss'],out[1]['cost_loss'])
                    assert ratio <= 1+1e-9
                    progress.row('cells', setting=panel+' '+gen[6:]+' '+source[6:]+' '+ranker,
                                 change=delta*100, relative=ratio)
                    progress.step(idx, relative=ratio)
    print('DIRECT_CHECKS',len(errors),'max_abs',max(errors))
    assert len(curves)==16 and max(errors)<1e-11
    pl.write_csv(root/'prospective_curves.csv',curves)
    pl.write_csv(root/'prospective_estimators.csv',allrows)
    columns = [k for k in allrows[0] if k not in cell and k!='depth']
    agg = summaries(allrows,'fresh',root,columns)
    pl.write_csv(root/'prospective_summary.csv',agg)
    for how in ('self','cross','all'):
        a = [c for c in curves if c['relation']==how or how=='all']
        selected = lambda f: np.mean([f(c) for c in a])
        print('CDF',how,'n',len(a),'negative',sum(c['delta']<0 for c in a), 'min',min(c['delta'] for c in a),
              'max',max(c['delta'] for c in a),'signed_loss',selected(lambda c:c['signed_regret']),
              'known_rmse',selected(lambda c:np.sqrt(c['known_mse'])),
              'signed_rmse',selected(lambda c:np.sqrt(c['signed_mse'])))
