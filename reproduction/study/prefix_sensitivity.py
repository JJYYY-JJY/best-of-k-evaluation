"""Sensitivity of the prefix estimator to question weights and pair budgets.

Run from the project root with five directories in order: code, Weaver,
designs, fresh logits/curves, grouped policies. The output directory out/
must already exist. All sampling of candidates is with replacement.

Each configuration gets equal weight within its domain. A ratio is the
deeper mean MSE divided by the shallower mean MSE. Label changes are deeper
minus shallower, in individual labels. The exponential draws perturb the
question law and recompute the nonlinear prefix risk at that law. Their
quantiles describe sensitivity, not uncertainty over independent systems.
"""
import csv
import sys
from collections import defaultdict
from pathlib import Path

import numpy as np
from scipy.special import betainc, betaincc, softmax

import conditional
import hard
import nonuniform as nu
import pools
from logging_api import events
from verify_blocks import groups


SIZES = (8, 4, 16, 32)
CAPS = (150, 30, 75, 200, 300)
COUNTS = dict(choice=95, code=24, fresh=16)
REPS, SEED, TOL = 2000, 730251, 1e-14
METRICS = ('mse_2L', 'labels_2L', 'mse_3L', 'labels_3L')


def _divide(a, b):
    return np.divide(a, b, out=np.zeros_like(a), where=b > 0)


def prefix(z, n, h):
    """Batched rows (pi, r, delta, v, w, b2), using conditional.py's w.

    C(p) = E[min(Bin(n,p),h)]/n has derivative P(Bin(n-1,p)<h).
    Thus fits is a divided difference of C and filled is 1-C(r)/r.
    Integrate the derivative directly for nearly coincident endpoints.
    """
    pi, r, delta, v, w, b2 = z.T
    pi = np.clip(pi, 0., 1.)
    r = np.clip(r, 0., pi)
    delta = np.where(r > 0, delta, 0.)
    v = np.clip(v, 0., (n/600)**2*r)
    w = np.clip(w, 0., v)
    b2 = np.clip(b2, _divide(r*r, pi), r)
    if h >= n:
        var, labels = w - delta**2, 2*n*pi
    else:
        def capped(p):
            return p*betaincc(h, n-h, p) + (h/n)*betainc(h+1, n-h, p)

        cp, cr = capped(pi), capped(r)
        labels = 2*n*cp
        gap = pi-r
        fits = _divide(cp-cr, gap)
        close = gap < 1e-4
        if close.any():
            x, weights = conditional._priority_grid(n)
            p = r[close, None] + gap[close, None]*x
            fits[close] = betaincc(h, n-h, p) @ weights
        fits = np.clip(fits, 0., 1.)
        # Compute the overflow directly instead of subtracting nearly equal
        # capped and uncapped means. Excess is E[(1+Bin(n-1,r)-h)_+]/h.
        tail = betainc(h, n-h, r)
        filled = np.clip(_divide(r*tail - (h/n)*betainc(h+1, n-h, r), r), 0., 1.)
        excess = (n-1)*r
        if h > 1:
            excess = np.maximum(0., (excess*betainc(h-1, n-h, r)-(h-1)*tail)/h)
        raw = v-delta**2 + excess*(v-_divide(delta**2, r))
        avg_sq = (_divide(v, r)+(h-1)*_divide(delta, r)**2)/h
        var = raw - fits*(v-w) - filled*(r-b2)*avg_sq
    if (not np.isfinite(var+labels).all() or np.min(var) < -1e-11
            or np.max(labels) > 2*min(n, h)+1e-9):
        raise ArithmeticError("invalid prefix MSE or expected label count")
    return np.column_stack((np.maximum(0., var)/n, labels))


def compare(z, h):
    """One or many pairs of moment vectors. G=600L fixes n at 300 and 200."""
    z = z.reshape(-1, 2, 6)
    return np.column_stack([prefix(z[:, i], n, h) for i, n in enumerate((300, 200))])


def archive_moments(panel, L, d):
    _, rows = panel.moments(L, 2*L, d)
    b2 = hard.kernel(panel.H, L, 2*L, d)[panel.i, panel.w, 2]
    return np.column_stack((rows.T, np.bincount(panel.q, b2, minlength=panel.n)))


def categorical_moments(mass, labels, L, d):
    """Keep the question axis in nonuniform.moments, including tied logits."""
    z, counts, coeff, nodes, weights = nu._coeff(L, 2*L, d)
    lower = np.zeros_like(mass)
    lower[:, 1:] = mass[:, :-1].cumsum(axis=1)
    prob = counts*mass[..., None]**z*lower[..., None]**(d-z)
    pi, r, b2, m0, m1, t0, t1 = np.moveaxis(prob @ coeff, -1, 0)
    a, b = nu._lower_laws(mass, labels, L, 2*L, nodes, weights)
    opposite = labels[..., ::-1]
    signed = ((m0[..., None]*a + m1[..., None]*b)*opposite).sum(axis=1)
    squared = ((t0[..., None]*a + t1[..., None]*b)*opposite).sum(axis=(1, 2))
    c = L/d
    return np.column_stack((pi.sum(1), r.sum(1), c*(signed[:, 0]-signed[:, 1]),
                            c*c*signed.sum(1), c*c*squared, b2.sum(1)))


def moments(y, s, p=None):
    if p is None:
        panel = hard.Panel(y, s)
    else:
        mass, labels = nu._groups(y, s, p)
    result = {}
    for L in SIZES:
        z = np.stack([archive_moments(panel, L, d) if p is None else
                      categorical_moments(mass, labels, L, d)
                      for d in (2*L, 3*L)], axis=1)
        np.testing.assert_allclose(z[:, 0, 2], z[:, 1, 2], rtol=0, atol=3e-11)
        result[L] = z
    return result


def read(path):
    with path.open(newline='') as stream:
        return list(csv.DictReader(stream))


def fresh_panels(root):
    """The fixed logit tables share the original question order within panel."""
    by_panel = defaultdict(list)
    for row in read(root/'prospective_curves.csv'):
        by_panel[row['panel']].append(row)
    for panel, rows in by_panel.items():
        names = {r[k] for r in rows for k in ('generator', 'source')}
        data = {}
        for name in sorted(names):
            with np.load(root/f'{panel}_{name}.npz', allow_pickle=False) as f:
                data[name] = {k: f[k] for k in ('legal', 'y', 'logits', 'verifier')}
        base = next(iter(data.values()))
        y, legal = base['y'], base['legal']
        for x in data.values():
            np.testing.assert_array_equal(x['y'], y)
            np.testing.assert_array_equal(x['legal'], legal)
        fields = []
        errors = []
        for row in rows:
            gen, source, ranker = (row[k] for k in ('generator', 'source', 'ranker'))
            score = '/'.join((gen, source, ranker))
            p = softmax(np.where(legal, data[gen]['logits'], -np.inf), axis=1)
            s = data[source][ranker]
            if len(y) != int(row['obs']) or not np.all(p[legal] > 0):
                raise ValueError(f"invalid fresh row support in {panel} {score}")
            curves = {k: nu.curve(y, s, p, k) for k in (1, 4, 8, 16, 32, 64)}
            errors.extend(abs(a.mean()-float(row[f'A{k}'])) for k, a in curves.items())
            z = moments(y, s, p)
            for L in SIZES:
                np.testing.assert_allclose(z[L][:, 0, 2], curves[2*L]-curves[L],
                                           atol=3e-11, rtol=0)
            errors.append(abs(z[8][:, 0, 2].mean()-float(row['delta'])))
            fields.append((score, None, z))
        if not np.isfinite(errors).all() or max(errors) > 3e-11:
            raise ValueError(f"fresh curve mismatch in {panel}: {max(errors)}")
        print('CURVES', panel, 'checks', len(errors), 'max_abs', max(errors))
        yield 'fresh', panel, [f'{panel}_{i}' for i in range(len(y))], fields


def check_panel(collection, reference, errors):
    domain, panel, ids, fields = collection
    for score, _, z in fields:
        key = domain, panel, score
        row = reference.pop(key)
        target = np.array([float(row[f'prefix_{k}{d}']) for d in (16, 24)
                           for k in ('mse', 'labels')])
        actual = compare(z[8].mean(axis=0), 150)[0]
        err = abs(actual-target)
        if not np.isfinite(err).all() or err[::2].max() > 5e-15 or err[1::2].max() > 5e-10:
            raise ValueError(f"primary mismatch {key}: {actual} vs {target}")
        errors.append(err)
    print('CHECK', domain, panel, 'configs', len(fields), 'rows', len(ids),
          'unique', len(set(ids)))


def worse(x):
    return x[..., 2] > x[..., 0]+TOL


def stats(x, primary):
    """Aggregate over configurations first, separately for every draw."""
    mean = x.mean(axis=0)
    old, new = worse(primary), worse(x)
    return dict(zip(METRICS, np.moveaxis(mean, -1, 0))) | dict(
        ratio=mean[..., 2]/mean[..., 0], labels_change=mean[..., 3]-mean[..., 1],
        worse=new.sum(axis=0), new_worse=(new & ~old).sum(axis=0),
        lost_worse=(~new & old).sum(axis=0))


def sensitivity(collections, rng, cells, results, draws):
    # Reproduce verify_blocks' sorted keys, shared archive RNG, duplicate
    # weights and within-panel normalization. Fresh uses the next RNG draws.
    keys = sorted({key for _, _, ids, _ in collections for key in ids})
    index = {key: i for i, key in enumerate(keys)}
    weights = rng.exponential(size=(REPS, len(keys)))
    print('WEIGHTS', collections[0][0], 'seed', SEED, 'keys', len(keys), 'draws', REPS)
    scenarios, boot = defaultdict(list), defaultdict(list)
    for domain, panel, ids, fields in collections:
        lookup = np.array([index[key] for key in ids])
        ww = weights[:, lookup]
        ww = ww/ww.sum(axis=1, keepdims=True)
        restrictions = {}
        if domain == 'choice':
            restrictions['deduplicated'] = np.unique(lookup, return_index=True)[1]
        elif domain == 'code':
            restrictions['joint_complete'] = np.logical_and.reduce([f for _, f, _ in fields])
        for score, full, z in fields:
            if domain == 'code':
                restrictions['cell_complete'] = full
            # Weight the moments, not the risks of the individual questions.
            x = compare(ww @ z[8].reshape(len(ids), 12), 150)
            boot[domain].append(x)
            grid = [('all', L, a.mean(axis=0), len(ids), CAPS) for L, a in z.items()]
            for name, keep in restrictions.items():
                subset = z[8][keep]
                if not len(subset):
                    raise ValueError(f"empty {name} in {panel} {score}")
                grid.append((name, 8, subset.mean(axis=0), len(subset), (150,)))
            for name, L, agg, size, caps in grid:
                for h in caps:
                    point = compare(agg, h)[0]
                    scenarios[domain, name, L, h].append(point)
                    primary = name == 'all' and L == 8 and h == 150
                    cells.append(dict(domain=domain, panel=panel, score=score, sample=name,
                                      rows=size, L=L, K=2*L, G=600*L, h=h, delta=agg[0, 2])
                                 | dict(zip(METRICS, point))
                                 | dict(labels_change=point[3]-point[1], worse=int(worse(point)),
                                        exp_worse_share=worse(x).mean() if primary else ''))

    for (domain, sample, L, h), values in scenarios.items():
        if len(values) != COUNTS[domain]:
            raise ValueError(f"unexpected configuration count for {domain} {sample}")
        primary = np.array(scenarios[domain, 'all', 8, 150])
        head = dict(domain=domain, cells=len(values), sample=sample, L=L, K=2*L, G=600*L, h=h)
        summary = head | dict(stat='point') | stats(np.array(values), primary)
        results.append(summary)
        print('SENSITIVITY', ' '.join(f'{k}={v}' for k, v in summary.items()))
        if (sample, L, h) != ('all', 8, 150):
            continue
        print('PRIMARY_COST', domain, 'prefix_labels16', summary['labels_2L'],
              'prefix_labels24', summary['labels_3L'], 'change', summary['labels_change'])
        samples = stats(np.array(boot[domain]), primary[:, None, :])
        for i in range(REPS):
            draws.append(dict(domain=domain, draw=i+1) | {k: v[i] for k, v in samples.items()})
        for label, q in [('q025', .025), ('q50', .5), ('q975', .975)]:
            # Marginal quantiles, including quantiles of the draw-wise ratios.
            row = head | dict(stat='exp_'+label) | {k: np.quantile(v, q) for k, v in samples.items()}
            results.append(row)
            print('REWEIGHT', ' '.join(f'{k}={v}' for k, v in row.items()))
        print('REWEIGHT_FREQUENCY', domain, 'domain_worse', np.mean(samples['ratio'] > 1),
              'any_cell_worse', np.mean(samples['worse'] > 0),
              'any_change', np.mean(samples['new_worse']+samples['lost_worse'] > 0))


def main(code, weaver, designs, fresh, grouped):
    job = events.progress(phase='archive', total=8, unit='panels', interval=0)
    source = read(grouped/'policies.csv')
    ref = {(r['domain'], r['panel'], r['score']): r for r in source}
    if len(ref) != len(source) or len(ref) != sum(COUNTS.values()):
        raise ValueError('expected 135 unique primary policies')
    panels, common, _ = pools.inputs(weaver, designs)
    archives, errors = [], []
    for i, (domain, panel, ids, fields) in enumerate(groups(code, weaver, panels, common), 1):
        entry = domain, panel, ids, [(s, full, moments(y, a)) for s, y, a, full in fields]
        check_panel(entry, ref, errors)
        archives.append(entry)
        job.step(i, checked=len(errors))
    if len(archives) != 8 or len(errors) != 119:
        raise ValueError('incomplete archive panels')
    with job.phase('summary', total=1, unit='report') as stage:
        categorical = list(fresh_panels(fresh))
        for entry in categorical:
            check_panel(entry, ref, errors)
        if ref:
            raise ValueError(f"unmatched policies: {list(ref)}")
        err = np.array(errors)
        print('RECONCILED', len(errors), 'max_mse_abs', err[:, ::2].max(),
              'max_labels_abs', err[:, 1::2].max())
        rng = np.random.default_rng(SEED)
        cells, results, draws = [], [], []
        for collections in (archives, categorical):
            sensitivity(collections, rng, cells, results, draws)
        for suffix, rows in [('cells', cells), ('summary', results), ('draws', draws)]:
            path = Path('out')/f'prefix_sensitivity_{suffix}.csv'
            pools.write_csv(path, rows)
            print('WROTE', path, len(rows))
        for row in results:
            if row['L'] == 8 and row['h'] == 150 and row['stat'] == 'point':
                stage.row('stability', **{k:row[k] for k in
                          ('domain','sample','cells','worse','ratio','labels_change')})
        stage.step(1, checked=len(errors))


if __name__ == '__main__':
    main(*map(Path, sys.argv[1:]))
