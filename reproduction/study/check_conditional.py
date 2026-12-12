"""Exact, synthetic check of split, prefix and grouped audits for L=2, K=4.

Run with Python 3.9+ (stdlib only). With study/ on the import path, add
--compare to also check conditional.row, conditional.from_moments and
grouped.blocked. No datasets, randomness, progress hooks or file output.
run(compare=False) returns (summary, rows); only returned display values
and optional comparisons use floating point.
"""
from collections import Counter
from fractions import Fraction as F
from itertools import combinations, product
from math import comb, prod

# One question, four equiprobable candidates. Middle-score labels disagree.
SCORE = (0, 1, 1, 2)
LABEL = (1, 0, 1, 1)
IDS = range(4)
ZERO = F(0)


def check(ok, what):
    if not ok:
        raise ArithmeticError(what)


def matchings(slots):
    """All unordered partitions of slate ranks into unordered pairs."""
    if not slots:
        yield ()
    else:
        for j in range(1, len(slots)):
            for rest in matchings(slots[1:j] + slots[j+1:]):
                yield ((slots[0], slots[j]),) + rest


def accuracy(k):
    # Draw index breaks ties. IID exchangeability gives the same distribution
    # as independently randomizing priorities before sorting by score.
    return F(sum(LABEL[max(draw, key=SCORE.__getitem__)]
                 for draw in product(IDS, repeat=k)), 4**k)


def by_category(d):
    # Separate calculation with no ranks or partitions. Given z copies of
    # the maximum, a middle maximum disagrees with a lower winner half
    # the time, always negatively. For a high maximum the lower winner
    # disagrees positively iff middle wins (probability 1-3**(-k)) and
    # its label is zero. The low maximum cannot activate.
    ans = Counter()
    C = F(2, d)
    for low, own, direction, D2, D4 in ((1, 2, -1, F(1, 2), F(1, 2)),
                                        (3, 1, 1, F(4, 9), F(40, 81))):
        for z in range(1, d+1):
            mass = F(comb(d, z)*own**z*low**(d-z), 4**d)
            a, e = (F(comb(d-z, k), comb(d, k)) for k in (2, 4))
            b = (a-e)/C
            change = a*D2 - e*D4
            for key, val in dict(pi=int(b > 0), r=b, u=b*b,
                                 delta=direction*change, v=C*change,
                                 w=C*b*change).items():
                ans[key] += mass*val
    return ans


def slates(d):
    # In every partition take the lowest and highest of its block winners.
    # The lower rank is the smallest second index of any pair.
    ranks = [min(j for _, j in parts) for parts in matchings(tuple(range(d)))]
    M, C = len(ranks), F(2, d)
    law = Counter()
    active = eligible = active2 = signed = mismatch = joint = 0
    for draw in product(IDS, repeat=d):
        order = sorted(draw, key=SCORE.__getitem__)
        top = order[-1]
        diffs = [LABEL[top]-LABEL[order[j]] for j in ranks
                 if SCORE[order[j]] < SCORE[top]]
        count = len(diffs)
        lower = sum(SCORE[i] < SCORE[top] for i in draw)
        b = F(count, M)
        check(C*b == F(comb(lower, 2), comb(d, 2)) -
              F(comb(lower, 4), comb(d, 4)), "retention given maximum ties")
        # Raw event counts. Squared b uses two independently drawn partitions
        # on the SAME slate. One must disagree, the other need only activate.
        eligible += count > 0
        active += count
        active2 += count**2
        signed += sum(diffs)
        changes = sum(abs(z) for z in diffs)
        mismatch += changes
        joint += changes * count
        if count:
            for change, freq in Counter(diffs).items():
                law[b, C*change] += F(freq, count)
        else:
            law[ZERO, ZERO] += 1
    N = 4**d
    atoms = [(F(freq, N), b, x) for (b, x), freq in law.items()]
    m = dict(pi=F(eligible, N), r=F(active, N*M), u=F(active2, N*M*M),
             delta=C*F(signed, N*M), v=C*C*F(mismatch, N*M),
             w=C*C*F(joint, N*M*M))
    observed = Counter()
    for prob, b, x in atoms:
        for key, value in dict(pi=int(b > 0), r=b, u=b*b, delta=b*x,
                               v=b*x*x, w=b*b*x*x).items():
            observed[key] += prob*value
    check(m == observed == by_category(d) and sum(p for p, _, _ in atoms) == 1,
          "slate moments")
    check(m["delta"] == accuracy(4)-accuracy(2) == F(3, 32), "winner contrast")
    check({x for _, _, x in atoms} == {-C, ZERO, C} and
          len({b for _, b, _ in atoms}) >= 3, "degenerate toy law")
    return atoms, m, M


def enumerate_designs(atoms, n, h, delta):
    # Ordered IID tuples already integrate uniform processing order. Coins
    # are generated even beyond stopping, then marginalized by revealed path.
    totals = Counter()
    visits = Counter()

    def add(method, prob, unscaled, pairs):
        estimate = unscaled/n
        check(0 <= pairs <= h, "label budget")
        totals[method, "mass"] += prob
        totals[method, "mean"] += prob*estimate
        totals[method, "mse"] += prob*(estimate-delta)**2
        totals[method, "labels"] += prob*(2*pairs)

    for draw in product(atoms, repeat=n):
        pr, b, x = zip(*draw)
        mass = prod(pr)
        ids = tuple(i for i in range(n) if b[i])
        coins = [[(0, 1-b[i]), (1, b[i])] if b[i] < 1 else [(1, F(1))]
                 for i in ids]
        paths = {}
        for outcome in product(*coins):
            hits = tuple(hit for hit, _ in outcome)
            weight = mass * prod(prob for _, prob in outcome)
            active = [i for i, hit in zip(ids, hits) if hit]
            k = min(h, len(active))
            # Enumerate uniform split choices, independently of first-h order.
            scale = F(len(active), k) if k else ZERO
            for take in combinations(active, k):
                add("split", weight / comb(len(active), k),
                    scale * sum(x[i] for i in take), k)
                visits["split_choices"] += 1
            # First-h version of split for the conditional expectation check.
            first = scale * sum(x[i] for i in active[:k])
            j = 0
            while sum(hits[:j]) < h and sum(hits[:j])+len(ids)-j > h:
                j += 1
            key = hits[:j]
            prob, weighted = paths.get(key, (ZERO, ZERO))
            paths[key] = prob+weight, weighted+weight*first
            visits["coin_paths"] += 1

        for revealed, (prob, weighted) in paths.items():
            chosen = [i for i, hit in zip(ids, revealed) if hit]
            suffix = ids[len(revealed):]
            total = sum((x[i] for i in chosen), ZERO)
            if len(chosen) == h:
                branch = "filled"
                total *= 1 + sum((b[i] for i in suffix), ZERO)/h
                pairs = h
            else:
                branch = "fits"
                total += sum(b[i]*x[i] for i in suffix)
                pairs = len(chosen)+len(suffix)
            check(total*prob == weighted, "prefix differs from conditional split")
            check(pairs == min(h, len(ids)), "prefix label count")
            add("prefix", prob, total, pairs)
            visits["prefix_paths"] += 1
            visits[branch] += prob*len(suffix)
            if revealed and suffix:
                visits[branch+"_after_reveal"] += prob

        # Round-robin assignment gives balanced groups independent of scores.
        choices = []
        for j in range(min(n, h)):
            group = range(j, n, h)
            s = sum((b[i] for i in group), ZERO)
            if s:
                choices.append([(b[i]/s, s*x[i]) for i in group if b[i]])
        for selected in product(*choices):
            add("grouped", mass*prod(p for p, _ in selected),
                sum((v for _, v in selected), ZERO), len(choices))
            visits["group_choices"] += 1
    results = {}
    for name in ("split", "prefix", "grouped"):
        check(totals[name, "mass"] == 1 and totals[name, "mean"] == delta,
              f"{name} normalization or mean")
        for key in ("mse", "labels"):
            results[name+"_"+key] = totals[name, key]
    if h < n:
        for event in ("fits_after_reveal", "filled_after_reveal"):
            check(visits[event] > 0, event)
    return results, visits


def formulas(m, n, h):
    pi, r, u, v, w, delta = (m[k] for k in ("pi", "r", "u", "v", "w", "delta"))

    def cap(p):
        return sum(min(i, h)*comb(n, i)*p**i*(1-p)**(n-i) for i in range(n+1))

    B = sum(max(F(1), F(i+1, h))*comb(n-1, i)*r**i*(1-r)**(n-1-i)
            for i in range(n))
    split = (B*(v-delta**2/r) + delta**2/r - delta**2)/n
    # The derivative of E[min(Bin(n,p),h)] is n*Pr(Bin(n-1,p)<h).
    # Use its integral, independently of the production quadrature.
    fits = (cap(pi)-cap(r))/(n*(pi-r))
    filled = 1-cap(r)/(n*r)
    avg2 = (v/r + (h-1)*(delta/r)**2)/h
    prefix = split - (fits*(v-w) + filled*(r-u)*avg2)/n
    sizes = [len(range(j, n, h)) for j in range(min(n, h))]
    grouped = (w-delta**2)/n + sum(k*(k-1) for k in sizes)*(r*v-delta**2)/n**2
    return dict(split_mse=split, split_labels=2*cap(r),
                prefix_mse=prefix, prefix_labels=2*cap(pi),
                grouped_mse=grouped, grouped_labels=2*sum(1-(1-pi)**k for k in sizes),
                fits=fits, filled=filled)


def compare_study(m, d, n, h, expected):
    # Optional: the panel API calls E[b^2 X^2] "u", and E[b^2] "b2".
    import conditional
    import grouped
    inputs = dict(d=d, c=2/d, pi=float(m["pi"]), r=float(m["r"]),
                  delta=float(m["delta"]), v=float(m["v"]),
                  b2=float(m["u"]), u=float(m["w"]))
    diffs = []
    for trial in (conditional.from_moments(inputs, n*d, h),
                  conditional.row([LABEL], [SCORE], 2, 4, d, n*d, h)):
        for name in (*m, "split_mse", "split_labels", "prefix_mse", "prefix_labels"):
            diffs.append(abs(float(trial[name.replace("split", "raw")])-float(expected[name])))
    block = grouped.blocked(n, h, *(float(m[k]) for k in ("pi", "r", "v", "w", "delta")))
    diffs.extend(abs(actual-float(expected[k])) for actual, k in
                 zip(block, ("grouped_mse", "grouped_labels")))
    check(all(e <= 5e-13 for e in diffs), f"production comparison d={d}, h={h}: {diffs}")
    return max(diffs)


def run(compare=False):
    """Return a JSON-friendly summary and one flat record per depth and cap."""
    n = 3
    summary = dict(cases=0, slates=0, rank_partitions=0, compare=bool(compare))
    rows = []
    for d in (4, 6):
        atoms, m, num = slates(d)
        summary["slates"] += 4**d
        summary["rank_partitions"] += 4**d*num
        for h in (1, 2, 4):
            exact, counts = enumerate_designs(atoms, n, h, m["delta"])
            exact.update({key: counts[key]/(n*m["pi"]) for key in ("fits", "filled")})
            check(exact == formulas(m, n, h), f"formula mismatch at d={d}, h={h}")
            record = dict(d=d, n=n, h=h, atoms=len(atoms))
            record.update({k: float(v) for k, v in {**m, **exact}.items()})
            for name in ("coin_paths", "prefix_paths", "split_choices", "group_choices"):
                record[name] = counts[name]
                summary[name] = summary.get(name, 0) + counts[name]
            if compare:
                record["max_error"] = compare_study(m, d, n, h, {**m, **exact})
                summary["max_error"] = max(record["max_error"], summary.get("max_error", 0.))
            rows.append(record)
            summary["cases"] += 1
    return summary, rows


if __name__ == "__main__":
    import json
    import sys
    if sys.argv[1:] not in ([], ["--compare"]):
        sys.exit("usage: python3 -B check_conditional.py [--compare]")
    print(json.dumps(dict(zip(("summary", "rows"), run(bool(sys.argv[1:])))), indent=2))
