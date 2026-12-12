"""One-ID contrast moves on 100-position empirical rows. Only NumPy is needed.

menu(labels, scores, sign) returns (gain, candidate_id, destination) of shape
(Q, 100), with columns indexed by the EXACT number of changed comparisons
against the other 99 IDs. A change between a tie and a strict order counts.
Each row is unweighted. Positive gain = sign * (old - new) for A64 - A8.

Candidate IDs index the original unsorted row. Destination codes use the
ORIGINAL distinct score levels in ascending order: 2*j for level j, 2*j+1
for the gap above j, and -1 for below all levels. Use candidate_id == -1
to detect absent improvements. Gap codes describe order, so no floating
midpoint between adjacent representable scores needs to exist.

Method. Let W(k)=(k/100)^64-(k/100)^8. A score group occupying sorted slots
[a,b) contributes sum(labels)*mu(a,b), mu=(W(b)-W(a))/(b-a). Subtract the
moved ID's label from every label. This leaves the contrast unchanged since
W(100)=W(0), and makes the moved ID's own contribution zero. Thus each old
group's signed label sum stays fixed, even at departure and arrival. Only
its slot interval changes. For fixed direction and moved label, prefix sums
give the total gain across strictly crossed groups in constant time.

The endpoint groups at sorted slots l and r account for r-l changed pairs:
the old ties broken, any crossed IDs, and every ID in the destination group
(whether crossed or newly tied). For each r-l, test both directions and
labels in parallel. Time O(Q*H^2), working space O(batch*H) plus fixed tables.
Use integer arithmetic until the table of group-weight differences. All
subsequent arithmetic is float64 for search, not a certificate.
"""
import numpy as np

_H = 100
_BATCH = 512


def _tables():
    # Each quotient is integral by divisibility of differences of powers.
    h = _H
    den = h**64
    w = [i**64 - i**8 * h**56 for i in range(h + 1)]
    mu = [[0] * (h + 1) for _ in range(h + 1)]
    for a in range(h):
        for b in range(a + 1, h + 1):
            mu[a][b] = (w[b] - w[a]) // (b - a)
    # [direction, operation, start, end]; operations are departure,
    # fully crossed group and arrival into existing tie, respectively.
    table = np.zeros((2, 3, h + 1, h + 1), dtype=np.float64)
    for a in range(h):
        for b in range(a + 1, h + 1):
            x = mu[a][b]
            table[0, 0, a, b] = (x - mu[a][b - 1]) / den
            table[1, 0, a, b] = (x - mu[a + 1][b]) / den
            if a:
                table[0, 1, a, b] = (x - mu[a - 1][b - 1]) / den
                table[0, 2, a, b] = (x - mu[a - 1][b]) / den
            if b < h:
                table[1, 1, a, b] = (x - mu[a + 1][b + 1]) / den
                table[1, 2, a, b] = (x - mu[a][b + 1]) / den
    table.flags.writeable = False
    return table


_DIFF = _tables()


def _batch(y, scores, sign, gain, choice, destination):
    n, h = y.shape
    order = np.argsort(scores, axis=1, kind="stable")
    s = np.take_along_axis(scores, order, axis=1)
    lab = np.take_along_axis(y, order, axis=1)
    boundary = np.ones((n, h + 1), dtype=bool)
    boundary[:, 1:h] = s[:, 1:] != s[:, :-1]
    row, lo = np.nonzero(boundary[:, :-1])
    hi = np.nonzero(boundary[:, 1:])[1] + 1
    size = hi - lo
    group = np.cumsum(boundary[:, :-1], axis=1, dtype=np.int16)[row, lo] - 1
    first = row * h + lo
    positives = np.add.reduceat(lab.ravel(), first, dtype=np.int64)

    # State d = 2*direction + moved label. Left entries live only at
    # original group starts and right entries only at original group ends.
    left = np.full((n, 4, h), -np.inf)
    right = np.full_like(left, -np.inf)
    ids = np.full(left.shape, -1, dtype=np.int16)
    dest = np.full_like(ids, -1)
    split = np.empty((len(row), 4), dtype=np.float64)
    prefix = np.zeros((n, h + 1), dtype=np.float64)
    for bit in (0, 1):
        # Any ID of this label in the group gives the same gain and cost.
        who = np.minimum.reduceat(np.where(lab == bit, order, h).ravel(), first)
        available = who != h
        factor = sign * (positives - bit * size)
        for down in (0, 1):
            d = 2 * down + bit
            depart = factor * _DIFF[down, 0, lo, hi]
            cross = factor * _DIFF[down, 1, lo, hi]
            join = factor * _DIFF[down, 2, lo, hi]
            prefix.fill(0.)
            prefix[row, hi] = cross
            np.cumsum(prefix, axis=1, out=prefix)

            # Up: add prefix through target minus prefix through source.
            # Down: prefix before source minus prefix before target.
            # Replacing the final crossing by a tie is a local correction.
            if down:
                src, tgt = right, left
                src_at, tgt_at = hi - 1, lo
                potential = -prefix[row, lo]
            else:
                src, tgt = left, right
                src_at, tgt_at = lo, hi - 1
                potential = prefix[row, hi]
            src[row, d, src_at] = np.where(available, depart - potential, -np.inf)
            tgt[row, d, tgt_at] = potential + np.maximum(join - cross, 0.)
            ids[row, d, src_at] = np.where(available, who, -1)
            dest[row, d, tgt_at] = 2 * group + np.where(join > cross, 0, 1 - 2 * down)
            # Within one old group the only legal improvement is splitting
            # off the ID into the immediately adjacent gap on either side.
            split[:, d] = np.where(available, depart, -np.inf)

    multi = np.flatnonzero(size > 1)
    group_at_start = np.empty((n, h), dtype=np.int16)
    group_at_start[row, lo] = group
    length_at_start = np.empty((n, h), dtype=np.int16)
    length_at_start[row, lo] = size
    batch_rows = np.arange(n)
    for b in range(1, h):
        span = h - b
        values = left[:, :, :span] + right[:, :, b:]
        same = multi[size[multi] == b + 1]
        if same.size:
            values[row[same], :, lo[same]] = split[same]
        flat = values.reshape(n, 4 * span)
        best = flat.argmax(axis=1)
        value = flat[batch_rows, best]
        ok = value > 0.
        if not ok.any():
            continue
        i = batch_rows[ok]
        d, start = np.divmod(best[ok], span)
        down = d // 2
        src_at = start + b * down
        tgt_at = start + b * (1 - down)
        code = dest[i, d, tgt_at]
        if same.size:
            # Multiple groups of the same size can occur in one row;
            # use the actual winning position, not the last such group.
            single = length_at_start[i, start] == b + 1
            code[single] = (2 * group_at_start[i[single], start[single]]
                            + 1 - 2 * down[single])
        gain[i, b] = value[ok]
        choice[i, b] = ids[i, d, src_at]
        destination[i, b] = code


def menu(labels, scores, sign):
    """Return float64 gains and int16 IDs and destinations, each (Q, 100).

    sign=+1 searches for decreases of A64-A8; sign=-1 for increases.
    Gains are clipped below at zero. Where no improvement exists, both
    integer entries are -1, including at cost zero.
    """
    y = np.asarray(labels)
    s = np.asarray(scores)
    if y.ndim != 2 or y.shape[1] != _H or s.shape != y.shape:
        raise ValueError("labels and scores must have identical shape (Q, 100)")
    if s.dtype.kind not in "biuf" or not np.isfinite(s).all():
        raise ValueError("scores must be finite real numeric values")
    if y.dtype.kind not in "biuf" or not ((y == 0) | (y == 1)).all():
        raise ValueError("labels must be binary")
    if not np.isscalar(sign) or sign not in (-1, 1):
        raise ValueError("sign must be +1 or -1")
    gain = np.zeros(y.shape, dtype=np.float64)
    choice = np.full(y.shape, -1, dtype=np.int16)
    destination = np.full_like(choice, -1)
    for a in range(0, len(y), _BATCH):
        part = slice(a, a + _BATCH)
        _batch(y[part], s[part], int(sign), gain[part], choice[part], destination[part])
    return gain, choice, destination


def _test():
    # Independent exhaustive reference. Re-sort each modified row and
    # evaluate both budgets by direct integration in Python integers.
    from itertools import groupby

    def contrast(y, levels):
        ids = sorted(range(100), key=levels.__getitem__)
        a = total = 0
        for _, block in groupby(ids, key=levels.__getitem__):
            block = list(block)
            b = a + len(block)
            positives = sum(y[i] for i in block)
            total += positives * ((b**64 - a**64) - (b**8 - a**8) * 100**56) // (b-a)
            a = b
        return total

    def brute(y, s):
        ranks = {v: 2*j for j, v in enumerate(sorted(set(s)))}
        levels = [ranks[v] for v in s]
        baseline = contrast(y, levels)
        checked = {}
        best = {sign: [0] * 100 for sign in (1, -1)}
        for i, old in enumerate(levels):
            for code in range(-1, 2 * len(ranks)):
                if old == code:
                    continue
                b = sum(((old > v) - (old < v)) != ((code > v) - (code < v))
                        for j, v in enumerate(levels) if j != i)
                moved = levels.copy()
                moved[i] = code
                dif = baseline - contrast(y, moved)
                checked[i, code] = b, dif
                for sign in (1, -1):
                    best[sign][b] = max(best[sign][b], sign*dif)
        return best, checked

    rng = np.random.default_rng(37)
    s = np.stack([rng.permutation(100), np.zeros(100, int),
                  rng.permutation(np.repeat([0, 1, 2], [47, 6, 47])),
                  rng.permutation(np.repeat(np.arange(10), 10)),
                  rng.integers(-4, 15, 100), rng.integers(0, 3, 100)])
    y = rng.integers(0, 2, s.shape, dtype=np.int8)
    y[-1] = 1
    menus = {sign: menu(y, s, sign) for sign in (1, -1)}
    for row in range(len(y)):
        best, checked = brute(y[row].tolist(), s[row].tolist())
        for sign, (gain, choice, dest) in menus.items():
            assert gain.dtype == np.float64 and choice.dtype == dest.dtype == np.int16
            for b, expected in enumerate(best[sign]):
                g, i, d = gain[row, b], choice[row, b], dest[row, b]
                if expected == 0:
                    assert (g, i, d) == (0., -1, -1), (row, sign, b, g, i, d)
                else:
                    assert i >= 0 and (i, d) in checked, (row, sign, b, i, d)
                    cost, dif = checked[i, d]
                    assert cost == b and sign*dif == expected, (row, sign, b, i, d)
                    assert abs(g - expected / 100**64) < 2e-15, (row, sign, b, g)
    assert menu(y[:0], s[:0], 1)[0].shape == (0, 100)
    # Sorting must not round close but distinct large integers to one float.
    for alternative in ((s + 4).astype(np.uint64) + np.uint64(2**63),
                        s * 0.25 - 1.5):
        for a, b in zip(menu(y.astype(bool), alternative, 1), menus[1]):
            np.testing.assert_array_equal(a, b)
    print("Passed all 100 costs in both directions on six generated rows.")


if __name__ == "__main__":
    _test()
