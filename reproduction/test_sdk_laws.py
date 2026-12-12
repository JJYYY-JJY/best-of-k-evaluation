"""Extra deterministic hand checks. Run with evaluator.py on the module search path."""
from collections import Counter
from fractions import Fraction as F
from itertools import combinations, permutations, product
from math import comb, lcm
from random import Random
import unittest

from evaluator import (PairResult, plan_blocks, plan_pairs, plan_prefix,
                       plan_votes, rank_weights, run_pilot)


class Tickets(Random):
    """Feed exact integer tickets, with explicit tie priorities and row order."""
    def __init__(self, tickets, priority=None, rows=None):
        super().__init__(0)
        self.tickets = iter(tickets)
        self.priority, self.rows = priority, rows

    def shuffle(self, values):
        order = self.rows if values and isinstance(values[0], tuple) else self.priority
        if values and order is not None:
            values[:] = [values[i] for i in order]

    def randrange(self, stop):
        ticket = next(self.tickets)
        if not 0 <= ticket < stop:
            raise AssertionError((ticket, stop))
        return ticket


def tie_orders(scores):
    groups = [[i for i, v in enumerate(scores) if v == x] for x in sorted(set(scores))]
    return [sum(p, ()) for p in product(*(permutations(g) for g in groups))]


def subset_mean(scores, labels, k):
    total = F()
    for subset in combinations(range(len(scores)), k):
        best = max(scores[i] for i in subset)
        tied = [labels[i] for i in subset if scores[i] == best]
        total += F(sum(tied), len(tied))
    return total / comb(len(scores), k)


def split_outcomes(scores, order, L):
    """All ordered partitions into blocks of L, at two or three blocks."""
    ranks = set(range(len(order)))
    for first in combinations(ranks, L):
        left = ranks.difference(first)
        for second in combinations(left, L):
            rest = left.difference(second)
            winners = [max(first), max(second)]
            if rest:
                winners.append(max(rest))
            hi, lo = order[max(winners)], order[min(winners)]
            yield () if scores[hi] == scores[lo] else ((0, hi, lo),)


class EstimatorLaws(unittest.TestCase):
    def test_rank_law_by_subset_count(self):
        for d in range(2, 8):
            winners = {k: Counter(max(s) for s in combinations(range(d), k))
                       for k in range(1, d+1)}
            for L, K in combinations(range(1, d+1), 2):
                contrast = tuple(F(winners[K][j], comb(d, K)) -
                                 F(winners[L][j], comb(d, L)) for j in range(d))
                self.assertEqual(rank_weights(d, L, K), contrast)

    def test_split_vs_actual_partitions(self):
        # Includes mixed labels under score ties and a top tie that blocks every pair.
        for scores in ([0, 1, 1, 2], [1, 2, 2, 2], [2, 2, 1, 1],
                       [0, 1, 2, 3, 4, 5], [3, 1, 3, 0, 2, 2]):
            d, L, K = len(scores), 2, 4
            orders = tie_orders(scores)
            mass = comb(d, L)*L//d
            actual, expected = Counter(), Counter()
            for order in orders:
                expected.update(split_outcomes(scores, order, L))
                for ticket in range(mass):
                    p = plan_pairs([scores], L, K, 1, Tickets([0, ticket], order))
                    self.assertEqual(p.mass, F(L, d))
                    actual[p.pairs] += 1
            self.assertEqual({k:F(v,actual.total()) for k,v in actual.items()},
                             {k:F(v,expected.total()) for k,v in expected.items()})

    def test_tie_averaged_estimates(self):
        # Compare expectations over every ticket with literal uniform-subset winners.
        # First case also exercises multiple positive ranks.
        for L, K, scores in [(1, 2, [1, 3, 1, 0]), (2, 4, [1, 2, 1, 2]),
                             (2, 4, [3, 1, 3, 0, 2, 2]), (2, 4, [1, 2, 2, 2])]:
            d = len(scores)
            labels = [1, 1, 0, 0, 1, 0][:d]
            target = subset_mean(scores, labels, K) - subset_mean(scores, labels, L)
            orders = tie_orders(scores)
            mass = int(lcm(comb(d, L), comb(d, K))*sum(abs(c) for c in rank_weights(d,L,K))/2)
            def evaluate(p):
                self.assertLessEqual(len(p.queries), 2)
                result = p.evaluate({(r, i): labels[i] for r,i in p.queries})
                return result.delta if hasattr(result, 'delta') else result.center
            raw = vote = prefix = block = F()
            for order in orders:
                retained = 0
                for i,j in product(range(mass), repeat=2):
                    p = plan_pairs([scores], L, K, 1, Tickets([i,j],order))
                    raw += evaluate(p) / (mass**2)
                    retained += p.retained
                for i in range(2*mass):
                    vote += evaluate(plan_votes([scores],L,K,Tickets([i],order))) / (2*mass)
                for i in range(max(1,retained)):
                    p = plan_prefix([scores], L, K, 1, Tickets([i],order))
                    self.assertEqual(p.probabilities, (F(retained,mass**2),))
                    prefix += evaluate(p) / max(1, retained)
                if d in (2*L,3*L) and K == 2*L:
                    count = retained//mass
                    for i in range(max(1,count)):
                        p = plan_blocks([scores],L,K,1,Tickets([0,i],order))
                        self.assertEqual(p.probabilities, (F(count,mass),))
                        block += evaluate(p) / max(1,count)
            for estimate in (raw, vote, prefix):
                self.assertEqual(estimate / len(orders), target)
            if d in (2*L,3*L) and K == 2*L:
                self.assertEqual(block / len(orders), target)

    def test_prefix_all_stopping_paths(self):
        rows = [[0,1,1], [0,1,1], [0,1,2], [7,7,7]]
        b = (F(1,2), F(1,2), F(1), F(0))
        signs = [1, -1, 1, 0]
        for h in (1, 2, 4):
            sums = [F() for _ in rows]
            second_raw = second_prefix = F()
            for order in permutations(range(3)):
                for bits in product((0,3), repeat=3):
                    rng = Tickets([0,0,0,*bits],rows=order)
                    p = plan_prefix(rows,1,3,h,rng)
                    self.assertEqual(p.probabilities,b)
                    self.assertEqual(len(p.queries), 2*min(3,h))
                    self.assertEqual(len(p.queries), len(set(p.queries)))
                    for (r,hi,lo), weight in zip(p.pairs,p.coefficients,strict=True):
                        sums[r] += weight
                    answers = {(r,i): int((rows[r][i] == max(rows[r])) == (signs[r] == 1))
                               for r,i in p.queries}
                    x = p.evaluate(answers).delta
                    active = [r for r,t in zip(order,bits) if t < 4*b[r]]
                    y = F(2,3)*F(len(active),len(rows))*sum(signs[r] for r in active[:h])
                    if active:
                        y /= min(len(active),h)
                    second_raw += y*y
                    second_prefix += x*x
            self.assertEqual(tuple(v/48 for v in sums), b)
            self.assertLessEqual(second_prefix, second_raw)

    def test_nonzero_sum_shallow_vote(self):
        plans = [plan_votes([[1,2,3]], 2, 4, Tickets([j]),
                            coefficients=[-3,0,2], denominator=7) for j in range(5)]
        votes = [p.evaluate({p.queries[0]:0}) for p in plans]
        self.assertEqual(sum(v.positive for v in votes),3)
        self.assertEqual(sum(v.center for v in votes)/5,F(1,14))
        self.assertFalse(any(v.unbiased for v in votes))

    def test_sign_tails(self):
        for n in range(11):
            for a in range(n+1):
                result = PairResult(F(0), a, n-a)
                left = F(sum(comb(n,i) for i in range(a+1)),2**n)
                right = F(sum(comb(n,i) for i in range(a,n+1)),2**n)
                self.assertEqual(result.p_value('less'),left)
                self.assertEqual(result.p_value('greater'),right)
                self.assertEqual(result.p_value(),min(1,2*min(left,right)))

    def test_unused_pilot_slots_expire(self):
        def generate(n,d):
            return [[0]*16]*24 if n==24 else [range(d)]*n
        r = run_pilot(generate,lambda r,i:i==15,Random(18))
        self.assertEqual((r.depth,r.retained,r.labels),(16,0,276))
        self.assertEqual((r.pilot_delta,r.future_delta,r.delta),(F(),F(1,2),F(23,50)))


if __name__ == '__main__':
    unittest.main()
