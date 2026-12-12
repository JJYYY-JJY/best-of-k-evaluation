"""Deterministic hand checks. Run python3 -B -m unittest -v."""
import unittest
from collections import Counter
from fractions import Fraction as F
from random import Random

from evaluator import (plan_blocks, plan_pairs, plan_pilot, plan_prefix,
                       plan_merged, plan_votes, rank_weights, run_pilot)


class FixedTickets(Random):
    """Fix the priority order, eligible order, and integer tickets for hand checks."""
    def __init__(self, tickets, reverse=False):
        super().__init__(0)
        self.tickets = iter(tickets)
        self.reverse = reverse

    def shuffle(self, seq):
        if self.reverse and seq and isinstance(seq[0], tuple):
            seq.reverse()

    def randrange(self, stop):
        ticket = next(self.tickets)
        if not 0 <= ticket < stop:
            raise AssertionError((ticket, stop))
        return ticket


class HandChecks(unittest.TestCase):
    def test_blocks_empty_and_sparse(self):
        # At d=4,L=2 the negative support starts at rank two, so even a
        # strictly lower score need not imply a purchasable pair.
        empty = [[2]*4, [1, 2, 2, 2]]
        z = plan_blocks(empty, 2, 4, 3, FixedTickets([]))
        self.assertEqual((z.queries, z.group_sizes, z.evaluate({}).delta), ((), (1, 1), 0))
        rows = empty + [[0, 1, 2, 2]] + empty
        p = plan_blocks(rows, 2, 4, 2, FixedTickets([0, 0]))
        self.assertEqual(p.group_sizes, (2, 3))
        self.assertEqual(p.pairs, ((2, 3, 1),))
        self.assertEqual(p.probabilities, (0, 0, F(1, 3), 0, 0))
        result = p.evaluate({(2, 3): 1, (2, 1): 0})
        self.assertEqual(result.delta, F(1, 30))
        self.assertFalse(hasattr(result, "p_value"))

    def test_blocks_no_ties(self):
        for d in (2, 3):
            p = plan_blocks([range(d)]*5, 1, 2, 2, Random(24))
            self.assertEqual(p.coefficients, (2, 3))
            self.assertEqual(p.probabilities, (1,)*5)
            self.assertTrue(p.pairs[0][0] < 2 <= p.pairs[1][0])
            self.assertEqual(p.evaluate({k: k[1] == d-1 for k in p.queries}).delta, F(1, d))
        for L, K, d in ((1, 3, 3), (1, 2, 4)):
            with self.assertRaises(ValueError):
                plan_blocks([range(d)], L, K, 1, Random(9))

    def test_blocks_exact_expectation(self):
        # Integer c numerators (0,-1,-2,3). Eligible masses are 1 and 3.
        # Conditional rank choices in row 1 always produce the same contrast.
        rows = [[0, 1, 2, 2], [0, 1, 2, 3]]
        labels = [[0, 0, 1, 1], [1, 1, 1, 0]]
        outcomes = []
        for ticket in range(4):
            p = plan_blocks(rows, 2, 4, 1, FixedTickets([ticket, 0]))
            self.assertEqual(p.coefficients, (F(4, 3),))
            outcomes.append(p.evaluate({(r, i): labels[r][i] for r, i in p.queries}).delta)
        self.assertEqual(outcomes, [F(1, 3)] + [F(-1, 3)]*3)
        self.assertEqual(sum(outcomes)/4, F(-1, 6))

    def test_pilot_independent_flags(self):
        rows = [[0]*14 + [1, 1]]*24
        stage = plan_pilot(rows, Random(81))
        self.assertEqual(stage.pilot.probabilities, (F(7, 15),)*24)
        coins = Random(Random(81).getrandbits(256))
        self.assertEqual(stage.flags, tuple(coins.randrange(15) < 7 for _ in range(24)))
        with self.assertRaises(ValueError):
            stage.finish([range(stage.depth)]*(stage.future_rows-1))
        for bad in ([range(16)]*23, [range(15)]*24):
            with self.assertRaises(ValueError):
                plan_pilot(bad, Random(1))

    def test_pilot_budget_boundary_and_weights(self):
        # Fixed score and label tables, with exactly 12 or 13 certain flags.
        for retained, d in ((12, 16), (13, 24)):
            calls, queries = [], []

            def generate(n, depth):
                calls.append((n, depth))
                if len(calls) == 1:
                    return [range(16)]*retained + [[7]*16]*(24-retained)
                return [range(depth)]*n

            def label(r, i):
                queries.append((r, i))
                return i == 15 if r < 24 else i != d-1

            result = run_pilot(generate, label, Random(21))
            self.assertEqual(calls, [(24, 16), (4416//d, d)])
            self.assertEqual(sum(n*m for n, m in calls), 4800)
            self.assertEqual((result.retained, result.depth), (retained, d))
            self.assertEqual((result.labels, len(queries), len(set(queries))), (300, 300, 300))
            self.assertEqual(sum(r < 24 for r, _ in queries), 24)
            self.assertEqual(result.pilot_delta, F(retained, 48))
            self.assertEqual(result.future_delta, F(-8, d))
            self.assertEqual(result.delta, F(8, 100)*F(retained, 48) - F(92, 100)*F(8, d))
            self.assertFalse(hasattr(result, "p_value"))

    def test_pilot_zero_queries(self):
        result = run_pilot(lambda n, d: [[0]*d]*n,
                           lambda r, i: self.fail("Unexpected label request"), Random(7))
        self.assertEqual((result.delta, result.depth, result.labels), (F(0), 16, 0))

    def test_prefix_conditional_law(self):
        # Integer rank weights (-3,-1,1,3). Only pair (2,1) ties.
        counts = Counter()
        for ticket in range(15):
            p = plan_prefix([[0, 1, 1, 2]], 1, 2, 1, FixedTickets([ticket]))
            self.assertEqual((p.mass, p.probabilities), (F(1, 3), (F(15, 16),)))
            self.assertEqual(p.coefficients, (F(15, 16),))
            counts[p.pairs[0]] += 1
        self.assertEqual(counts, {(0, 2, 0): 3, (0, 3, 0): 9, (0, 3, 1): 3})

    def test_prefix_cap_first(self):
        # b = (1/2,1/2,1,1/2). The first two activate, leaving mass 3/2.
        rows = [[0, 1, 1], [0, 1, 1], [0, 1, 2], [0, 1, 1]]
        p = plan_prefix(rows, 1, 3, 2, FixedTickets([0]*6))
        self.assertEqual(p.coefficients, (F(7, 4), F(7, 4)))
        self.assertEqual(p.queries, ((0, 0), (0, 2), (1, 0), (1, 2)))
        result = p.evaluate({key: key[1] == 2 for key in p.queries})
        self.assertEqual(result.delta, F(7, 12))
        self.assertFalse(hasattr(result, "p_value"))
        with self.assertRaises(ValueError):
            p.evaluate({})

    def test_prefix_tail_fits(self):
        # Activate the first, reject two, purchase the last with b=1/2.
        rows = [[0, 1, 1]]*4 + [[7, 7, 7]]
        p = plan_prefix(rows, 1, 3, 2, FixedTickets([0]*4 + [1, 2, 3]))
        self.assertEqual(p.probabilities, (F(1, 2),)*4 + (F(0),))
        self.assertEqual(p.coefficients, (F(1), F(1, 2)))
        self.assertEqual(p.pairs, ((0, 2, 0), (3, 2, 0)))
        self.assertEqual(p.evaluate({key: key[1] == 0 for key in p.queries}).delta, F(-1, 5))

    def test_prefix_exact_average(self):
        # h=1, b=(1/2,1), contrasts (+1,-1). Average over both row
        # orders and all activation tickets. Row 1 always has contrast -1.
        rows = [[0, 1, 1], [0, 1, 2]]
        labels = [[0, 1, 1], [1, 1, 0]]
        values = []
        for reverse in (False, True):
            for ticket in range(4):
                p = plan_prefix(rows, 1, 3, 1, FixedTickets([0, 0, ticket], reverse))
                self.assertEqual(len(p.queries), 2)
                values.append(p.evaluate({(r, i): labels[r][i] for r, i in p.queries}).delta)
        self.assertEqual(sum(values)/len(values), F(-1, 6))

    def test_prefix_empty_and_invalid(self):
        p = plan_prefix([[3, 3]], 1, 2, 1, Random(25))
        self.assertEqual(p.queries, ())
        self.assertEqual(p.evaluate({}).delta, F(0))
        for K, h in ((3, 1), (2, 0), (2, True)):
            with self.assertRaises(ValueError):
                plan_prefix([[0, 1]], 1, K, h, Random(25))

    def test_cap_and_pair_orientation(self):
        rows = [[9, 2], [1, 3], [7, 7], [4, 8]]
        plan = plan_pairs(rows, 1, 2, h=2, rng=Random(17))
        self.assertEqual(plan.retained, 3)
        self.assertEqual(len(plan.queries), 4)
        self.assertEqual(len(set(plan.queries)), 4)
        labels = {(r, j): int(rows[r][j] == max(rows[r])) for r, j in plan.queries}
        result = plan.evaluate(labels)
        self.assertEqual(result.delta, F(3, 8))
        self.assertEqual(result.discordant, 2)
        self.assertEqual(result.p_value(), F(1, 2))
        self.assertEqual(result.p_value("greater"), F(1, 4))
        self.assertEqual(result.p_value("less"), F(1))

    def test_all_tied_or_concordant(self):
        plan = plan_pairs([[4, 4, 4]], 1, 2, 5, Random(1))
        self.assertEqual(plan.queries, ())
        self.assertEqual(plan.evaluate({}).delta, 0)
        self.assertEqual(plan.evaluate({}).p_value(), 1)
        plan = plan_pairs([[1, 2]], 1, 2, 1, Random(2))
        result = plan.evaluate({key: True for key in plan.queries})
        self.assertEqual((result.discordant, result.p_value("less")), (0, 1))

    def test_mixed_signs_skip_concordant(self):
        plan = plan_pairs([[0, 1]]*5, 1, 2, 5, Random(2))
        answers = {(i, j): v for i, row in enumerate([(1, 0)]*3+[(0, 1), (1, 1)])
                   for j, v in enumerate(row)}
        result = plan.evaluate(answers)
        self.assertEqual((result.positive, result.negative, result.delta), (1, 3, F(-1, 5)))
        self.assertEqual(result.p_value("less"), F(5, 16))
        self.assertEqual(result.p_value(), F(5, 8))

    def test_multiple_positive_ranks(self):
        self.assertEqual(rank_weights(4, 1, 2), (F(-1, 4), F(-1, 12), F(1, 12), F(1, 4)))

        class Tickets(Random):
            # Pick the first positive and last negative ticket by construction.
            tickets = iter([0, 3])

            def randrange(self, stop):
                if stop != 4:
                    raise AssertionError("Expected integer mass 4")
                return next(self.tickets)

        plan = plan_pairs([[30, 40, 10, 20]], 1, 2, 1, Tickets(5))
        self.assertEqual(plan.pairs, ((0, 0, 3),))
        self.assertEqual(plan.evaluate({(0, 0): 1, (0, 3): 0}).delta, F(1, 3))

    def test_large_integer_weights_and_scores(self):
        # The middle binomial coefficient exceeds the largest finite double.
        p = plan_pairs([range(1100)], 549, 550, 1, Random(0))
        self.assertGreater(p.mass, 0)
        self.assertEqual(len(p.queries), 2)
        n = 10**400
        plan = plan_pairs([[n, n+1]], 1, 2, 1, Random(1))
        self.assertEqual(plan.pairs, ((0, 1, 0),))
        self.assertEqual(plan.queries, ((0, 0), (0, 1)))

    def test_signed_votes(self):
        plan = plan_votes([[1, 2], [1, 2]], 1, 2, Random(13))
        direct = plan.evaluate({(r, i): i for r, i in plan.queries})
        self.assertTrue(direct.unbiased)
        self.assertEqual((direct.positive, direct.center, direct.decision(Random(7))),
                         (2, F(1, 2), 1))
        plan = plan_votes([[4, 4], [7, 8]], 2, 3, Random(4),
                          coefficients=[0, -3], denominator=10)
        shallow = plan.evaluate({q: 0 for q in plan.queries})
        self.assertFalse(shallow.unbiased)
        self.assertEqual((len(plan.queries), shallow.center), (2, F(3, 20)))
        tied = plan.evaluate({q: q[0] for q in plan.queries})
        self.assertEqual(tied.center, 0)
        self.assertEqual(tied.decision(Random(9)), 2*Random(9).randrange(2)-1)

    def test_ambiguous_positions_rejected(self):
        for bad in ([{0: 99, 1: -1}], [{1, 2}], {(1, 2)}, {(1, 2): "id"}):
            for planner in (plan_pairs, plan_blocks, plan_prefix):
                with self.assertRaises(TypeError):
                    planner(bad, 1, 2, 1, Random(8))
            with self.assertRaises(TypeError):
                plan_votes(bad, 1, 2, Random(8))
        for bad in ({0: 1, 1: -1}, {1, -1}):
            with self.assertRaises(TypeError):
                plan_votes([[1, 2]], 2, 3, Random(8), coefficients=bad, denominator=1)
        with self.assertRaises(TypeError):
            plan_pilot([dict.fromkeys(range(16), 0)]*24, Random(8))
        p = plan_pairs((iter(row) for row in [[99, -1]]), 1, 2, 1, Random(8))
        self.assertEqual(p.pairs, ((0, 0, 1),))

    def test_bad_callback_stops_before_more_purchases(self):
        calls = []
        def label(row, index):
            calls.append((row, index))
            return None
        with self.assertRaisesRegex(ValueError, "Expected 0 or 1"):
            run_pilot(lambda n, d: [range(d)]*n, label, Random(1))
        self.assertEqual(len(calls), 1)

    def test_invalid_inputs(self):
        rng = Random(31)
        for rows in ([], [[]], [[1], [0, 1]], [[1, float("nan")]], [[1, "2"]]):
            with self.assertRaises(ValueError):
                plan_pairs(rows, 1, 2, 1, rng)
        rows = [[0, 1]]
        for L, K, h in ((0, 2, 1), (2, 2, 1), (1, 3, 1), (1, 2, 0)):
            with self.assertRaises(ValueError):
                plan_pairs(rows, L, K, h, rng)
        plan = plan_pairs(rows, 1, 2, 1, rng)
        for answers in ({}, {(0, 0): 2, (0, 1): 1}, {(0, 0): 0, (0, 1): 1, (1, 0): 1}):
            with self.assertRaises(ValueError):
                plan.evaluate(answers)
        for c, den in ((None, None), ([0, 0], 1), ([0.5, -1], 2), ([1, -1], 0), ([1], 1)):
            with self.assertRaises(ValueError):
                plan_votes(rows, 2, 3, rng, coefficients=c, denominator=den)

    def test_merged_tickets(self):
        # The first row cancels. In the second, the first ticket is positive.
        for ticket in range(8):
            plan = plan_merged([[0,0,1,1],[0,1,2,3]], 1, 2,
                               FixedTickets([ticket, ticket]), coefficients=[1,-1,-3,3],
                               denominator=7)
            self.assertEqual(plan.queries[0][0], 1)
            self.assertEqual(len(plan.queries), 1)
            out = plan.evaluate({plan.queries[0]: 1})
            self.assertEqual(out.center, F(8 if ticket in (0, 5, 6, 7) else -8, 28))
            self.assertFalse(out.unbiased)
        tied = plan_merged([[3,3,3,3]], 2, 4, Random(203))
        self.assertEqual(tied.queries, ())
        self.assertEqual(tied.evaluate({}).center, F(0))
        self.assertTrue(tied.evaluate({}).unbiased)
        # At depth 4, the two tied winners occupy half the slate.
        # Only the subset of both losers avoids them. Each block weighs 1/6.
        block = plan_merged([[0,0,1,1]], 2, 4, Random(17))
        self.assertEqual(len(block.queries), 1)
        out = block.evaluate({(r,i): int(i>=2) for r,i in block.queries})
        self.assertEqual(out.center, F(1,6))

    def test_mixed_component_below_either_target(self):
        rows = [range(7), range(7)]
        c = [0, 0, 0, 0, 0, -3, 0]
        plan = plan_votes(rows, 8, 16, Random(32), coefficients=c, denominator=4)
        self.assertEqual(plan.queries, ((0, 5), (1, 5)))
        self.assertFalse(plan.unbiased)
        self.assertEqual(plan.evaluate({key: 1 for key in plan.queries}).center, F(-3, 8))
        with self.assertRaises(ValueError):
            plan_votes(rows, 8, 16, Random(32))
        with self.assertRaises(ValueError):
            plan_votes([[]], 8, 16, Random(32), coefficients=[], denominator=4)
        with self.assertRaises(ValueError):
            plan_pairs(rows, 8, 16, 1, Random(32))

    def test_direction_and_estimation_at_the_same_depth(self):
        rows = [[1, 2, 3], [2, 3, 4]]
        for c, expected in [([-1, 0, 1], True), ([-1, 1, 0], False)]:
            plan = plan_votes(rows, 1, 2, Random(13), coefficients=c, denominator=3)
            out = plan.evaluate({key: 1 for key in plan.queries})
            self.assertEqual(out.unbiased, expected)
        with self.assertRaises(ValueError):
            plan_votes(rows, 1, 2, Random(13), denominator=3)


if __name__ == "__main__":
    unittest.main()
