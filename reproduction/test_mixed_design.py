"""Check the public mixed schedule against the independent certificates."""
from fractions import Fraction as F
import json
from pathlib import Path
from random import Random
import unittest
from mixed_design import depth_schedule, plan_double, _components, _adjusted_blocks
from math import comb


class MixedChecks(unittest.TestCase):
    def test_two_vote_map(self):
        schedule = depth_schedule("two")
        self.assertEqual((len(schedule), sum(schedule)), (239, 4800))
        plan = plan_double([range(d) for d in schedule], Random(16), method="two")
        self.assertEqual(tuple(i for i, _ in plan.queries), tuple(range(239)))
        self.assertEqual({j for _, j in plan.queries[:104]}, {10, 12})
        signs = [s for _, _, p in plan.parts for j, s in p.votes]
        for k in (0, 1, 119, 120, 238, 239):
            out = plan.evaluate({(i, j): (i < k) == (signs[i] == 1) for i, j in plan.queries})
            self.assertEqual(out.delta, F(2*k-239, 717))
            self.assertAlmostEqual(out.shrunk, float(out.delta)*239**.5/(1+239**.5))
            self.assertEqual(out.decision(), 1 if k >= 120 else -1)
        with self.assertRaises(ValueError):
            plan.evaluate({key: 1 for key in plan.queries[1:]})

    def test_eight_certificate(self):
        path = Path(__file__).resolve().parent / "tables/mixed/mixed_certificates.json"
        if not path.is_file():
            self.skipTest("Run from the unpacked release to read the certificate")
        schedule = depth_schedule("eight")
        self.assertEqual((len(schedule), sum(schedule)), (239, 4800))
        plans = plan_double([range(d) for d in schedule], Random(73), method="eight")
        self.assertEqual(tuple(i for i, _ in plans.queries), tuple(range(239)))
        self.assertEqual(plans.queries[:19], tuple((i, 5) for i in range(19)))
        data = json.loads(path.read_text())
        groups = next(z for z in data["designs"] if z["cap"] == 300)["primal"]["groups"]
        answers = {key: int((2*key[0]+key[1]) % 5 == 0) for key in plans.queries}
        expected, offset = F(0), 0
        for g in groups:
            count, c = g["n"], g["C"]
            total = 0
            for i, j in plans.queries[offset:offset+count]:
                self.assertNotEqual(c[j], 0)
                total += (1 if c[j] > 0 else -1)*(2*answers[i, j]-1)
            expected += F(g["alpha"]) * F(sum(map(abs, c))*total, 2*count*data["UNIT"])
            offset += count
        self.assertEqual(plans.evaluate(answers).delta, expected)
        with self.assertRaises(ValueError):
            plans.evaluate({**answers, (0, 5): 2})

    def test_merging_is_not_a_majority_test(self):
        rows = [[2]*d for d in depth_schedule("two")]
        out = plan_double(rows, Random(18), method="two", merge=True)
        self.assertEqual(len(out.queries), 239)
        result = out.evaluate({k: 0 for k in out.queries})
        self.assertTrue(result.unbiased)
        self.assertEqual((result.delta, result.shrunk), (F(0), 0.0))
        self.assertFalse(hasattr(result, "decision"))
        for method in ("two", "eight"):
            if method == "eight" and not (Path(__file__).resolve().parent /
                                         "tables/mixed/mixed_certificates.json").is_file():
                continue
            rows = [range(d) for d in depth_schedule(method)]
            standard = plan_double(rows, Random(7), method=method)
            merged = plan_double(rows, Random(7), method=method, merge=True)
            self.assertEqual(standard.queries, merged.queries)
            answers = {k: int(k[1] % 3 == 1) for k in standard.queries}
            self.assertEqual(standard.evaluate(answers).delta, merged.evaluate(answers).delta)

    def test_omission(self):
        depths = depth_schedule("two")
        constant = [(0,)*d for d in depths]
        strict = [tuple(range(d)) for d in depths]
        for opt in ("constant", "top"):
            no_labels = plan_double(constant, Random(2), method="two", merge=True, omit=opt)
            self.assertEqual(no_labels.queries, ())
            self.assertEqual(no_labels.evaluate({}).delta, 0)
            self.assertEqual(no_labels.evaluate({}).labels, 0)
            self.assertFalse(hasattr(no_labels.evaluate({}), "decision"))
            with self.assertRaises(ValueError):
                no_labels.evaluate({(0, 0): 0})
            joined = plan_double(strict, Random(6), method="two", merge=True, omit=opt)
            base = plan_double(strict, Random(6), method="two", merge=True)
            self.assertEqual(base, joined)
            with self.assertRaises(ValueError):
                plan_double(strict, Random(6), method="two", omit=opt)
            with self.assertRaises(ValueError):
                plan_double(strict, Random(6), method="eight", merge=True, omit=opt)
        with self.assertRaises(ValueError):
            plan_double(strict, Random(6), method="two", merge=True, omit="typo")
        for depth, cap, start in ((15, 4, 0), (24, 16, 104)):
            rows = constant.copy()
            for z in range(1, depth+1):
                rows[start+z-1] = [1]*z+[0]*(depth-z)
            plan = plan_double(rows, Random(7), method="two", merge=True, omit="top")
            self.assertEqual([i for i, _ in plan.queries], list(range(start, start+cap)))
            result = plan.evaluate({k: 1 for k in plan.queries})
            self.assertEqual(result.labels, cap)
            self.assertTrue(result.unbiased)

    def test_subset_compensation(self):
        # Rebuild every three-level count vector. Average over all subsets
        # by exact hypergeometric multiplicities without using _correction.
        specs = {d: (c, w) for d, _, c, _, w in _components("two")}
        def grouped(counts, mode):
            row = tuple(i for i, m in enumerate(counts) for _ in range(m))
            c, w = specs[len(row)]
            vals = [F(0)]*3
            for j, z in _adjusted_blocks(row, c, w, mode):
                vals[row[j]] += z*w
            return vals
        def triples(d):
            return [(i, j, d-i-j) for i in range(d+1) for j in range(d+1-i)]
        for mode in ("top", "constant"):
            short = {t: grouped(t, mode) for t in triples(15)}
            for sizes in triples(24):
                combined = grouped(sizes, mode)
                for (i,j,k), vals in short.items():
                    count = comb(sizes[0], i)*comb(sizes[1], j)*comb(sizes[2], k)
                    if count:
                        for s, v in enumerate(vals):
                            combined[s] += F(count, comb(24,15))*v
                end = 0
                for s, size in enumerate(sizes):
                    # Difference of exact winner CDF increments at the two budgets.
                    expected = sum(sign*F(comb(end+size,r)-comb(end,r),comb(24,r))
                                   for r, sign in ((16,1), (8,-1)))
                    self.assertEqual(combined[s], expected)
                    end += size

    def test_wrong_schedule(self):
        with self.assertRaises(ValueError):
            depth_schedule("unknown")
        for method in ("two", "eight"):
            rows = [range(d) for d in depth_schedule(method)]
            for bad in (rows[:1], rows+rows[:1], rows[::-1]):
                with self.assertRaises(ValueError):
                    plan_double(bad, Random(2), method=method)


if __name__ == "__main__":
    unittest.main()
