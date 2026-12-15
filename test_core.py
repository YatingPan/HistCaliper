import unittest
import numpy as np
import analysis as a
from evaluation import evaluate
from induction import induce, messages


class CoreTests(unittest.TestCase):
    def test_prompt(self):
        for language in ("la", "zh"):
            self.assertEqual(
                messages("Example", language, "base")[1],
                messages("Example", language, "cot")[1],
            )
            self.assertTrue(
                messages("Example", language)[1]["content"].endswith("Example")
            )
            empty = {"entities": [], "relations": []}
            self.assertEqual(induce("Example", language, lambda items: empty), empty)

    def test_matching(self):
        p = dict(
            entities=[
                dict(id="a", type="Person", name="A"),
                dict(id="b", type="Idea", name="B"),
            ],
            relations=[dict(id="c", type="holds", head="a", tail="b")],
        )
        g = dict(entities=p["entities"], relations=[dict(head=0, tail=1, type="holds")])

        def encode(s):
            return np.ones((len(s), 2))

        r = evaluate([(p, g)], encode)
        self.assertEqual(r["Relation"]["f1"], 1)
        self.assertNotIn("joint_f1", r["Entity"])
        p["relations"][0].update(head="b", tail="a")
        self.assertEqual(evaluate([(p, g)], encode)["Relation"]["f1"], 0)

    def test_analysis(self):
        x = [[1, 0], [1, 0], [1, 0], [0, 1], [0, 1]]
        self.assertEqual(
            a.lineages(x, [["A"], ["A"], ["B"], [], []], block=2), [[0, 1, 2]]
        )
        self.assertEqual(len(set(a.clusters(x, 2, 10))), 2)
        self.assertAlmostEqual(a.diversity([2, 2, 3, 3]), 1)
        edges = [dict(head=0, tail=1), dict(head=2, tail=3)]
        self.assertEqual(a.cross_share(a.communities(4, edges, [1, 1]), edges), 0)
        self.assertTrue(a.recurrence([0, 599], 599))
        self.assertFalse(a.recurrence([0, 600], 600))
        self.assertTrue(a.dormant_return([-1, 401], 400, 600))
        self.assertEqual(a.survival_median([[0, 100], [0, 900]], 900), 100)
