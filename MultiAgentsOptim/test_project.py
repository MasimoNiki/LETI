"""Проверки на маленькой задаче, которую можно проверить вручную."""

import json
from pathlib import Path
import itertools
import random
import unittest

import numpy as np

from common.allocation import evaluate
from common.problem import Budget, fitness, make_problem, metrics, repair
from lab1.auctions import english_lot, first_price_lot, vickrey_lot
from reference import reference
from lab2.search import anneal, tabu
from lab3.genetic import genetic
from lab4.swarm import Swarm, rastrigin, rosenbrock, sphere
from lab5.local import local_search
from lab6.hyper import ucb


def small_problem():
    flats = [{"id": 0, "rooms": 1, "area": 40, "building": 1, "floor": 2},
             {"id": 1, "rooms": 1, "area": 50, "building": 1, "floor": 3},
             {"id": 2, "rooms": 2, "area": 60, "building": 1, "floor": 2}]
    owners = [{"id": i, "institution_id": 1, "weight": weight, "rooms": 1,
               "allowed_buildings": [1], "min_floor": 2, "max_floor": 3,
               "allowed_apartment_ids": [0, 1]} for i, weight in enumerate([1.0, 0.8, 0.5])]
    institutions = [{"id": 1, "name": "Тест", "area_quota": 90, "apartment_limit": 2}]
    return make_problem({"apartments": flats, "owners": owners, "institutions": institutions})


class ProjectTests(unittest.TestCase):
    def test_fast_score_matches_independent_check(self):
        problem = small_problem()
        for x in itertools.product([-1, 0, 1, 2], repeat=3):
            self.assertAlmostEqual(fitness(problem, x), evaluate(problem, list(x))["score"], places=6)

    def test_repair_and_no_input_mutation(self):
        problem = small_problem()
        x = [0, 0, 2]
        old = x.copy()
        answer = repair(problem, x, random.Random(16))
        self.assertEqual(x, old)
        self.assertEqual(metrics(problem, answer)["violation_count"], 0)
        self.assertEqual(sum(a != -1 for a in answer), 2)

    def test_auction_rules(self):
        winner, price, bids, rounds = english_lot({0: 10, 1: 6}, random.Random(16), 1)
        self.assertEqual(winner, 0)
        self.assertEqual([b["bid"] for b in bids], list(range(1, price + 1)))
        self.assertGreater(rounds, 1)
        winner, price, bids, rounds = first_price_lot({0: 100, 1: 90}, {0: 0.7, 1: 1}, random.Random(16))
        self.assertEqual((winner, price, rounds), (1, 90, 1))

    def test_vickrey(self):
        rng = random.Random(16)
        self.assertEqual(vickrey_lot({0: 80, 1: 93, 2: 75}, rng)[:2], (1, 80))
        self.assertEqual(vickrey_lot({0: 82, 1: 82}, rng)[1], 82)
        self.assertEqual(vickrey_lot({5: 31}, rng)[:2], (5, 1))

    def test_reference(self):
        data = json.loads((Path(__file__).parent / "data/var3.json").read_text(encoding="utf-8"))
        result = reference(make_problem(data))
        self.assertEqual(result["score"], 167.446)
        self.assertEqual(result["satisfied_count"], 225)
        self.assertEqual(result["violation_count"], 0)

    def test_tabu_rejected_move(self):
        meter = Budget(small_problem(), 2)
        meter.evaluate([0, -1, -1])
        meter.evaluate([0, 1, -1], threshold=float("inf"))
        self.assertEqual(meter.used, 2)
        self.assertEqual(meter.best, [0, -1, -1])

    def test_searches_budget_and_reproducibility(self):
        problem, start = small_problem(), [0, -1, -1]
        for function in [anneal, tabu, genetic]:
            results = [function(problem, start, Budget(problem, 71), 16) for _ in range(2)]
            self.assertEqual(results[0]["solution"], results[1]["solution"])
            self.assertEqual(results[0]["evaluations"], 71)
            self.assertGreaterEqual(results[0]["score"], fitness(problem, start))
            metrics(problem, results[0]["solution"])
            self.assertEqual(start, [0, -1, -1])

    def test_local_never_worsens(self):
        problem, start = small_problem(), [0, -1, -1]
        for method in ["best", "first", "random"]:
            meter = Budget(problem, 71)
            answer, value = local_search(problem, start, meter, random.Random(16), method)
            self.assertGreaterEqual(value, fitness(problem, start))
            self.assertLessEqual(meter.used, 71)
            metrics(problem, answer)

    def test_periodic_local_is_called(self):
        problem, start = small_problem(), [0, -1, -1]
        calls = []
        def callback(x, meter, rng):
            calls.append(1)
            return local_search(problem, x, meter, rng, "first", 5)
        for function in [anneal, genetic]:
            calls.clear()
            result = function(problem, start, Budget(problem, 201), 16, callback=callback, period=2)
            self.assertTrue(calls)
            self.assertEqual(result["evaluations"], 201)

    def test_benchmark_minima_and_all_swarms(self):
        self.assertEqual(sphere(np.zeros(10)), 0)
        self.assertEqual(rastrigin(np.zeros(10)), 0)
        self.assertEqual(rosenbrock(np.ones(10)), 0)
        task = {"dim": 10, "lb": -5.12, "ub": 5.12, "f": sphere}
        for method in ["pso", "aco", "gwo", "gsa"]:
            first = Swarm(task, method, 8, 20, 16)
            x, value, history = first.run()
            x2, value2, _ = Swarm(task, method, 8, 20, 16).run()
            np.testing.assert_array_equal(x, x2)
            self.assertEqual(value, value2)
            self.assertAlmostEqual(value, sphere(x))
            self.assertEqual(first.evaluations, 8 * 21)
            self.assertTrue(np.all(x >= -5.12) and np.all(x <= 5.12))
            self.assertTrue(all(b[1] <= a[1] + 1e-12 for a, b in zip(history, history[1:])))

    def test_ucb_budget_and_all_arms(self):
        problem = small_problem()
        result = ucb(problem, [0, -1, -1], 16, 151, 25)
        self.assertEqual(result["evaluations"], 151)
        self.assertEqual(sum(row["evaluations"] for row in result["allocation"]) + 1, 151)
        self.assertTrue(all(row["calls"] > 0 for row in result["allocation"]))
        metrics(problem, result["solution"])
        self.assertEqual(result["solution"], ucb(problem, [0, -1, -1], 16, 151, 25)["solution"])


if __name__ == "__main__":
    unittest.main()
