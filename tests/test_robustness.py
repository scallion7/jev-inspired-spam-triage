from pathlib import Path
from tempfile import TemporaryDirectory
import unittest
from unittest.mock import Mock, patch

import numpy as np

from risk_funnel.io import write_json
from risk_funnel.llm.data import digest
from risk_funnel.llm.robustness import (calibrate, expert_replay, locked_rates, ranking,
                                        routing, stress, target_split)
from risk_funnel.metrics import metrics


def cases(*labels):
    return [dict(id=str(i), target=[label, 0], text="a b c") for i, label in enumerate(labels)]


class AnomalyEvaluation(unittest.TestCase):
    def test_threshold_respects_ties_and_does_not_refit_on_holdout(self):
        rows = cases(0, 0, 0, 0, 1, 1)
        dev = calibrate(rows, [.9, .8, .8, .2, .9, .8], caps=(0, .25, .5))
        self.assertEqual([x["cut"] for x in dev["points"]], [.9, .8, .8])
        self.assertEqual([x["fp"] for x in dev["points"]], [0, 1, 1])
        locked = locked_rates(rows, [1, 1, 1, .2, .9, .8], dev)
        self.assertEqual(locked[1]["fpr"], .75)
        self.assertEqual(locked[1]["recall"], .5)
        self.assertEqual(dev["points"][1]["fpr"], .25)

    def test_reject_bad_cohorts_and_probabilities(self):
        for rows, scores in ((cases(0), [.1]), (cases(1, 0), [np.nan, 0]),
                             (cases(0, 1), [1.5, 0]), (cases(0, 1), [.5])):
            with self.assertRaises(ValueError):
                calibrate(rows, scores)
        with self.assertRaises(ValueError):
            calibrate(cases(1, 0), [.5, .4], caps=(1,))

    def test_ranking_and_directional_high_confidence_errors(self):
        outcome = ranking(cases(1, 0, 1, 0), [.95, .9, .1, .05], .9)
        self.assertAlmostEqual(outcome["average_precision"], (1 + 2 / 3) / 2)
        self.assertEqual(outcome["roc_auc"], .75)
        self.assertEqual(outcome["high_confidence"], dict(fp=1, fn=1, n=4))
        self.assertEqual(ranking(cases(1, 0), [.5, .5], .9)["fn"], 1)

    def test_target_split_order_and_label_independent_purges_siblings(self):
        rows = [dict(id=str(i), family=str(i // 2), target=[i % 2]) for i in range(16)]
        parts = target_split(rows, 17, support=3, calibration=2)
        changed = [dict(r, target=[1 - r["target"][0]]) for r in reversed(rows)]

        def ids(parts):
            return [[r["id"] for r in group] for group in parts]

        self.assertEqual(ids(parts), ids(target_split(changed, 17, support=3, calibration=2)))
        self.assertEqual(list(map(len, parts)), [3, 4, 6])
        families = [{r["family"] for r in g} for g in parts]
        self.assertEqual(sum(map(len, families)), len(set.union(*families)))
        with self.assertRaises(ValueError):
            target_split(rows + [rows[0]], 17, 3, 2)
        with self.assertRaises(ValueError):
            target_split(rows, 17, 5, 3)

    def test_error_coverage_and_partial_window(self):
        sent, info = routing(np.array([True, True, False, True, True]),
                             np.array([.9, .5, .5, .2, .51]), .5, 3)
        np.testing.assert_array_equal(sent, [False, True, False, False, True])
        self.assertEqual((info["errors_reached"], info["errors_left"]), (2, 2))
        self.assertAlmostEqual(info["perfect_expert_accuracy_ceiling"], .6)

    def test_prefix_stress_reports_both_error_transitions(self):
        fast = Mock()
        fast.scores.return_value = np.array([.7, .1, .1])
        result = stress(fast, cases(0, 0, 1), np.array([.1, .9, .1]), words=2)
        fast.scores.assert_called_once_with(["a b"] * 3)
        self.assertEqual((result["fixed"], result["broken"], result["truncated"]), (1, 1, 3))

    def test_expert_checks_development_fingerprint_and_id_order_before_test(self):
        with TemporaryDirectory() as root, patch("risk_funnel.llm.robustness.canonical") as read_test:
            folder = Path(root) / "round-1-validation"
            folder.mkdir()
            meta = dict(artifact_id="abc", dataset_id="d", recipe={"adapt_comments": False})
            counts = dict(meta, validation=metrics([0, 1], [0, 1]))
            write_json(folder / "validation.json", counts)
            data = Mock()
            data.rows.return_value = cases(0, 1)
            scores = dict(meta, precision="bf16", validation=dict(ids=["1", "0"], spam=[.1, .9]))
            for key, error in (("bogus", "Mismatched"), (digest(scores), "Development scores")):
                write_json(folder / "scores-bf16.json", dict(scores, scores_id=key))
                with self.assertRaisesRegex(ValueError, error):
                    expert_replay(Path(root), data, "round-1", meta, .9)
                read_test.assert_not_called()

    def test_quantized_replay_compares_own_calibration_with_frozen_bf16_point(self):
        with TemporaryDirectory() as root, patch("risk_funnel.llm.robustness.canonical") as read_test:
            folder = Path(root) / "round-1-validation"
            folder.mkdir()
            meta = dict(artifact_id="a", dataset_id="d", recipe={"adapt_comments": False})
            write_json(folder / "validation.json", dict(meta, validation=metrics([0, 1], [0, 1])))
            scores = dict(meta, precision="int4", validation=dict(ids=["0", "1"], spam=[.85, .92]))
            write_json(folder / "scores-int4.json", dict(scores, scores_id=digest(scores)))
            data = Mock()
            rows = data.rows.return_value = cases(0, 1)
            probs = np.array([[.4, .6], [.2, .8]])
            read_test.return_value = (dict(meta, precision="int4", predictions_sha256="p"), rows, probs)
            bf16 = {s: dict(calibration=calibrate(rows, [.4, .9])) for s in ("test", "video_holdout")}
            result = expert_replay(Path(root), data, "round-1", meta, .9, "int4", bf16)
            self.assertEqual(result["test"]["locked"][0]["recall"], 0)
            self.assertEqual(result["test"]["locked_from_bf16"][0]["recall"], 1)
            self.assertEqual(result["video_holdout"]["calibrated_on"], "validation")
            self.assertEqual(read_test.call_args_list[0].args[0].name, "int4-test")


class AdaptedCascade(unittest.TestCase):
    def test_expert_trace_rejects_unknown_ids_duplicates_and_bad_distributions(self):
        from scripts.adapted_cascade import replay
        rows = cases(0, 1, 0)
        mask = np.array([True, False, True])
        before = np.tile([.8, .2, .8, 0., .2], (3, 1))
        trace = [dict(id=str(i), probabilities=[.1, .9, 0., 0., 1.]) for i in (0, 2)]
        after = replay(rows, before, mask, trace)
        np.testing.assert_allclose(after[:, 1], [.9, .2, .9])
        np.testing.assert_allclose(before[:, 1], [.2, .2, .2])
        for bad in (trace[:1], trace[::-1], [trace[0]] * 2, [trace[0], dict(trace[1], id="1")]):
            with self.assertRaisesRegex(ValueError, "expert IDs"):
                replay(rows, before, mask, bad)
        for p in ([.1, .1, 0, 0, 1], [0., 1., 0., 0., .9], [np.nan] * 5, [.1, .9]):
            with self.assertRaisesRegex(ValueError, "probability"):
                replay(rows, before, mask, [dict(trace[0], probabilities=p), trace[1]])

    def test_cascade_replay_counts_fixed_and_regressed_without_routing_holdout_labels(self):
        from risk_funnel.decision.evaluation import policy_probabilities
        from scripts.adapted_cascade import capture, summarize
        rows = [dict(id=str(i), family=str(i), text=str(i), sender="unknown", target=[y, 2*y])
                for i, y in enumerate((0, 1, 1, 0, 1))]
        fast = Mock()
        scores = np.array([.05, .48, .9, .48, .3])
        fast.scores.side_effect = lambda texts: scores[list(map(int, texts))]
        before = policy_probabilities(np.column_stack((1 - scores, scores)), ["unknown"] * 5)
        expert = Mock(meta=dict(temperatures={"sms": [1., 1.]}))
        expert.scores.return_value = np.array([[0., 1., .1, .1, 1.]])
        mask = np.array([False, True, False, True, False])
        arms = {"0": (fast, before, mask)}
        captures = capture(rows, arms, dict(window=2, batch_size=4, budget=.5), expert, lambda: None)
        self.assertEqual([item["id"] for item in captures["0"]["trace"]], ["1", "3"])
        self.assertEqual(expert.scores.call_count, 2)
        changes = summarize(rows, arms, captures, 42)["0"]["changes"]
        self.assertEqual(changes["joint"], dict(fixed=1, regressed=1, still_wrong=1, still_correct=2))
        with self.assertRaisesRegex(ValueError, "Incomplete"):
            summarize(rows, arms, {}, 42)

    def test_custom_run_verifies_zero_budget_locally_and_rejects_changed_metrics(self):
        from risk_funnel.decision.evaluation import policy_probabilities
        from risk_funnel.io import read_json
        from scripts import adapted_cascade
        rows = [dict(id=str(i), family=str(i), text=str(i), sender="unknown", target=[y, y * 2])
                for i, y in enumerate((0, 1))]
        fast = Mock()
        fast.scores.return_value = np.array([.1, .8])
        before = policy_probabilities(np.array([[.9, .1], [.2, .8]]), ["unknown"] * 2)
        inputs = (None, dict(window=8, batch_size=3, seed=5, budget=0), rows,
                  {"0": (fast, before, np.zeros(2, dtype=bool))})
        with (TemporaryDirectory() as root, patch("builtins.print"),
              patch.object(adapted_cascade, "prepare", return_value=inputs)):
            def run(mode):
                with patch("sys.argv", ["adapted_cascade", "--run", root, mode]):
                    adapted_cascade.main()
            run("--save")
            run("--verify")
            path = Path(root) / "adapted-cascade.json"
            report = read_json(path)
            self.assertEqual(report["captures"]["0"]["trace"], [])
            report["summary"]["0"]["cascade"]["f1"] = 0
            report.pop("trace_id")
            write_json(path, dict(report, trace_id=digest(report)))
            with self.assertRaisesRegex(ValueError, "metrics mismatch"):
                run("--verify")
