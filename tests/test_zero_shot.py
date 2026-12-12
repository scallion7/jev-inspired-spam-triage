from pathlib import Path
from tempfile import TemporaryDirectory
import unittest
from unittest.mock import Mock, patch

import numpy as np

from risk_funnel.decision.evaluation import write_jsonl
from scripts.zero_shot import Greedy, ballot_predictions, cohorts, external_scores, parse, quality


ROWS = [dict(id="one", text="hello", sender="unknown", target=[0, 0]),
        dict(id="two", text="subscribe to me", sender="saved", target=[1, 1]),
        dict(id="three", text="hi", sender="blocked", target=[0, 2])]


class Characters:
    eos_token_id = 1
    pad_token_id = 0

    def apply_chat_template(self, messages, **kwargs):
        assert kwargs == dict(tokenize=False, add_generation_prompt=True, enable_thinking=False)
        return messages[0]["content"]

    def encode(self, text, **kwargs):
        return list(map(ord, text))

    def decode(self, tokens, **kwargs):
        return "".join(map(chr, tokens))


class ZeroShotTests(unittest.TestCase):
    def test_free_generation_is_left_padded_and_inspects_only_continuation(self):
        import torch
        model = Mock()
        model.get_input_embeddings.return_value.weight.device = torch.device("cpu")

        def generate(**kwargs):
            tokens, mask = kwargs["input_ids"], kwargs["attention_mask"]
            self.assertFalse(kwargs["do_sample"])
            self.assertEqual(kwargs["max_new_tokens"], 4)
            self.assertNotIn("prefix_allowed_tokens_fn", kwargs)
            self.assertTrue(torch.equal(mask, tokens != 0))
            self.assertTrue(torch.all(mask[:, -1] == 1))
            self.assertTrue(torch.any(mask[:, 0] == 0))
            continuation = torch.tensor([[65, 68, 1, 0], [66, 82, 0, 0], [65, 81, 32, 32]])
            return torch.cat((tokens, continuation), dim=1)

        model.generate.side_effect = generate
        greedy = Greedy(Characters(), 1024)
        output = greedy.generate(model, ROWS)
        self.assertEqual(output, [((0, 0), "AD", True), ((1, 1), "BR", True), ((-1, -1), "AQ  ", False)])
        self.assertEqual(len(greedy.encode(dict(ROWS[0], text="a" * 2000))), 1024)

    def test_strict_format_failures_are_counted_for_both_questions(self):
        for bad in ("", "aq", "A Q", "B", "AD!", "Answer: BQ"):
            self.assertEqual(parse(bad, True), (-1, -1))
        self.assertEqual(parse(" BQ\n", True), (1, 2))
        decisions = [(-1, -1), (-1, -1), (0, 2)]
        reference = np.array([[0, 0], [1, 1], [1, 2]])
        report = quality(ROWS, decisions, reference)
        self.assertEqual((report["format_errors"], report["fp"], report["fn"]), (2, 1, 1))
        for key in ("accuracy", "route_accuracy", "joint_accuracy"):
            self.assertAlmostEqual(report[key], 1 / 3)
        self.assertEqual((report["gained_vs_reference"], report["lost_vs_reference"]), (1, 2))

    def test_restricted_ballot_averages_semantic_probabilities_before_policy(self):
        preds = ballot_predictions(ROWS, [.2, .4, .9], [.7, .9, .0])
        self.assertEqual([p[0] for p in preds], [(0, 0), (1, 1), (0, 2)])
        with self.assertRaises(ValueError):
            ballot_predictions(ROWS, [np.nan, .1, .1], [.1, .1, .1])

    def test_external_decisions_require_complete_one_to_one_ids(self):
        cases = {"test": (ROWS[:1], np.array([[0, 0]]), "t"),
                 "video_holdout": (ROWS[1:], np.array([[0, 0], [0, 2]]), "v")}
        preds = [dict(id="three", risk_label="ham", route_label="quarantine"),
                 dict(id="one", risk_label="ham", route_label="deliver"),
                 dict(id="two", risk_label="spam", route_label="review")]
        with TemporaryDirectory() as temp:
            path = Path(temp) / "external.jsonl"
            write_jsonl(path, preds)
            summary = external_scores(path, cases)["splits"]
            self.assertEqual(summary["test"]["joint_accuracy"], 1.)
            self.assertEqual(summary["video_holdout"]["gained_vs_reference"], 1)
            for invalid in (preds[1:], [*preds, preds[0]], [*preds[1:], dict(preds[0], risk_label="invalid")]):
                write_jsonl(path, invalid)
                with self.assertRaises(ValueError):
                    external_scores(path, cases)

    def test_holdout_checks_reference_identity_before_slicing(self):
        data = Mock(id="data")
        meta = dict(artifact_id="model", dataset_id="data")
        report = dict(artifact_id="model", precision="bf16", predictions_sha256="checksum")
        probs = np.ones((len(ROWS), 5))
        with patch("scripts.zero_shot.canonical", return_value=(report, ROWS, probs)):
            cases = cohorts(data, Path("model"), meta, 1)
            self.assertEqual(len(cases["test"][0]), 1)
            report["artifact_id"] = "changed"
            with self.assertRaises(ValueError):
                cohorts(data, Path("model"), meta, 1)


if __name__ == "__main__":
    unittest.main()
