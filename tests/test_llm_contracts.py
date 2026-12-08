import unittest
from types import SimpleNamespace
from unittest.mock import Mock

import numpy as np

from risk_funnel.decision.data import OPTIONS, PERMUTATIONS, STANDARD
from risk_funnel.llm.evaluate import cascade, evaluation_domain
from risk_funnel.llm.prompt import Codec


class CharacterTokenizer:
    pad_token_id = 0

    def encode(self, text, **kwargs):
        return list(map(ord, text))


class LlmContracts(unittest.TestCase):
    def test_truncation_keeps_all_criteria_and_semantic_readouts_after_permutation(self):
        codec = Codec(CharacterTokenizer(), 1)
        row = dict(sender="unknown", text="first" + "x" * 500 + "last")
        for order in (STANDARD, *PERMUTATIONS):
            prefix, suffix, _ = codec.schema(row["sender"], order)
            codec.max_tokens = len(prefix) + len(suffix) + 9
            tokens, positions = codec.encode(row, order)
            rendered = "".join(map(chr, tokens))
            self.assertIn("firstlast", rendered)
            self.assertEqual(len(tokens), codec.max_tokens)
            first_readout = min(positions)
            for index, (name, criterion) in enumerate(OPTIONS):
                self.assertIn(criterion, rendered[:first_readout])
                self.assertTrue(rendered[:positions[index] + 1].endswith(f"[{name}] score:"))
            self.assertEqual(sorted(range(5), key=positions.__getitem__), list(order[0] + order[1]))

    def test_adapted_model_only_accepts_disjoint_evaluation_sets(self):
        meta = dict(dataset_id="v1", recipe=dict(adapt_comments=True))
        self.assertEqual(evaluation_domain("v1", meta, "test"), "sms")
        self.assertEqual(evaluation_domain("v1", meta, "video_holdout"), "comments")
        for split in ("train", "feedback", "video_support", "video_calibration", "external"):
            with self.assertRaises(ValueError):
                evaluation_domain("v1", meta, split)
        with self.assertRaises(ValueError):
            evaluation_domain("other", meta, "test")

    def test_cascade_only_sends_budgeted_ids_to_the_scorer(self):
        rows = [dict(id=str(i), sender="unknown", text=str(p))
                for i, p in enumerate((.01, .49, .65, .99, .51, .3, .8))]
        fast = SimpleNamespace(scores=lambda texts: np.array(list(map(float, texts))))
        scorer = Mock()
        scorer.scores.side_effect = lambda batch, size: np.zeros((len(batch), 5))
        cfg = dict(window=4, eval_batch_size=2)
        _, count = cascade(rows, fast, scorer, [1, 1], cfg, 0)
        self.assertEqual(count, 0)
        scorer.scores.assert_not_called()
        _, count = cascade(rows, fast, scorer, [1, 1], cfg, .5)
        sent = [r["id"] for call in scorer.scores.call_args_list for r in call.args[0]]
        self.assertEqual(count, 3)
        self.assertEqual(sent, ["1", "2", "4"])
