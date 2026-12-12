import unittest
from importlib.util import find_spec
from pathlib import Path
from tempfile import TemporaryDirectory
from types import SimpleNamespace
from unittest.mock import patch

import numpy as np

from risk_funnel.decision.data import VERSION
from risk_funnel.decision.evaluation import read_jsonl, write_jsonl
from risk_funnel.decision.revision_data import fingerprint
from risk_funnel.fast import FastModel, vectorizer
from risk_funnel.io import write_json
from risk_funnel.llm.data import digest, manifest_for, seal
from risk_funnel.llm.fast_update import adapt, feedback_rows, run, validate


def row(key, text, label):
    return dict(id=key, family=key, text=text, target=[label, 2 * label], sender="unknown")


def initial():
    features = vectorizer()
    features.fit(["prize", "home"] * 2)
    return FastModel(features, np.zeros(len(features.vocabulary_)), -.1)


class FastUpdateTests(unittest.TestCase):
    def test_fixed_vocabulary_update_uses_consensus_only_and_rejects_domain_regression(self):
        model = initial()
        incoming = [dict(row("a", "prize now", 1), source_target=[0, 0], routed=False),
                    dict(row("b", "absent", 0), source_target=[1, 2], routed=True)]
        updated, used, active = adapt(model, incoming, .2)
        self.assertEqual((used, active), (incoming[:1], 1))
        self.assertTrue(np.all(model.coefficients == 0))
        self.assertGreater(updated.scores(["prize"])[0], .5)
        self.assertEqual(updated.scores(["home"])[0], model.scores(["home"])[0])
        sms = [row("p", "prize", 1), row("n", "home", 0)]
        video = [row("q", "prize", 0), row("o", "home", 1)]
        report, accepted = validate(model, updated, dict(validation=sms, video_calibration=video), .5)
        self.assertFalse(accepted)
        self.assertEqual(report["video_calibration"]["regressed"], 1)
        self.assertEqual(report["validation"]["fixed"], 1)
        for p in (0., -1., np.nan, np.inf):
            with self.assertRaises(ValueError):
                adapt(model, incoming, p)

    @patch("risk_funnel.llm.fast_update.load_ledger")
    def test_archived_feedback_requires_matching_first_round_and_filters_unresolved_rows(self, load):
        data = SimpleNamespace(rows=lambda name: [row("a", "prize", 0), row("b", "home", 1)])
        args = SimpleNamespace(incoming=None, governance=Path("ledger"))
        load.return_value = ({"a": dict(final_label="spam"), "b": dict(final_label="")}, "signature")
        meta = dict(labels_id="signature", parent_artifact=None, recipe={})
        selected = feedback_rows(args, data, meta)
        self.assertEqual([r["id"] for r in selected], ["a"])
        self.assertEqual(selected[0]["source_target"], [0, 0])
        self.assertEqual(selected[0]["target"], [1, 2])
        for invalid in (dict(meta, parent_artifact="prev"), dict(meta, labels_id="other")):
            with self.assertRaisesRegex(ValueError, "matching first-round"):
                feedback_rows(args, data, invalid)

    def test_selection_links_weights_and_chains_without_reusing_ids(self):
        with TemporaryDirectory() as temp, patch("risk_funnel.llm.fast_update.incoming_rows") as events:
            root = Path(temp)
            base = root / "base"
            base.mkdir()
            for folder in ("tokenizer", "adapter"):
                (base / folder).mkdir()
                (base / folder / "payload").write_bytes(b"shared")
            (base / "head.safetensors").write_bytes(b"shared")
            initial().save(base / "fast")
            splits = {}
            for split, rows in (("train", [row("old", "old", 0)]), ("feedback", []),
                                ("validation", [row("v1", "prize", 1), row("v2", "home", 0)])):
                path = root / f"{split}.jsonl"
                write_jsonl(path, rows)
                splits[split] = dict(sha256=fingerprint(path), count=len(rows))
            info = dict(policy=VERSION, splits=splits)
            write_json(root / "manifest.json", dict(info, dataset_id=digest(info)))
            write_jsonl(base / "training-ids.jsonl", [dict(id="old", target=[0, 0], source="sms_train")])
            seal(base, dict(dataset_id=digest(info), labels_id="public", base={}, max_tokens=40,
                            recipe=dict(adapt_comments=False, seed=42, distill_weight=0.),
                            parameters=1, parent_artifact=None, sizes={"sms_train": 1}, temperatures={"sms": [1, 1]}))
            args = SimpleNamespace(data=root, model=base, out=root / "updated", incoming=root / "feedback.json",
                                   penalty=.2, fast_cut=.5)
            events.return_value = []
            skipped = run(SimpleNamespace(**{**vars(args), "out": root / "empty"}))
            self.assertFalse(skipped["accepted"])
            self.assertFalse((root / "empty" / "model").exists())
            events.return_value = [dict(row("live", "prize now", 1), source_target=[0, 0], routed=False),
                                   dict(row("oov", "unseen", 0), source_target=[1, 2], routed=True)]
            report = run(args)
            self.assertEqual(run(args), report)
            self.assertTrue(report["accepted"])
            self.assertEqual(report["disagreements"], dict(served_fast=1, served_expert=1, fast_replay=1))
            self.assertEqual(report["no_known_features"], 1)
            winner = args.out / report["selected"]
            self.assertEqual(manifest_for(winner)["parent_artifact"], manifest_for(base)["artifact_id"])
            self.assertEqual(manifest_for(winner)["artifact_id"], report["artifact_id"])
            self.assertEqual([r["id"] for r in read_jsonl(winner / "training-ids.jsonl")], ["old", "live"])
            for name in ("head.safetensors", "adapter", "tokenizer", "fast/vocabulary.json"):
                self.assertEqual((winner / name).resolve(), base / name)
            self.assertGreater(FastModel.load(winner / "fast").scores(["prize"])[0], .5)
            args.model, args.out = winner, root / "next"
            with self.assertRaisesRegex(ValueError, "previously used"):
                run(args)
            events.return_value = [dict(row("other", "prize again", 0), source_target=[1, 2], routed=False)]
            fallback = run(args)
            self.assertFalse(fallback["accepted"])
            self.assertEqual((args.out / fallback["selected"]).resolve(), winner)
            self.assertFalse((args.out / "model").exists())
            if find_spec("peft"):
                from risk_funnel.llm.feedback import Replay
                args.governance, args.rounds, args.batch_size, args.head_steps, args.update = None, 1, 2, 8, "head"
                with patch("risk_funnel.llm.events.incoming_rows", return_value=events.return_value):
                    replay = Replay(args, dict(high_confidence=.9, feedback_limit=1))
                    self.assertEqual(replay.blocks, [events.return_value])
            (winner / "fast" / "weights.npz").write_bytes(b"changed")
            with self.assertRaisesRegex(ValueError, "differ"):
                run(args)
