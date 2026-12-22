import unittest
from importlib.util import find_spec
from pathlib import Path
from tempfile import TemporaryDirectory
from types import SimpleNamespace
from unittest.mock import Mock, patch

import numpy as np

from risk_funnel.decision.data import VERSION
from risk_funnel.decision.evaluation import read_jsonl, write_jsonl
from risk_funnel.decision.revision_data import fingerprint
from risk_funnel.io import read_json, write_json
from risk_funnel.llm.feedback import (ARMS, Replay, decode_decisions, digest, disjoint,
                                      encode_decisions, restore_decisions, run, sample, shards, transitions)
from scripts.verify_study import check_decisions, direct_decisions


def case(key, family=None):
    return dict(id=key, family=family or key, sender="unknown", text=key, target=[0, 0])


class FeedbackTests(unittest.TestCase):
    def test_resume_requires_matching_aggregates_before_adding_decisions(self):
        record = dict(metrics={"test": 1}, changes={})
        study = dict(rounds=[], models={"base": record})
        engine = Mock(initial="base")
        engine.evaluate.return_value = dict(record, metrics={"test": 2}, decisions={"test": "2"})
        with self.assertRaisesRegex(ValueError, "different feedback decisions"):
            restore_decisions(engine, study)
        self.assertNotIn("decisions", record)
        engine.evaluate.return_value = dict(record, decisions={"test": "0"})
        self.assertTrue(restore_decisions(engine, study))
        self.assertEqual(record["decisions"], {"test": "0"})
        self.assertFalse(restore_decisions(engine, study))

    def test_decision_replay_detects_invalid_and_changed_predictions(self):
        p = decode_decisions("012345", 6)
        self.assertEqual(encode_decisions(p), "012345")
        for bad in ("01234", "012346", "0123x5", None):
            with self.assertRaises(ValueError):
                decode_decisions(bad, 6)
        rows = [case("a"), case("b")]
        engine = Mock()
        engine.predict.return_value = p[:2]
        record = Replay.evaluate(engine, "base", {"test": rows})
        check_decisions({"base": record}, {"base": None}, {"test": rows})
        record["decisions"]["test"] = "00"
        with self.assertRaises(ValueError):
            check_decisions({"base": record}, {"base": None}, {"test": rows})
        direct = dict(changed_decisions={"b": [1, 0]}, joint_accuracy=.5, risk_accuracy=.5)
        direct_decisions(direct, rows, p[:2])
        for change in ({}, {"c": [1, 0]}, {"b": [0, 1]}, {"a": [1, 3]}):
            with self.assertRaises(ValueError):
                direct_decisions(dict(direct, changed_decisions=change), rows, p[:2])

    def test_controls_keep_one_example_per_family_and_never_reuse_a_shard(self):
        rows = [case("high"), case("similar", "high"), case("border"), case("route")]
        p = np.array([[.01, .99, .5, .3, .2], [.1, .9, .5, .3, .2],
                      [.51, .49, .5, .3, .2], [.8, .2, .15, .8, .05]])
        self.assertEqual(sample(rows, p, "badcase", 5, .9, 42)["selected"], ["high", "route"])
        self.assertEqual(sample(rows, p, "high_confidence", 5, .9, 42)["selected"], ["high"])
        self.assertEqual(sample(rows, p, "uncertainty", 1, .9, 42)["selected"], ["border"])
        self.assertEqual(sample(rows, p, "random", 2, .9, 42), sample(rows, p, "random", 2, .9, 42))
        fresh = [case(k) for k in ("z", "a", "b")]
        self.assertEqual(shards(fresh, 2, 42, chronological=True), [fresh[:2], fresh[2:]])
        with self.assertRaisesRegex(ValueError, "one row per family"):
            shards(rows, 2, 42, chronological=True)
        blocks = shards(rows, 3, 42)
        self.assertEqual(sum(map(len, blocks)), len(rows))
        disjoint(*blocks)
        with self.assertRaisesRegex(ValueError, "Overlapping"):
            disjoint(rows[:1], rows[1:])
        with self.assertRaisesRegex(ValueError, "Overlapping"):
            disjoint(rows, [case("border", "different")])
        change = transitions(rows, p, p[::-1])
        self.assertEqual(change["joint"], dict(fixed=1, regressed=1, still_wrong=2, still_correct=0))

    def test_rollback_and_lock_before_test(self):
        with TemporaryDirectory() as temp:
            out = Path(temp)
            engine = Mock(initial="first", settings=dict(artifact_id="base", limit=5, seed=42,
                          high_confidence=.9, admitted=3, update="head"), holdout_names=["test"], reserved=[])
            engine.blocks = [[case(k)] for k in ("a", "b", "c")]
            engine.predict.return_value = np.array([[.01, .99, .05, .05, .9]])
            engine.fit.side_effect = lambda parent, split, rows, selected: (selected[0], selected[0])
            accuracy = {"first": .5, "a": .9, "b": .6, "c": .9}
            engine.evaluate.side_effect = lambda key, *_: dict(metrics={"validation": {"joint_accuracy": accuracy[key]}})

            def test_rows(name):
                self.assertEqual(read_json(out / "study.json")["selected"], "a")
                return [case("test")]
            engine.data.rows.side_effect = test_rows
            report = run(engine, out, True)
            self.assertEqual(report["incumbents"], dict.fromkeys(ARMS, "a"))
            self.assertEqual(set(report["holdouts"]), {"first", "a", "b", "c"})
            for arm in ARMS:
                self.assertEqual([r["arms"][arm]["parent"] for r in report["rounds"]], ["first", "a", "a"])
                self.assertEqual([r["arms"][arm]["accepted"] for r in report["rounds"]], [True, False, False])
            engine.data.rows.assert_called_once_with("test")
            engine.settings["seed"] = 43
            with self.assertRaisesRegex(ValueError, "different settings"):
                run(engine, out, False)

    def test_no_admissions_no_training_or_inference(self):
        with TemporaryDirectory() as temp:
            engine = Mock(initial="first", settings=dict(artifact_id="base", limit=2, seed=42,
                          high_confidence=.9, admitted=0), blocks=shards([], 2, 42))
            engine.predict.return_value = np.empty((0, 5))
            report = run(engine, Path(temp), False)
            self.assertEqual(report["selected"], "first")
            engine.fit.assert_not_called()
            engine.evaluate.assert_not_called()
            engine.data.rows.assert_not_called()

    @unittest.skipUnless(find_spec("peft"), "LLM checkpoint dependencies required")
    def test_head_update_uses_shared_model_files_and_resumes_without_forward_passes(self):
        import torch
        from safetensors.torch import save_file
        from risk_funnel.llm.model import manifest_for, seal
        with TemporaryDirectory() as temp:
            root = Path(temp)
            base = root / "student"
            base.mkdir()
            for name in ("adapter", "tokenizer", "fast"):
                directory = base / name
                directory.mkdir()
                (directory / "params").write_bytes(b"shared")
            save_file({"weight": torch.tensor([[1.]])}, str(base / "head.safetensors"))
            splits = {}
            for key in ("train", "validation", "feedback", "test"):
                file = root / (key + ".jsonl")
                write_jsonl(file, [case(key)])
                splits[key] = dict(sha256=fingerprint(file), count=1)
            info = dict(policy=VERSION, splits=splits)
            write_json(root / "manifest.json", dict(info, dataset_id=digest(info)))
            write_jsonl(base / "training-ids.jsonl", [dict(id="train", target=[0, 0], source="sms_train")])
            seal(base, dict(dataset_id=digest(info), labels_id="public", base={}, max_tokens=40,
                            recipe=dict(adapt_comments=False, seed=42, distill_weight=0., learning_rate=1.5),
                            parameters=50, parent_artifact=None, sizes={"sms_train": 1}, temperatures={"sms": [1, 1]}))

            class Runtime:
                def __init__(self, path):
                    head = torch.nn.Linear(1, 1, bias=False)
                    head.weight.data.fill_(1.)
                    self.model = SimpleNamespace(head=head)

                @torch.inference_mode()
                def scores(self, rows, batch_size):
                    x = torch.tensor([[[-3.], [3.], [-3.], [0.], [3.]]])
                    return self.model.head(x).squeeze(-1).numpy()

            args = SimpleNamespace(model=base, data=root, governance=None, incoming=None, rounds=1, head_steps=1,
                                   update="head", batch_size=1, out=root / "feedback")
            cfg = dict(feedback_limit=1, high_confidence=.9)
            with patch("risk_funnel.llm.model.Runtime", Runtime):
                report = run(Replay(args, cfg), args.out, True)
            self.assertEqual(len(report["models"]), 2)
            winner = args.out / report["selected"]
            self.assertEqual(manifest_for(winner)["sizes"]["sms_feedback"], 1)
            self.assertEqual((winner / "adapter").resolve(), base / "adapter")
            self.assertEqual([r["id"] for r in read_jsonl(winner / "training-ids.jsonl")], ["train", "feedback"])
            self.assertEqual(report["holdouts"][winner.name]["changes"]["test"]["joint"]["fixed"], 1)
            with patch("risk_funnel.llm.model.Runtime") as runtime:
                self.assertEqual(run(Replay(args, cfg), args.out, True), report)
                runtime.assert_not_called()
            chained = SimpleNamespace(**{**vars(args), "model": winner, "incoming": root / "events.json",
                                         "out": root / "live"})
            with patch("risk_funnel.llm.events.incoming_rows", return_value=[case("later")]):
                self.assertEqual(Replay(chained, cfg).blocks, [[case("later")]])
            with patch("risk_funnel.llm.events.incoming_rows", return_value=[case("feedback")]):
                with self.assertRaisesRegex(ValueError, "previous training interval"):
                    Replay(chained, cfg)
            with self.assertRaisesRegex(ValueError, "first-round"):
                Replay(SimpleNamespace(**{**vars(args), "model": winner}), cfg)
            (winner / "head.safetensors").write_bytes(b"changed")
            with self.assertRaisesRegex(ValueError, "differ"):
                run(Replay(args, cfg), args.out, True)

    @unittest.skipUnless(find_spec("peft"), "LoRA training dependencies required")
    def test_lora_training_only_accepts_prior_accepted_and_fresh_feedback(self):
        from risk_funnel.llm.train import load_feedback
        recipe = dict(adapt_comments=True)
        meta = dict(recipe=recipe, labels_id="labels", base={"model": "base"})
        with TemporaryDirectory() as temp:
            root = Path(temp)
            replay = Replay.__new__(Replay)
            replay.meta, replay.data = meta, SimpleNamespace(id="dataset")
            replay.args = SimpleNamespace(data=root, governance=root, out=root, batch_size=3)
            selected = ["accepted", "fresh"]
            pool = [case(k) for k in ("rolled_back", *selected)]

            def inspect(args, cfg):
                admitted, base, parent = load_feedback(args.feedback, replay.data, "labels", recipe, pool)
                self.assertEqual([r["id"] for r in admitted], selected)
                self.assertEqual(base, meta["base"])
                self.assertEqual(parent, "incumbent")
                self.assertTrue(args.adapt_comments)
                self.assertEqual(cfg["eval_batch_size"], 3)

            with patch("risk_funnel.llm.train.train", side_effect=inspect):
                replay.fit_lora(root / "candidate", "incumbent", selected)
                with self.assertRaisesRegex(ValueError, "admitted"):
                    replay.fit_lora(root / "invalid", "incumbent", ["test"])
            self.assertFalse(list(root.iterdir()))
