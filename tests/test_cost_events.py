import argparse
from datetime import datetime, timedelta, timezone
import json
import os
import subprocess
import sys
from threading import Thread
from pathlib import Path
from tempfile import TemporaryDirectory
import unittest
from unittest.mock import Mock, patch

import numpy as np

from risk_funnel.decision.evaluation import read_jsonl, write_jsonl
from risk_funnel.decision.revision_data import fingerprint
from risk_funnel.io import write_json
from risk_funnel.llm.cost import Scenario, development, policy_mask, recall_front, replay, run, search
from risk_funnel.llm.data import digest
from risk_funnel.llm.events import EventLog, analyse, incoming_rows, instant, select


PROFILE = dict(fast_per_row=.01, expert_per_row=.20, warm_gib=12.)


class CostTests(unittest.TestCase):
    def test_recall_selection_prioritizes_misses_and_keeps_guards(self):
        y = np.array([0, 0, 1, 1])
        scores = np.array([.1, .35, .3, .9])
        def choose(max_fpr):
            scenario = Scenario(max_fpr=max_fpr, min_recall=.5, min_precision=.5, fn_cny=0.)
            return search(y, scores, {"bf16": scores}, {"bf16": PROFILE}, [0], 4, [.25, .5],
                          scenario, recall_priority=True)[0]
        self.assertEqual(choose(.5)["metrics"]["fn"], 0)
        self.assertEqual(choose(.1)["metrics"]["fp"], 0)
        self.assertEqual(choose(.1)["metrics"]["fn"], 1)
        data = Mock()
        with patch("risk_funnel.llm.cost.FastModel.fit"):
            data.rows.return_value = []
            recall_front(data, 42)
        data.rows.assert_called_once_with("train")

    def test_admission_does_not_follow_lower_decision_threshold(self):
        scores = [.1, .22, .45, .61, .95]
        policy = dict(fast_cut=.25, budget=1, window=5, radius=.2, recall_priority=True)
        self.assertEqual(policy_mask(scores, policy).tolist(), [False, False, True, True, False])

    def test_constraints_and_error_price_can_change_winner(self):
        y = np.array([0, 1, 0, 1])
        fast = np.array([.01, .49, .03, .98])
        expert = np.array([.1, .8, .1, .9])
        def choose(**kwargs):
            scenario = Scenario(max_budget=1., min_recall=.5, cny_per_hour=3600., **kwargs)
            return search(y, fast, {"bf16": expert}, {"bf16": PROFILE}, [0, .5, 1], 4, [.5], scenario)[0]
        self.assertEqual(choose(fn_cny=.1)["policy"]["budget"], 0)
        winner = choose(fn_cny=1.)
        self.assertEqual(winner["policy"]["budget"], .5)
        self.assertEqual(winner["metrics"]["calls"], 1)
        self.assertAlmostEqual(winner["metrics"]["total_cny_per_10k"], 600)
        self.assertEqual(choose(fn_cny=1., max_gib=10.)["policy"]["budget"], 0)
        with self.assertRaisesRegex(ValueError, "No validation policy"):
            search(y, fast, {"bf16": expert}, {"bf16": PROFILE}, [0, 1], 4, [.5], Scenario())
        for price in (-1., float("nan"), float("inf")):
            with self.assertRaises(ValueError):
                Scenario(fp_cny=price)

    def test_price_exploration_never_opens_test_or_writes_policy(self):
        cfg = dict(budgets=[0., 1.], window=2)
        model = dict(dataset_id="d", files={"fast/vocabulary.json":"a","fast/weights.npz":"a"})
        dev = [dict(text="x",target=[0,0]), dict(text="y",target=[1,1])]
        scores = np.array([.1,.9])
        args = argparse.Namespace(data=Path("d"), model=Path("model"), config=None, precision=["bf16"],
                                  cuts=[.5], validation_only=True, **vars(Scenario()))
        with (patch("risk_funnel.llm.cost.Dataset", return_value=Mock(id="d")) as data,
              patch("risk_funnel.llm.cost.model_record", return_value=model),
              patch("risk_funnel.llm.cost.fingerprint", return_value="a"),
              patch("risk_funnel.llm.cost.config", return_value=cfg),
              patch("risk_funnel.llm.cost.FastModel.load") as fast,
              patch("risk_funnel.llm.cost.development", return_value=(
                  dev, {"bf16": scores}, {"bf16": PROFILE}, {}, {})),
              patch("risk_funnel.llm.cost.write_json") as write,
              patch("risk_funnel.llm.cost.canonical") as test, patch("builtins.print")):
            fast.return_value.scores.return_value = scores
            run(args)
            data.return_value.rows.assert_not_called()
            test.assert_not_called()
            write.assert_not_called()

    def test_locked_policy_counts_overrides_without_reranking(self):
        rows = [dict(target=[0,0], sender="unknown"), dict(target=[1,2], sender="unknown")]
        fast, expert = np.array([.3, .9]), np.array([.7, .4])
        policy = dict(budget=1, window=2, fast_cut=.5, expert_cut=.5, radius=1.)
        result = replay(rows, fast, expert, policy, PROFILE, Scenario())
        self.assertEqual([result[k] for k in ("introduced", "wrong_deliver", "wrong_quarantine")], [2, 1, 1])
        self.assertIn("recall", result["violated"])
        self.assertEqual(result["route_counts"], [1, 0, 1])

    def test_corrupt_or_misordered_development_rows_are_rejected(self):
        with TemporaryDirectory() as temp:
            path = Path(temp) / "a-validation"
            path.mkdir()
            data = Mock(id="d")
            data.rows.return_value = [dict(id="x"), dict(id="y")]
            scores = dict(dataset_id="d", artifact_id="m", device="gpu", uuid="1", torch="t", cuda="c",
                          precision="bf16", batch_size=4, validation=dict(ids=["x","y"], spam=[.2,.9],
                          fast_seconds=1., expert_seconds=2., peak_bytes=4))
            args = data, path.parent / "a", ["bf16"], dict(artifact_id="m")
            for ids, valid in ((["x", "y"], True), (["y", "x"], False)):
                scores["validation"]["ids"] = ids
                write_json(path / "scores-bf16.json", dict(scores, scores_id=digest(scores)))
                if valid:
                    self.assertEqual(development(*args)[2]["bf16"]["expert_per_row"], 1.)
                else:
                    with self.assertRaises(ValueError):
                        development(*args)


class EventTests(unittest.TestCase):
    @patch("risk_funnel.llm.events.external_reserve", return_value=([], "reserved"))
    def test_automatic_consensus_and_integrity_across_time_intervals(self, reserve):
        meta = dict(artifact_id="m", dataset_id="d")
        data = Mock(id="d")
        data.rows.return_value = [{"text": "reserved sample"}]
        with TemporaryDirectory() as folder:
            root = Path(folder)
            log = EventLog(root / "events.jsonl", meta)
            for text in ("a new message", "reserved sample!", "a new message", "different", "future"):
                log.record(text, "saved", "sms", "ham", "deliver", text == "different", "bf16")
            records = read_jsonl(log.path)
            for i, record in enumerate(records):
                record["time"] = f"2026-01-0{i+1}T00:00:00Z"
            write_jsonl(log.path, records)
            self.assertEqual(log.path.stat().st_mode & 0o077, 0)
            start, stop = instant(records[0]["time"]), instant(records[-1]["time"])
            rows, filters = select(records, data, meta, start, stop, 1.)
            self.assertEqual([r["text"] for r in rows], ["a new message", "different"])
            self.assertEqual(filters, {"expert": 1, "sampled_fast": 1, "duplicate_or_reserved": 2})
            self.assertEqual(select(records, data, meta, start, stop, 0.)[0], rows[1:])
            self.assertEqual(select(records, data, meta, start + timedelta(days=1), stop, 1.)[0], rows[1:])
            self.assertEqual(select(records, data, meta, start, stop, 1., ["different"])[0], rows[:1])
            with self.assertRaisesRegex(ValueError, "single operating policy"):
                select([records[0], dict(records[3], operating_policy="new")], data, meta, start, stop, 1.)
            judges = {"teacher": "p", "reviewer": "q"}
            for role, base in judges.items():
                path = root / role
                path.mkdir()
                pairs = [(.9, .9), (.9, .9) if role == "teacher" else (.1, .1)]
                write_jsonl(path / "votes.jsonl", [dict(id=r["id"], spam_ab=a, spam_ba=b, spam=(a+b)/2)
                                                   for r, (a, b) in zip(rows, pairs)])
                write_json(path / "manifest.json", dict(role=role, base=base, rows=2,
                           sha256=fingerprint(path / "votes.jsonl"), dataset_id=digest(["d","m",rows])))
            audit, admitted = analyse(rows, data, meta, root, .7, judges)
            self.assertEqual(audit["counts"], {"fast_disagreement": 1, "consensus": 1, "disagree": 1})
            self.assertEqual(admitted[0]["target"], [1, 1])
            info = dict(**meta, start=start.isoformat(), stop=stop.isoformat(), fast_fraction=1.,
                        threshold=.7, judges=judges, external_reserve="reserved", cache=".", journal=log.path.name, filters=filters, audit=audit)
            dest = root / "feedback.json"
            write_json(dest, dict(info, feedback_id=digest(info)))
            self.assertEqual(incoming_rows(dest, data, meta), admitted)
            records[0]["text"] = "tampered"
            write_jsonl(log.path, records)
            with self.assertRaises(ValueError):
                incoming_rows(dest, data, meta)

    @unittest.skipUnless(os.environ.get("RUN_JUDGE_SMOKE") == "1", "uses the cached 27B and 3B judges")
    def test_http_to_real_teacher_and_fast_update(self):
        from risk_funnel.llm import serving
        from risk_funnel.io import read_json
        from scripts.benchmark_cascade import request

        parser = argparse.ArgumentParser()
        serving.arguments(parser)
        cfg = ["--model", "runs/gpu2/governed-9b-adapted", "--data", "runs/gpu2/data"]
        data, meta, opts = serving.load(parser.parse_args(cfg + ["--budget", "0"]))
        messages = ["We left your spare notebook on the garden table after lunch.",
                    "Congratulations! Claim your free cash prize now, text WIN to 12345!",
                    "Can you bring the blue folder to our weekly group meeting tomorrow?"]
        with TemporaryDirectory() as temp:
            work = Path(temp)
            start = datetime.now(timezone.utc)
            opts["events"] = EventLog(work / "incoming.jsonl", meta, opts["policy"].parameters())
            with serving.Cascade(**opts) as app, serving.server(app, 0) as httpd:
                thread = Thread(target=httpd.serve_forever, kwargs={"poll_interval": .05})
                thread.start()
                try:
                    ids = [request(httpd.server_port, json.dumps(dict(text=t, sender="unknown")).encode())
                           ["request_id"] for t in messages + [messages[0], data.rows("test")[0]["text"]]]
                    self.assertEqual(len(set(ids)), 5)
                finally:
                    httpd.shutdown()
                    thread.join()
            stop = datetime.now(timezone.utc)
            subprocess.run([sys.executable, "-m", "risk_funnel.llm.events", *cfg, "--events", str(opts["events"].path),
                            "--start", start.isoformat(), "--stop", stop.isoformat(), "--fast-fraction", "1",
                            "--judge-memory-gib", "2", "--out", str(work / "cohort")], check=True)
            result = work / "cohort/feedback.json"
            self.assertEqual(read_json(result)["filters"], {"sampled_fast":3, "duplicate_or_reserved":2})
            rows = incoming_rows(result, data, meta)
            subprocess.run([sys.executable, "-m", "risk_funnel.llm.fast_update", *cfg, "--incoming", str(result),
                            "--out", str(work / "candidate")], check=True)
            self.assertEqual(read_json(work / "candidate/selection.json")["admitted"], len(rows))

    def test_empty_pool_skips_voting_and_time_must_be_explicit(self):
        with self.assertRaises(ValueError):
            instant("2026-05-01")
        with patch("risk_funnel.llm.events.vote") as vote:
            _, rows = analyse([], Mock(id="d"), {"artifact_id":"x"}, None, .7,
                              dict(teacher="t", reviewer="r"), generate=True)
            self.assertEqual(rows, [])
            vote.assert_not_called()


if __name__ == "__main__":
    unittest.main()
