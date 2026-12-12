import csv
import hashlib
import io
import json
import os
import sys
import tempfile
import unittest
from contextlib import redirect_stderr, redirect_stdout
from pathlib import Path
from unittest.mock import patch
from zipfile import ZipFile

from transformers import BertConfig, BertForPreTraining

from risk_funnel.__main__ import DEFAULT_CONFIG, main
from risk_funnel.corpus import clean, split
from risk_funnel.io import read_json, write_csv, write_json


def cli(*args):
    stdout = io.StringIO()
    with patch.object(sys, "argv", ["risk_funnel", *map(str, args)]), redirect_stdout(stdout):
        main()
    return stdout.getvalue()


class CommandRoundTrip(unittest.TestCase):
    def test_blind_review_to_saved_model_and_budgeted_prediction(self):
        self._round_trip(legacy=True)

    def test_automatic_feedback_never_exports_a_queue(self):
        self._round_trip(legacy=False)

    def _round_trip(self, legacy):
        # Only external assets are substituted. Training, CSV import, routing and reporting are real.
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            lines = []
            for i in range(180):
                tag = chr(97 + i // 26) + chr(97 + i % 26)
                prefix = "spam\tfree offer now" if i % 4 == 0 else "ham\tmeet for coffee"
                lines.append(f"{prefix} {tag}")
            raw = ("\n".join(lines) + "\n").encode()
            archive = root / "fixture.zip"
            with ZipFile(archive, "w") as z:
                z.writestr("SMSSpamCollection", raw)
            weights = root / "base"
            vocab = ["[PAD]", "[UNK]", "[CLS]", "[SEP]", "[MASK]", "meet", "for", "coffee", "free", "offer", "now"]
            config = BertConfig(vocab_size=len(vocab), hidden_size=16, num_attention_heads=2,
                                intermediate_size=24, num_hidden_layers=1, max_position_embeddings=32)
            BertForPreTraining(config).save_pretrained(weights)
            (weights / "vocab.txt").write_text("\n".join(vocab) + "\n")
            cfg = read_json(DEFAULT_CONFIG)
            cfg.update(expert_epochs=1, expert_batch=16, cpu_threads=1, review_size=5, max_tokens=20,
                       benchmark_repeats=1, window=10, budgets=[0., .2], primary_budget=.2)
            config_path, queue, out = root / "config.json", root / "review.csv", root / "run"
            write_json(config_path, cfg)
            common = ("--config", config_path, "--cache", root / "cache")
            with (patch("risk_funnel.__main__.corpus_asset", return_value=archive),
                  patch("risk_funnel.corpus.DATA_SHA", hashlib.sha256(raw).hexdigest()),
                  patch("risk_funnel.__main__.model_assets", return_value=weights),
                  patch.dict(os.environ, {"HF_HUB_OFFLINE": "1", "MPLCONFIGDIR": str(root / "mpl"),
                                          "XDG_CACHE_HOME": str(root / "cache")})):
                if legacy:
                    cli(*common, "review", "--out", queue)
                    with queue.open() as stream:
                        candidates = list(csv.DictReader(stream))
                    self.assertTrue(all(r["review_label"] == "" for r in candidates))
                    for item in candidates[:3]:
                        item["review_label"] = "ham" if item["v0_label"] == "spam" else "spam"
                    write_csv(queue, candidates[0].keys(), candidates)
                    cli(*common, "run", "--out", out, "--reviews", queue)
                    report = read_json(out / "report" / "metrics.json")
                    self.assertEqual(report["feedback"]["source"], "review_csv")
                    self.assertEqual(report["feedback"]["reviewed"], 3)
                    self.assertEqual(report["feedback"]["random_reviewed"], 3)
                    self.assertEqual(sum(report["feedback"]["active_outcomes"].get(k, 0) for k in ("FN","FP")), 3)
                else:
                    cli(*common, "run", "--out", out)
                    report = read_json(out / "report" / "metrics.json")
                    self.assertEqual(report["feedback"]["source"], "uci_label_replay")
                    self.assertEqual(report["feedback"]["reviewed"], cfg["review_size"])
                    self.assertEqual(report["feedback"]["random_reviewed"], cfg["review_size"])
                    self.assertFalse(queue.exists())
                self.assertFalse((out / "review-queue.csv").exists())
                self.assertTrue((out / "report" / "cost-quality.svg").is_file())
                self.assertIn("Verified", cli(*common, "verify", "--run", out))
                for stat, key in ((report["feedback"]["random_outcomes"], "TP"),
                                  (report["funnel"][report["policy"]["primary"]], "estimated_cny_per_10000")):
                    original = stat.copy()
                    stat[key] = stat.get(key, 0) + 1
                    write_json(out / "report" / "metrics.json", report)
                    with self.assertRaises(SystemExit), redirect_stderr(io.StringIO()):
                        cli(*common, "verify", "--run", out)
                    stat.clear()
                    stat.update(original)
                write_json(out / "report" / "metrics.json", report)
                rows = split(clean(lines)[0], cfg["seed"])["test"]
                inputs = root / "test.txt"
                inputs.write_text("\n".join(r.text for r in rows))
                predictions = [json.loads(s) for s in cli(*common, "predict", "--run", out,
                                                          "--input", inputs).splitlines()]
                with (out / "test_predictions.csv").open() as stream:
                    recorded = list(csv.DictReader(stream))
                self.assertEqual(len(predictions), len(recorded))
                self.assertEqual([p["label"] == "spam" for p in predictions],
                                 [r["cap_20pct"] == "1" for r in recorded])
                self.assertEqual([p["stage"] for p in predictions], [r["primary_stage"] for r in recorded])
                self.assertFalse(any(p.name.startswith(".in-progress-") for p in root.iterdir()))
                report["funnel"][report["policy"]["primary"]]["fn"] += 1
                write_json(out / "report" / "metrics.json", report)
                with self.assertRaises(SystemExit), redirect_stderr(io.StringIO()):
                    cli(*common, "verify", "--run", out)
