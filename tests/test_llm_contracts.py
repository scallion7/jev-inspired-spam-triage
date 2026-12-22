import unittest
from importlib.util import find_spec
from pathlib import Path
from tempfile import TemporaryDirectory
from types import SimpleNamespace
from unittest.mock import Mock, patch

import numpy as np

from risk_funnel.decision.data import OPTIONS, PERMUTATIONS, STANDARD, VERSION
from risk_funnel.decision.evaluation import write_jsonl
from risk_funnel.decision.revision_data import fingerprint
from risk_funnel.io import read_json, write_json
from risk_funnel.llm.__main__ import main
from risk_funnel.llm.data import Dataset, digest, labelled
from risk_funnel.llm.labels import ballot_directory, ballot_prefix, load_ledger
from risk_funnel.llm.evaluate import cascade, evaluation_domain
from risk_funnel.llm.prompt import Codec


class CharacterTokenizer:
    pad_token_id = 0

    def encode(self, text, **kwargs):
        return list(map(ord, text))


class LlmContracts(unittest.TestCase):
    def test_stream_layer_replays_parameters_and_buffers_without_replacing_them(self):
        import torch
        from risk_funnel.llm.offload import _StreamLayer

        class Block(torch.nn.Module):
            def __init__(self):
                super().__init__()
                self.projection = torch.nn.Linear(4, 2)
                self.register_buffer("offset", torch.arange(2))

            def forward(self, hidden, *, scale):
                return self.projection(hidden) * scale + self.offset

        layer = Block().eval()
        wrapper = _StreamLayer(layer)
        x = torch.ones(3, 4)
        before = layer.projection.weight
        with torch.inference_mode():
            expected = layer(x, scale=2)
            torch.testing.assert_close(wrapper(x, scale=2), expected)
            if torch.cuda.is_available():
                wrapper.pin()
                self.assertTrue(layer.offset.is_pinned())
                torch.testing.assert_close(wrapper(x.cuda(), scale=2).cpu(), expected)
        self.assertIs(layer.projection.weight, before)
        self.assertEqual(layer.projection.weight.device.type, "cpu")

    def test_admission_hard_label_and_soft_teacher_are_independent(self):
        rows = [dict(id=k, sender="unknown", target=[0, 0]) for k in ("changed", "pending")]
        ledger = {"changed": dict(final_label="spam", status="relabelled", teacher_spam=.86),
                  "pending": dict(final_label="", status="pending", teacher_spam=.3)}
        for source, target in (("original", [0, 0]), ("governed", [1, 2])):
            for soft in (False, True):
                result = labelled(rows, ledger, label_source=source, soft_supervision=soft)
                self.assertEqual([r["id"] for r in result], ["changed"])
                self.assertEqual(result[0]["target"], target)
                self.assertEqual(result[0]["teacher_spam"], .86 if soft else None)
        self.assertEqual(labelled(rows, ledger)[0]["target"], [1, 2])
        self.assertEqual(rows[0]["target"], [0, 0])

    def test_packed_int4_preserves_exact_codes_and_group_offsets(self):
        import torch
        if not torch.cuda.is_available() or torch.cuda.get_device_capability() < (8, 0):
            self.skipTest("CUDA INT4 requires SM80+")
        from risk_funnel.llm.model import Int4Linear

        device = torch.device("cuda")
        # Both nibbles span the full code range. Distinct row/group offsets and a
        # constant group detect swaps that can still produce plausible logits.
        linear = torch.nn.Linear(256, 64, device=device, dtype=torch.bfloat16)
        codes = torch.arange(256, device=device) % 16
        values = codes + torch.arange(64, device=device)[:, None] % 7
        values[:, 128:] -= 9
        values[0, :128] = 3
        with torch.no_grad():
            linear.weight.copy_(values)
            linear.bias.fill_(2)
        packed = Int4Linear(linear)
        inputs = torch.eye(256, device=device, dtype=torch.bfloat16).reshape(2, 128, 256)
        torch.testing.assert_close(packed(inputs), linear(inputs), atol=0, rtol=0)
        self.assertLess(packed.packed.nbytes + packed.scales_offsets.nbytes, linear.weight.nbytes)

    def test_precision_funnel_matches_traffic_and_uses_measured_costs(self):
        from copy import deepcopy
        from risk_funnel.io import read_json
        from risk_funnel.llm.evaluate import compare_funnels
        with TemporaryDirectory() as temp:
            root = Path(temp)
            left, right = root / "bf16", root / "int4"
            left.mkdir()
            right.mkdir()
            a = dict(artifact_id="m", dataset_id="d", split="test", device="GPU", torch="2.9",
                     cuda="12.8", batch_size=4, window=8, cny_per_hour=3.6, precision="bf16",
                     warm_single_request_ms=dict(n=2, p50=2, p95=4), budgets=[])
            for budget in (0, 1):
                a["budgets"].append(dict(budget=budget, rows=10, llm_rows=budget * 10,
                                         fast_rows=(1-budget)*10, decision=dict(joint_accuracy=.75),
                                         runs=[dict(seconds=x, peak_allocated_bytes=40) for x in (1, 2, 3)]))
            b = deepcopy(a)
            b.update(precision="int4", int4_layers=4)
            for sample in b["budgets"][1]["runs"]:
                sample["seconds"] *= 2
                sample["peak_allocated_bytes"] = 20
            write_json(left / "funnel.json", a)
            write_json(right / "funnel.json", b)
            args = SimpleNamespace(left=left, right=right, out=root / "paired")
            compare_funnels(args)
            row = read_json(args.out / "comparison.json")["budgets"][1]
            self.assertEqual(row["throughput_ratio"], .5)
            self.assertEqual(row["peak_allocated_bytes_delta"], -20)
            self.assertAlmostEqual(row["estimated_cny_delta_per_10000"], 2)
            b["budgets"][1]["llm_rows"] -= 1
            write_json(right / "funnel.json", b)
            with self.assertRaisesRegex(ValueError, "Unmatched traffic"):
                compare_funnels(args)

    def test_budget_selection_prefers_lower_traffic_on_tie(self):
        from risk_funnel.llm.validation import choose_budget
        grid = [dict(budget=b, joint_accuracy=v) for b, v in ((1., .9), (0., .8), (.1, .9))]
        self.assertEqual(choose_budget(grid), .1)

    def test_feedback_round_selection_uses_development_domains_and_prefers_first_on_tie(self):
        from risk_funnel.llm.validation import select_round
        sms = dict(n=4, tp=2, fn=0, tn=1, fp=1, joint_accuracy=.75)
        comments = dict(n=4, tp=2, fn=0, tn=2, fp=0, joint_accuracy=1.)
        with TemporaryDirectory() as temp, patch("risk_funnel.llm.validation.Dataset") as dataset, \
                patch("risk_funnel.llm.validation.model_record") as model_record:
            root = Path(temp)
            first, second = root / "first", root / "second"
            dataset.return_value.id = "data"
            dataset.return_value.rows.return_value = [{"target": [y, 0]} for y in (0, 0, 1, 1)]
            meta = dict(base="9b", labels_id="labels", dataset_id="data", recipe={"adapt_comments": True})
            models = {first: dict(meta, artifact_id="a", parent_artifact=None),
                      second: dict(meta, artifact_id="b", parent_artifact="a")}
            model_record.side_effect = models.__getitem__

            def save(path, sms_metrics, video_metrics=None):
                out = root / (path.name + "-validation")
                out.mkdir(exist_ok=True)
                report = dict(dataset_id="data", artifact_id=models[path]["artifact_id"], validation=sms_metrics)
                if video_metrics is not None:
                    report["video_calibration"] = video_metrics
                write_json(out / "validation.json", report)

            def choose(out, retrained=second):
                return select_round(SimpleNamespace(data=root, first=first, retrained=retrained, out=root / out))

            save(first, sms, comments)
            self.assertEqual(choose("single", None), "first")
            save(second, sms, comments)
            self.assertEqual(choose("tied"), "first")
            improved = dict(sms, tn=2, fp=0, joint_accuracy=1.)
            save(second, improved, dict(comments, tp=0, fn=2, joint_accuracy=.5))
            self.assertEqual(choose("regression"), "first")
            save(second, improved, comments)
            self.assertEqual(choose("better"), "second")
            self.assertEqual(choose("better"), "second")
            with self.assertRaisesRegex(ValueError, "Existing round selection"):
                choose("regression")
            models[second]["parent_artifact"] = "other"
            with self.assertRaisesRegex(ValueError, "does not match"):
                choose("unrelated")
            models[second]["parent_artifact"] = "a"
            meta["recipe"]["adapt_comments"] = False
            save(first, sms)
            save(second, improved)
            self.assertEqual(choose("sms"), "second")
            save(second, improved, comments)
            with self.assertRaisesRegex(ValueError, "domains"):
                choose("wrong-domain")

    def test_layerwise_qwen_votes_match_singletons(self):
        from copy import deepcopy
        import torch
        try:
            from transformers import Qwen3_5Config, Qwen3_5ForConditionalGeneration
        except ImportError:
            self.skipTest("Qwen3.5 requires the LLM environment")
        from risk_funnel.llm.labels import Ballot
        from risk_funnel.llm.offload import LayerwiseBallots

        text = dict(vocab_size=128, hidden_size=64, intermediate_size=128, num_hidden_layers=2,
                    num_attention_heads=4, num_key_value_heads=2, head_dim=16, linear_key_head_dim=16,
                    linear_value_head_dim=16, linear_num_key_heads=4, linear_num_value_heads=4,
                    layer_types=["linear_attention","full_attention"])
        vision = dict(depth=1, hidden_size=32, num_heads=2, intermediate_size=64, out_hidden_size=64)
        torch.manual_seed(42)
        model = Qwen3_5ForConditionalGeneration(Qwen3_5Config(text_config=text, vision_config=vision))
        model = model.to(torch.bfloat16).eval()
        engine = LayerwiseBallots(deepcopy(model), torch.device("cpu"))
        ballots = []
        for reverse in (False, True):
            b = Ballot.__new__(Ballot)
            b.reverse, b.choices = reverse, [5, 7]
            b.tokenizer = CharacterTokenizer()
            b.prefix, b.suffix, b.max_tokens = [1], [3 if reverse else 4], 64
            ballots.append(b)
        rows = [{"text": "a"}, {"text": "xyz"}, {"text": "abcd" * 6}]
        reference = [[float(b.spam(model, [r])[0]) for r in rows] for b in ballots]
        self.assertEqual(engine.score(ballots, rows), reference)

    def test_interrupted_vote_resumes_only_matching_complete_pairs(self):
        rows = [{"id": "first"}, {"id": "second"}]
        vote = dict(id="first", spam_ab=.2, spam_ba=.8, spam=.5)
        with TemporaryDirectory() as temp:
            target = Path(temp) / "teacher"
            signature = {"prompt_sha256": "original"}
            with self.assertRaises(InterruptedError):
                with ballot_directory(target, signature, True) as work:
                    path = work / "votes.jsonl"
                    write_jsonl(path, [vote])
                    with path.open("ab") as partial:
                        partial.write(b'{"id":"sec')
                    raise InterruptedError
            self.assertFalse(target.exists())
            with self.assertRaisesRegex(ValueError, "different"):
                with ballot_directory(target, {"prompt_sha256": "changed"}, True):
                    self.fail("Changed prompts cannot extend saved ballots")
            with ballot_directory(target, signature, True) as work:
                path = work / "votes.jsonl"
                self.assertEqual(ballot_prefix(path, rows), 1)
                self.assertTrue(path.read_bytes().endswith(b"\n"))
                with self.assertRaisesRegex(ValueError, "row 1"):
                    ballot_prefix(path, list(reversed(rows)))
                write_jsonl(path, [vote, dict(vote, id="second")])
            self.assertEqual(ballot_prefix(target / "votes.jsonl", rows), 2)
            self.assertFalse((target / "signature.json").exists())
            self.assertFalse(work.exists())

    def test_govern_rejects_unstable_consensus_only_in_strict_mode(self):
        with TemporaryDirectory() as temp:
            root = Path(temp)
            names = ("stable", "teacher_flip", "reviewer_flip", "tie")
            parts = {}
            for split, ids in (("train", names[:3]), ("feedback", names[3:])):
                file = root / f"{split}.jsonl"
                write_jsonl(file, [dict(id=k, text=k, target=[0, 0]) for k in ids])
                parts[split] = dict(count=len(ids), sha256=fingerprint(file))
            meta = dict(policy=VERSION, splits=parts)
            dataset_id = digest(meta)
            write_json(root / "manifest.json", dict(meta, dataset_id=dataset_id))
            for role in ("teacher", "reviewer"):
                folder = root / role
                folder.mkdir()
                ballots = []
                for k in names:
                    a = .45 if k == f"{role}_flip" else .5 if k == "tie" else .8
                    ballots.append(dict(id=k, spam_ab=a, spam_ba=1., spam=(a+1)/2))
                file = folder / "votes.jsonl"
                write_jsonl(file, ballots)
                manifest = dict(role=role, base=role, dataset_id=dataset_id, rows=len(names),
                                sha256=fingerprint(file))
                write_json(folder / "manifest.json", manifest)
            common = ["govern", "--data", str(root), "--teacher", str(root/"teacher"),
                      "--reviewer", str(root/"reviewer")]
            main(common + ["--out", str(root/"mean")])
            main(common + ["--out", str(root/"strict"), "--require-order-agreement"])
            for mode in ("mean", "strict"):
                self.assertEqual({p.name for p in (root/mode).iterdir()}, {"ledger.jsonl", "manifest.json"})
            data = Dataset(root)
            default, default_id = load_ledger(root/"mean", data)
            strict, strict_id = load_ledger(root/"strict", data)
            self.assertNotEqual(default_id, strict_id)
            self.assertTrue(all(r["final_label"] == "spam" for r in default.values()))
            self.assertEqual(strict["stable"]["final_label"], "spam")
            for k in names[1:]:
                self.assertEqual((strict[k]["status"], strict[k]["flag"], strict[k]["final_label"]),
                                 ("pending", "order_unstable", ""))
            ballots[0]["spam"] = .75
            write_jsonl(file, ballots)
            write_json(folder / "manifest.json", dict(manifest, sha256=fingerprint(file)))
            with self.assertRaisesRegex(ValueError, "order scores"):
                main(common + ["--out", str(root/"invalid"), "--require-order-agreement"])

    @unittest.skipUnless(find_spec("peft"), "Feedback mining requires the LLM environment")
    def test_filtered_feedback_skips_inference_and_retraining(self):
        from risk_funnel.llm import train

        data = SimpleNamespace(id="dataset", rows=lambda split: [dict(id="unused", target=[0, 0])])
        ledger = {"unused": dict(status="pending", final_label="")}
        meta = dict(dataset_id=data.id, labels_id="labels", parent_artifact=None, artifact_id="first",
                    base={"model": "base"}, recipe={"distill_weight": 0.})
        with TemporaryDirectory() as temp, patch.object(train, "Dataset", return_value=data), \
                patch.object(train, "load_ledger", return_value=(ledger, "labels")), \
                patch.object(train, "manifest_for", return_value=meta), patch.object(train, "Runtime") as runtime:
            out = Path(temp)/"feedback"
            train.mine(SimpleNamespace(data=None, governance=None, model=None, out=out), {})
            runtime.assert_not_called()
            selection = read_json(out/"selection.json")
            self.assertEqual(selection.pop("selection_id"), digest(selection))
            self.assertEqual(selection["admitted_pool"], 0)
            self.assertEqual(selection["selected"], [])
            self.assertEqual(selection["errors"], {})
            self.assertEqual((out/"errors.jsonl").read_text(), "")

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
        mask = np.zeros(len(rows), dtype=bool)
        _, count = cascade(rows, fast, scorer, [1, 1], cfg, .5, routed_mask=mask)
        sent = [r["id"] for call in scorer.scores.call_args_list for r in call.args[0]]
        self.assertEqual(count, 3)
        self.assertEqual(sent, ["1", "2", "4"])
        self.assertEqual(np.flatnonzero(mask).tolist(), [1, 2, 4])
