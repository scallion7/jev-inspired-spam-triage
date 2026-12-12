import csv
import io
import tempfile
import unittest
from contextlib import redirect_stdout
from dataclasses import replace
from pathlib import Path
from unittest.mock import patch
from zipfile import ZipFile

import numpy as np
import torch
from transformers import BertConfig, BertForPreTraining

from risk_funnel.corpus import Message, clean
from risk_funnel.decision.data import (PERMUTATIONS, VERSION, State, incoming_cases, route_label,
                                       second_corpus, state)
from risk_funnel.decision.evaluation import comparison, export_errors, prediction_rows, probabilities, read_jsonl, rule_predictions
from risk_funnel.decision.experiment import prepare, run
from risk_funnel.decision.governance import adjudicate, evaluation_labels
from risk_funnel.decision.model import Codec, DecisionModel, logits
from risk_funnel.decision.verify import verify
from risk_funnel.io import read_json, write_csv, write_json


class DecisionRules(unittest.TestCase):
    def test_known_routing_rule_uses_risk_probabilities(self):
        cases = [dict(id="one", sender=s) for s in ("unknown", "saved", "blocked")]
        scores = rule_predictions(cases, {"one": {"teacher_ham": .7, "teacher_spam": .3}}, 1.)
        np.testing.assert_allclose(scores, [[.7,.3,.7,0,.3], [.7,.3,.7,.3,0], [.7,.3,0,0,1]])

    def test_error_selection_honors_signed_labels(self):
        rows = [Message("a1","first",0,"a1"), Message("b2","second",0,"b2")]
        ledger = {"a1": dict(status="adjudicated",final_label="spam"),
                  "b2": dict(status="relabelled",final_label="spam")}
        self.assertEqual([r.label for r in evaluation_labels(rows,ledger)], [1,0])

    def test_sender_policy_and_gold_independent_state(self):
        self.assertEqual([route_label(1,s) for s in ("unknown","saved","blocked")], [2,1,2])
        self.assertEqual([route_label(0,s) for s in ("unknown","saved","blocked")], [0,0,2])
        row = Message("aabbccdd", "meet me", 1, "f")
        self.assertEqual(state(row), state(replace(row, label=0)))

    def test_pending_arbitration_role_and_reason(self):
        fields = ("id","split","policy_version","review_label","reviewer","reason","rule_note")
        entry = dict(id="a", split="train", status="pending", final_label="")
        with tempfile.TemporaryDirectory() as d:
            path = Path(d)/"review.csv"
            item = dict(zip(fields, ("a","train",VERSION,"ham","reviewer-1","expected opt-in","clarify opt-in")))
            for invalid in (dict(split="test"),dict(reason=""),dict(policy_version="old")):
                write_csv(path, fields, [{**item,**invalid}])
                with self.assertRaises(ValueError):
                    adjudicate([entry], path, {"train"})
            write_csv(path, fields, [item])
            adjudicate([entry], path, {"train"})
            self.assertEqual((entry["status"],entry["final_label"],entry["rule_note"]), ("adjudicated","ham","clarify opt-in"))
            proposal = dict(id="a", split="test", status="relabelled", final_label="spam")
            write_csv(path, fields, [{**item, "split":"test"}])
            adjudicate([proposal], path, {"test"})
            self.assertEqual(proposal["final_label"], "ham")

    def test_external_and_incoming_template_isolation(self):
        base = "the appointment is scheduled for next monday morning at the clinic on brook road"
        sms, _ = clean([f"ham\t{base}"])
        with tempfile.TemporaryDirectory() as d:
            root = Path(d)
            archive = root/"ext.zip"
            with ZipFile(archive, "w") as z:
                z.writestr("Youtube01-Sample.csv", f"CLASS,CONTENT\n0,{base} today\n1,subscribe today please\n")
            with patch("risk_funnel.decision.data.verified_file",return_value=archive):
                ext, audit = second_corpus(root, sms)
            self.assertEqual((len(ext),audit["excluded_sms_overlap"]),(1,1))
            new = root/"incoming.csv"
            new.write_text(f"text,risk,sender,reason\n{base} today,ham,saved,known template\n")
            with self.assertRaisesRegex(ValueError,"duplicates"):
                incoming_cases(new, sms)
            new.write_text("text,risk,sender,reason\nSee you there,ham,blocked,confirmed status\n")
            returned = incoming_cases(new, sms)[0]
            self.assertEqual((state(returned).sender, returned.reason), ("blocked", "confirmed status"))

    def test_semantic_flip_and_import_coverage(self):
        cases = [dict(id="a",target=[0,0])]
        states = [State("a","hi","saved")]
        p = np.array([[.9,.1,.8,.1,.1]])
        q = np.array([[.1,.9,.8,.1,.1]])
        rows = list(prediction_rows(states,[p,q,p,p]))
        metrics = comparison(cases,rows)
        self.assertAlmostEqual(metrics["flip"],1/6)
        self.assertAlmostEqual(metrics["ece"],.15)
        self.assertEqual(metrics["joint_accuracy"],1.)
        self.assertIsNone(comparison(cases,rows[:1])["flip"])
        with tempfile.TemporaryDirectory() as d:
            path = Path(d)/"errors.csv"
            export_errors([dict(id="a",target=[1,1],sender="saved",text="hi")], rows, .85, path)
            with path.open() as f:
                errors = list(csv.DictReader(f))
            self.assertEqual([(r["question"],r["high_confidence"]) for r in errors], [("risk","True"), ("route","False")])
        for bad in (rows[:-1], rows+rows[:1], [{**rows[0],"id":"foreign"}], [{**rows[0],"risk":{"ham":.8,"spam":.8}}]):
            with self.assertRaises(ValueError):
                comparison(cases,bad)


class DecisionRoundTrip(unittest.TestCase):
    def test_govern_train_export_score_and_verify(self):
        with tempfile.TemporaryDirectory() as d:
            root = Path(d)
            base, out = root/"base", root/"run"
            out.mkdir()
            words = "[PAD] [UNK] [CLS] [SEP] [MASK] yes no saved unknown blocked sender message risk action deliver review spam ham quarantine meet coffee free offer win personal".split()
            conf = BertConfig(vocab_size=len(words),hidden_size=16,num_hidden_layers=1,num_attention_heads=2,
                              intermediate_size=24,max_position_embeddings=256)
            BertForPreTraining(conf).save_pretrained(base)
            (base/"vocab.txt").write_text("\n".join(words)+"\n")
            codec = Codec(base/"vocab.txt",16)
            s = [State("x","free offer","saved")]
            token_ids, _, positions = codec.encode(s)
            changed_ids, _, changed_positions = codec.encode(s, PERMUTATIONS[-1])
            self.assertFalse(torch.equal(token_ids, changed_ids))
            self.assertFalse(torch.equal(positions, changed_positions))
            self.assertEqual(token_ids.gather(1,positions).unique().tolist(),[codec.tokenizer.mask_token_id])
            model = DecisionModel(base,codec,1,2)
            self.assertFalse(model.encoder.embeddings.word_embeddings.weight.requires_grad)
            self.assertTrue(model.encoder.encoder.layer[0].attention.self.query.up.weight.requires_grad)
            rows = []
            for i in range(200):
                tag = chr(97+i//26) + chr(97+i%26)
                rows.append(("spam\tfree offer win" if i%3==0 else "ham\tmeet for coffee") + " " + tag)
            sms, _ = clean(rows)
            ext, _ = clean(["spam\tfree offer online", "ham\tgreat song today", "ham\tmusic for the family"])
            cfg = read_json(Path(__file__).resolve().parents[1]/"decision.json")
            cfg.update(depths=[1],delivery_depth=1,epochs=1,batch=32,cpu_threads=1,folds=2,
                       latency_requests=3,feedback_limit=4,lora_rank=2,text_tokens=16)
            with patch("risk_funnel.decision.experiment.second_corpus",return_value=(ext,{})):
                parts, ledger, sources = prepare(sms,root,cfg,out)
            self.assertEqual({p.name for p in out.iterdir()}, {"governance.csv"})
            by_id = {r["id"]:r for r in ledger}
            self.assertTrue(all(isinstance(by_id[r.id]["fold"],int) for r in parts["train"]))
            self.assertTrue(all(by_id[r.id]["fold"] == "full_train" for r in parts["test"]))
            with redirect_stdout(io.StringIO()):
                report = run(parts,ledger,sources,{1:base},cfg,out)
            self.assertIn("Verified", verify(out))
            frozen = read_json(out/"frozen.json")
            restored = DecisionModel(base, codec, 1, 2).load_adapter(out/"adapters"/"lora_1L.safetensors")
            original = {row["id"]:row for row in read_jsonl(out/"external"/"lora_1L.jsonl") if row["order"] == 0}
            probs = probabilities(logits(restored, codec, [state(r) for r in ext], 32), frozen["temperatures"]["lora_1L"])
            for row, scores in zip(ext, probs):
                np.testing.assert_allclose(scores, [*original[row.id]["risk"].values(), *original[row.id]["route"].values()],
                                           rtol=1e-4, atol=1e-5)
            self.assertEqual(report["metrics"]["external"]["int8"]["records"],3)
            self.assertGreater(report["training"]["lora_1L"]["total"],report["training"]["lora_1L"]["trainable"])
            with (out/"training-rows.csv").open() as stream:
                training_ids = {r["id"] for r in csv.DictReader(stream)}
            self.assertFalse(training_ids & {r.id for r in [*parts["validation"], *parts["test"], *ext]})
            report["metrics"]["test"]["int8"]["joint_accuracy"] += .1
            write_json(out/"report"/"metrics.json",report)
            with self.assertRaisesRegex(ValueError,"joint_accuracy"):
                verify(out)
