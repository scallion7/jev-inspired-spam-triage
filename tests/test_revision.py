import tempfile
import unittest
from dataclasses import replace
from pathlib import Path

import numpy as np
import torch
from transformers import BertConfig, BertForPreTraining

from risk_funnel.corpus import Message
from risk_funnel.decision.data import State
from risk_funnel.decision.deployment import Runtime, export
from risk_funnel.decision.evaluation import policy_probabilities
from risk_funnel.decision.model import Codec, DecisionModel
from risk_funnel.decision.revision_data import feedback_selection, video_split
from risk_funnel.decision.revision_report import measures, paired


class RevisionControls(unittest.TestCase):
    def test_hold_videos_purge_crossposted_content_authors_and_templates(self):
        fixture = [
            ("support1","f1",["Youtube01"],["one"]), ("support2","f2",["Youtube02"],["two"]),
            ("valid","f3",["Youtube03"],["three"]), ("test","f4",["Youtube05"],["four"]),
            ("crosspost","f5",["Youtube01","Youtube04"],["five"]),
            ("near","f4",["Youtube02"],["six"]), ("same_author","f6",["Youtube03"],["four"]),
            ("valid_author","f7",["Youtube01"],["three"]),
        ]
        rows = [dict(id=k,family=f,target=[0,0]) for k,f,_,_ in fixture]
        metadata = {k:dict(videos=v,authors=a) for k,_,v,a in fixture}
        support, val, test = video_split(rows,metadata,42,1)
        self.assertEqual(support, {"support1":"Youtube01","support2":"Youtube02"})
        self.assertEqual(val, {"valid"})
        self.assertEqual(test, {"test","crosspost"})
        flipped = [{**r,"target":[1,2]} for r in reversed(rows)]
        self.assertEqual(video_split(flipped,metadata,42,1), (support,val,test))

    def test_feedback_uncertainty_ignores_targets_and_charges_pending(self):
        pool = [Message(str(i),"text",i%2,str(i)) for i in range(5)]
        probs = np.array([.50,.48,.58,.80,.99])
        ledger = {r.id:dict(status="confirmed",final_label="ham") for r in pool}
        ledger["0"] = dict(status="pending",final_label="")
        result = feedback_selection(pool,probs,ledger,2,42)
        self.assertEqual([r["id"] for r in result["uncertain"]], ["0","1","2"])
        self.assertEqual(sum(r["admitted"] for r in result["random"]), 2)
        other = feedback_selection([replace(r,label=1-r.label) for r in pool],probs,ledger,2,42)
        for kind in result:
            self.assertEqual([r["id"] for r in result[kind]], [r["id"] for r in other[kind]])
        with self.assertRaisesRegex(ValueError,"Insufficient"):
            feedback_selection(pool,probs,ledger,len(pool),42)

    def test_frozen_risk_ablation_recovers_only_route_errors(self):
        rows = [dict(id="s1",family="a",sender="blocked",target=[0,2]),
                dict(id="s2",family="b",sender="unknown",target=[1,2])]
        scores = np.asarray([[.95,.05,.9,.05,.05],[.90,.10,.9,.05,.05]])
        fixed = policy_probabilities(scores[:,:2],[r["sender"] for r in rows])
        old, new = (measures(rows,p,.9) for p in (scores,fixed))
        self.assertEqual(old["route_only"],1)
        self.assertEqual((new["joint_correct"],new["high_fn"],new["policy_violations"]),(1,1,0))
        result = paired(rows,scores,fixed,42)
        self.assertEqual((result["gains"],result["losses"]), (1,0))

    def test_exported_risk_is_sender_independent_and_routes_are_constrained(self):
        with tempfile.TemporaryDirectory() as temp:
            root = Path(temp)
            words = "[PAD] [UNK] [CLS] [SEP] [MASK] yes no message risk applies ham spam music channel personal meeting".split()
            cfg = BertConfig(vocab_size=len(words),hidden_size=16,num_hidden_layers=1,
                             num_attention_heads=2,intermediate_size=32,max_position_embeddings=256)
            BertForPreTraining(cfg).save_pretrained(root)
            (root/"vocab.txt").write_text("\n".join(words)+"\n")
            codec = Codec(root/"vocab.txt",16,risk_only=True)
            states = [State(str(i),"music "+"channel "*i,"saved") for i in range(8)]
            ids, _, masks = codec.encode([states[0],replace(states[0],sender="blocked")])
            self.assertTrue(torch.equal(ids[0],ids[1]))
            self.assertEqual(tuple(masks.shape),(2,2))
            model = DecisionModel(root,codec,1,2).eval()
            export(model,codec,root,dict(cpu_threads=1,text_tokens=16),[1.],states,root/"export")
            for fmt in ("fp32","int8"):
                runtime = Runtime(root/"export",fmt)
                saved = runtime.decide(dict(text="music channel",sender="saved"))
                blocked = runtime.decide(dict(text="music channel",sender="blocked"))
                self.assertEqual(saved["risk"],blocked["risk"])
                self.assertAlmostEqual(saved["route"]["review"],saved["risk"]["spam"])
                self.assertEqual(blocked["route_label"],"quarantine")
                self.assertAlmostEqual(blocked["route"]["quarantine"],1.)
