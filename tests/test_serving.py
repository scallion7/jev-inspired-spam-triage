import argparse
from concurrent.futures import ThreadPoolExecutor
import http.client
import json
from threading import Event, Thread
from time import monotonic, sleep
import unittest
from unittest.mock import Mock, patch

import numpy as np

from risk_funnel.llm import serving
from risk_funnel.llm.data import digest
from risk_funnel.llm.serving import Cascade, Limits, Policy
from risk_funnel.llm.traffic import Admission, routed_mask, validation_radius
from scripts.benchmark_cascade import measure, request


class Fast:
    def scores(self, texts):
        return np.asarray([.9 if "offer" in t else .4 for t in texts])


class Expert:
    precision = "bf16"
    meta = {"temperatures": {"sms": (1, 1), "comments": (2, 1)}}

    def scores(self, rows, batch_size):
        return np.tile([0., 1., 1., 0., 0.], (len(rows), 1))


REQUEST = dict(text="Message", sender="saved")
DEV = {"sms": [.4, .4, .4, .9]}
NOW = Limits(wait_ms=0)


class CausalTests(unittest.TestCase):
    def test_recall_service_and_replay_use_the_same_band(self):
        parser = argparse.ArgumentParser()
        serving.arguments(parser)
        args = parser.parse_args("--model model --data data --policy record --recall-priority".split())
        policy = Policy(.5, fast_cut=.25, radius=.11, expert_cut=.9, recall_priority=True)
        meta = dict(dataset_id="data", artifact_id="artifact", recipe=dict(seed=42))
        selected = dict(policy.parameters(), budget=0)
        key = digest(dict(dataset_id="data", artifact_id="artifact", selected=selected))
        doc = dict(meta, recall_priority=dict(selected=selected, policy_id=key))
        with (patch.object(serving, "Dataset") as dataset, patch.object(serving, "model_record", return_value=meta),
              patch.object(serving, "read_json", return_value=doc),
              patch("risk_funnel.llm.cost.recall_front", return_value=Fast()) as front):
            dataset.return_value.id = "data"
            dataset.return_value.rows.return_value = [REQUEST]
            _, _, kwargs = serving.load(args)
            self.assertEqual(kwargs["policy"].parameters(), selected)
            front.assert_called_once_with(dataset.return_value, 42)
            selected["fast_cut"] = .1
            with self.assertRaises(ValueError):
                serving.load(args)
        with Cascade(Fast(), Expert(), policy, DEV, NOW) as service:
            self.assertEqual(service.decide(REQUEST)["risk_label"], "spam")
            result = service.decide(REQUEST)
            self.assertEqual((result["path"], result["risk_label"]), ("expert", "ham"))

    def test_short_delta_agrees_with_token_recurrence_and_is_causal(self):
        import torch
        from risk_funnel.llm.graph import short_delta

        generator = torch.Generator().manual_seed(301)
        def normal(n):
            return torch.randn(2, 71, 3, n, generator=generator)
        q, k, v = normal(8), normal(8), normal(5)
        g, beta = -normal(1).abs().squeeze(-1), normal(1).sigmoid().squeeze(-1)
        solved, state = short_delta(q, k, v, g, beta, use_qk_l2norm_in_kernel=True)
        self.assertIsNone(state)
        def norm(x):
            return x * (x.square().sum(-1, keepdim=True) + 1e-6).rsqrt()
        hidden = torch.zeros(2, 3, 8, 5)
        expected = []
        for i in range(q.size(1)):
            decay = g[:, i].exp()[..., None, None]
            key = norm(k[:, i])[..., None]
            hidden = hidden * decay
            correction = (v[:, i] - (key * hidden).sum(-2)) * beta[:, i, :, None]
            hidden = hidden + key * correction[..., None, :]
            expected.append((norm(q[:, i])[..., None] * hidden).sum(-2) / 8**.5)
        torch.testing.assert_close(solved, torch.stack(expected, dim=1), atol=2e-6, rtol=1e-5)
        with self.assertRaises(ValueError):
            short_delta(q, k, v, g, beta, output_final_state=True)

    def test_causal_prefix_floor_and_window_reset(self):
        scores = np.full(232, .5)
        mask = routed_mask(scores, .29, .5, 0, 100)
        self.assertEqual(mask.sum(), 29 + 29 + 9)
        for i in range(0, len(scores), 100):
            prefix = mask[i:i+100].cumsum()
            np.testing.assert_array_equal(prefix, np.arange(1, len(prefix)+1) * 29 // 100)
        self.assertEqual(validation_radius([.5, .6, .7], 1, .5), 1)
        self.assertAlmostEqual(validation_radius([.5, .6, .7], .5, .5), .1)
        self.assertEqual(routed_mask([.9, .9, .5, .5], .5, .5, .1, 4).tolist(),
                         [False, False, True, True])
        with self.assertRaises(ValueError):
            Admission(-.1, 10, .5)
        with self.assertRaises(ValueError):
            Admission(1, 0, .5)
        with self.assertRaises(ValueError):
            Admission(.2, 100, .5).reserve(np.nan, 1)

    def test_frozen_sms_policy_integrity_and_scope(self):
        parser = argparse.ArgumentParser()
        serving.arguments(parser)
        args = parser.parse_args("--model model --data data --policy record".split())
        selected = dict(budget=0, window=100, precision="bf16", fast_cut=.4, expert_cut=.5, radius=0)
        record = dict(dataset_id="data", artifact_id="artifact", selected=selected)
        record.update(policy_id=digest(record), diagnostics={})
        meta = dict(dataset_id="data", artifact_id="artifact", recipe={"adapt_comments": True},
                    files={"fast/vocabulary.json": "file", "fast/weights.npz": "file"})
        with (patch.object(serving, "Dataset") as dataset, patch.object(serving, "model_record", return_value=meta),
              patch.object(serving, "read_json", return_value=record),
              patch.object(serving, "fingerprint", return_value="file"),
              patch.object(serving.FastModel, "load", return_value=Fast())):
            dataset.return_value.id = "data"
            dataset.return_value.rows.return_value = [REQUEST]
            _, _, kwargs = serving.load(args)
            dataset.return_value.rows.assert_called_once_with("validation")
            with Cascade(**kwargs) as service:
                self.assertEqual(service.decide(REQUEST)["risk_label"], "spam")
                with self.assertRaises(ValueError):
                    service.decide(dict(REQUEST, domain="comments"))
            args.fast_cut = .1
            with self.assertRaises(ValueError):
                serving.load(args)
            args.fast_cut = None
            selected["budget"] = .25
            with self.assertRaises(ValueError):
                serving.load(args)

    def test_concurrent_http_budget_replay(self):
        rows = [dict(REQUEST, target=[0, 0]) for _ in range(37)]
        result = measure(rows, 8, fast=Fast(), runtime=Expert(), policy=Policy(.4, 10),
                         development_scores=DEV, limits=Limits(wait_ms=5))
        stats = result["metrics"]
        self.assertEqual(stats["paths"], {"expert": 14, "fast": 23})
        self.assertEqual(stats["reserved"], stats["expert_rows"])
        self.assertEqual(result["quality"]["fp"], 14)
        self.assertEqual(stats["drift"]["sms"], dict(rows=10, fast_score_total_variation=.25))
        self.assertNotIn(REQUEST["text"], json.dumps(stats))

    def test_invalid_requests_do_not_consume_budget(self):
        with Cascade(Fast(), Expert(), Policy(1), DEV, NOW) as service, serving.server(service, 0) as httpd:
            thread = Thread(target=httpd.serve_forever, kwargs={"poll_interval": .02})
            thread.start()
            try:
                for body in (b"{", b"[]", b"{}", b'{"sender":"blocked","text":"   "}',
                             json.dumps(dict(REQUEST, domain="comments")).encode()):
                    conn = http.client.HTTPConnection("127.0.0.1", httpd.server_port, timeout=2)
                    try:
                        conn.request("POST", "/decide", body)
                        self.assertEqual(conn.getresponse().status, 400)
                    finally:
                        conn.close()
                self.assertEqual(request(httpd.server_port)["received"], 0)
            finally:
                httpd.shutdown()
                thread.join()

    def test_expert_error_trip_and_recovery(self):
        expert = Expert()
        expert.scores = Mock(side_effect=[RuntimeError(), RuntimeError(), Expert().scores([REQUEST], 1)])
        with (patch.object(serving, "monotonic", return_value=1000.) as clock,
              Cascade(Fast(), expert, Policy(1), DEV, Limits(wait_ms=0, trip_after=2)) as service):
            for _ in range(2):
                result = service.decide(REQUEST)
                self.assertEqual((result["path"], result["route_label"]), ("expert_error", "deliver"))
            self.assertTrue(service.metrics()["paused"])
            self.assertEqual(service.decide(REQUEST)["path"], "paused")
            clock.return_value += 31
            self.assertEqual(service.decide(REQUEST)["route_label"], "review")
            stats = service.metrics()
            self.assertEqual((stats["reserved"], stats["expert_rows"], stats["trips"]), (4, 3, 1))

    def test_full_queue_fallback_and_batch(self):
        started, release = Event(), Event()

        class Delayed(Expert):
            def scores(self, rows, batch_size):
                started.set()
                release.wait(5)
                return super().scores(rows, batch_size)

        limits = Limits(batch_size=2, wait_ms=0, queue_size=2)
        with (Cascade(Fast(), Delayed(), Policy(1), DEV, limits) as service,
              ThreadPoolExecutor(max_workers=3) as pool):
            first = pool.submit(service.decide, REQUEST)
            try:
                self.assertTrue(started.wait(2))
                queued = [pool.submit(service.decide, REQUEST) for _ in range(2)]
                deadline = monotonic() + 2
                while not service.queue.full() and monotonic() < deadline:
                    sleep(.001)
                self.assertTrue(service.queue.full())
                result = service.decide(REQUEST)
                self.assertEqual((result["path"], result["risk_label"]), ("queue_full", "ham"))
            finally:
                release.set()
            for future in [first, *queued]:
                self.assertEqual(future.result()["path"], "expert")
            stats = service.metrics()
            self.assertEqual(stats["batch_sizes"], {1: 1, 2: 1})
            self.assertEqual(stats["reserved"], 4)

    def test_timeout_does_not_refund_or_run_cancelled_work(self):
        release = Event()

        class Delayed(Expert):
            def scores(self, rows, batch_size):
                release.wait(5)
                return super().scores(rows, batch_size)

        limits = Limits(batch_size=1, wait_ms=0, timeout_ms=100)
        with Cascade(Fast(), Delayed(), Policy(1), DEV, limits) as service:
            try:
                for _ in range(2):
                    self.assertEqual(service.decide(REQUEST)["path"], "timeout")
            finally:
                release.set()
        stats = service.metrics()
        self.assertEqual(stats["reserved"], 2)
        self.assertLessEqual(stats["expert_rows"], 1)

    def test_thresholded_actions_domain_temps_and_opt_in_events(self):
        events = Mock()
        events.record.side_effect = ["abc", OSError("disk unavailable")]
        with Cascade(Fast(), Expert(), Policy(1, expert_cut=.7), {**DEV, "comments": [.4]},
                     NOW, events=events) as service:
            result = service.decide(REQUEST)
            self.assertEqual((result["request_id"], result["route_label"]), ("abc", "review"))
            events.record.assert_called_once_with("message", "saved", "sms", "spam", "review", True, "bf16")
            comment = service.decide(dict(REQUEST, domain="comments"))
            self.assertEqual(comment["route_label"], "deliver")
            self.assertNotIn("request_id", comment)
            self.assertEqual(service.metrics()["event_errors"], 1)


if __name__ == "__main__":
    unittest.main()
