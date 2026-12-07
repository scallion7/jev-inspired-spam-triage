import hashlib
import tempfile
import unittest
from dataclasses import replace
from itertools import combinations
from pathlib import Path

import numpy as np

from risk_funnel.assets import verified_file
from risk_funnel.corpus import Message, clean, normalize, split, template_families
from risk_funnel.fast import FastModel
from risk_funnel.feedback import export_queue, review_labels, review_queue
from risk_funnel.metrics import best_threshold, metrics, paired_delta
from risk_funnel.routing import Policy, infer, routed_indices


class DataTests(unittest.TestCase):
    def test_cleaning_accounts_for_every_input_row(self):
        rows, s = clean(["ham\tMail ME at A@example.com", "ham\tmail me at b@other.net",
                         "spam\tCall 123456789", "ham\tCall 765432198",
                         "spam\tFree £50 today!", "oops", "ham\t  "])
        self.assertEqual((s["raw_rows"], s["invalid_rows"], s["conflict_rows"], s["duplicate_rows"]), (7, 2, 2, 1))
        self.assertEqual(len(rows), 2)
        self.assertTrue(all(normalize(r.text) == r.text for r in rows))

    def test_related_templates_share_a_family(self):
        base = "today collect a free ticket for the weekend trip from the travel desk near the local station"
        families = template_families([base, base + " now", base.upper().lower(), "your meeting is confirmed"])
        self.assertEqual(families[:3], [0, 0, 0])
        self.assertNotEqual(families[0], families[3])

    def test_split_reproducible_and_family_disjoint(self):
        rows = [Message(f"id-{i}", f"message {i}", (i // 2) % 3 == 0, f"g-{i//2}") for i in range(200)]
        parts = split(rows, 42)
        self.assertEqual(parts, split(list(reversed(rows)), 42))
        for a, b in combinations(parts.values(), 2):
            self.assertFalse({r.family for r in a} & {r.family for r in b})
        self.assertEqual(sum(map(len, parts.values())), len(rows))

    def test_corrupt_download_preserves_previous_file(self):
        with tempfile.TemporaryDirectory() as tmp:
            directory = Path(tmp)
            src, dest = directory / "source", directory / "cached"
            src.write_bytes(b"verified")
            expected = hashlib.sha256(b"verified").hexdigest()
            verified_file(dest, src.as_uri(), expected)
            src.write_bytes(b"unexpected")
            with self.assertRaisesRegex(ValueError, "Checksum"):
                verified_file(dest, src.as_uri(), "0" * 64)
            self.assertEqual(dest.read_bytes(), b"verified")


class ReviewTests(unittest.TestCase):
    def setUp(self):
        self.rows = [Message(str(i), ("free offer now " if i % 2 else "see you later ") + str(i),
                             i % 2, str(i)) for i in range(24)]
        self.fast = FastModel.fit(self.rows, 42)

    def test_queue_is_blind_and_partial_review_is_supported(self):
        queue = review_queue(self.rows, self.fast, 5)
        flipped = review_queue([replace(r, label=1-r.label) for r in self.rows], self.fast, 5)
        self.assertEqual([r.id for r, _ in queue], [r.id for r, _ in flipped])
        with tempfile.TemporaryDirectory() as tmp:
            path = Path(tmp) / "queue.csv"
            export_queue(queue, path)
            with self.assertRaisesRegex(ValueError, "at least one"):
                review_labels(queue, path)
            key = queue[0][0].id
            path.write_text(f"id,review_label\n{key},spam\n{queue[1][0].id},\n")
            self.assertEqual(review_labels(queue, path), {key: 1})
            for extra in (f"{key},ham", "foreign-id,spam"):
                path.write_text(f"id,review_label\n{key},spam\n{extra}\n")
                with self.assertRaisesRegex(ValueError, "out-of-queue"):
                    review_labels(queue, path)

    def test_saved_fast_predicts_identical_scores(self):
        with tempfile.TemporaryDirectory() as tmp:
            path = Path(tmp) / "fast"
            self.fast.save(path)
            texts = [r.text for r in self.rows] + ["unknown vocabulary only"]
            np.testing.assert_array_equal(self.fast.scores(texts), FastModel.load(path).scores(texts))


class RecordingModel:
    def __init__(self):
        self.seen = []

    def scores(self, texts):
        self.seen.extend(texts)
        return np.array(texts, dtype=float)


class PolicyTests(unittest.TestCase):
    def test_cap_is_hard_in_every_window_and_only_routed_rows_are_scored(self):
        fast, expert = RecordingModel(), RecordingModel()
        texts = [".4", ".49", ".1", ".3", ".2", ".51", ".8", ".7", ".6"]
        _, routed, _ = infer(texts, fast, expert, Policy(.5, .4, 4, .25))
        self.assertEqual(expert.seen, [".49", ".51"])
        self.assertEqual(len(fast.seen), len(texts))
        self.assertEqual(list(np.flatnonzero(routed)), [1, 5])
        _, routed, _ = infer(texts, fast, None, Policy(.5, .5, 4, 0))
        self.assertFalse(routed.any())
        _, routed, _ = infer(texts, None, expert, Policy(.5, .5, 4, 1, True))
        self.assertTrue(routed.all())

    def test_routing_ties_and_decimal_limits(self):
        self.assertEqual(list(routed_indices(np.full(100, .5), .5, .29)), list(range(29)))
        self.assertFalse(len(routed_indices(np.array([.5]), .5, .1)))

    def test_confusion_and_paired_interval(self):
        y, p = [0, 1, 1, 0], [0, 1, 0, 1]
        m = metrics(y, p)
        self.assertEqual((m["tn"], m["fp"], m["fn"], m["tp"], m["f1"]), (1, 1, 1, 1, .5))
        ci = paired_delta(y, p, p, ["a", "a", "b", "c"], 42)
        self.assertEqual((ci["delta"], ci["low"], ci["high"]), (0., 0., 0.))
        self.assertEqual(best_threshold([0, 1], np.array([.1, .9])), .5)
