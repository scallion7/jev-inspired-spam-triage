import csv
import hashlib
import io
from collections import defaultdict
from zipfile import ZipFile

from ..assets import corpus_asset, verified_file
from ..corpus import LABELS, load_corpus, normalize
from .data import YOUTUBE_SHA, YOUTUBE_URL, ReturnedMessage
from .governance import evaluation_labels


def csv_rows(path):
    with path.open(encoding="utf-8", newline="") as stream:
        return list(csv.DictReader(stream))


def fingerprint(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def reference_messages(reference, cache):
    sms, _ = load_corpus(corpus_asset(cache))
    messages = {r.id: r for r in sms}
    if (reference/"incoming-cases.csv").exists():
        for r in csv_rows(reference/"incoming-cases.csv"):
            messages[r["id"]] = ReturnedMessage(r["id"], r["text"], int(r["risk"]), r["id"], r["sender"], r["reason"])
    return messages


def reference_partition(messages, ledger, name):
    rows = [messages[k] for k in sorted(ledger) if ledger[k]["split"] == name]
    return evaluation_labels(rows, ledger)


def video_metadata(cache, cases):
    known = {c["id"] for c in cases}
    sources, authors = defaultdict(set), defaultdict(set)
    path = verified_file(cache/"uci-youtube.zip", YOUTUBE_URL, YOUTUBE_SHA)
    with ZipFile(path) as archive:
        for name in sorted(n for n in archive.namelist() if n.startswith("Youtube") and n.endswith(".csv")):
            video = name.split("-")[0]
            with archive.open(name) as stream:
                for raw in csv.DictReader(io.TextIOWrapper(stream, encoding="utf-8-sig", newline="")):
                    key = hashlib.sha256(normalize(raw["CONTENT"]).encode()).hexdigest()[:20]
                    if key in known:
                        sources[key].add(video)
                        author = raw["AUTHOR"].strip().casefold()
                        if author:
                            authors[key].add(hashlib.sha256(author.encode()).hexdigest())
    if set(sources) != known:
        raise ValueError("Source video metadata does not cover the original cleaned comment set")
    return {k: dict(videos=sorted(sources[k]), authors=sorted(authors[k])) for k in sorted(known)}


def video_split(cases, metadata, seed, per_video):
    """Reserve entire videos, then purge shared authors and template families before fitting."""
    by_id = {c["id"]: c for c in cases}

    def remaining(keys, reserved):
        families = {by_id[k]["family"] for k in reserved}
        authors = {a for k in reserved for a in metadata[k]["authors"]}
        return {k for k in keys - reserved if by_id[k]["family"] not in families
                and authors.isdisjoint(metadata[k]["authors"])}

    ids = set(by_id)
    hold = {k for k in ids if {"Youtube04", "Youtube05"}.intersection(metadata[k]["videos"])}
    eligible = remaining(ids, hold)
    valid = {k for k in eligible if "Youtube03" in metadata[k]["videos"]}
    eligible = remaining(eligible, valid)
    support, used = {}, set()
    for video in ("Youtube01", "Youtube02"):
        candidates = [k for k in eligible if video in metadata[k]["videos"]]
        candidates.sort(key=lambda k: hashlib.sha256(f"{seed}:{video}:{k}".encode()).digest())
        count = 0
        for k in candidates:
            family = by_id[k]["family"]
            if family in used:
                continue
            support[k] = video
            used.add(family)
            count += 1
            if count == per_video:
                break
        if count != per_video:
            raise ValueError(f"{video} has insufficient disjoint support families for {per_video} labels")
    if not hold or not valid:
        raise ValueError("Both whole-video evaluation and calibration sets are required")
    return support, valid, hold


def feedback_selection(pool, risk, ledger, limit, seed):
    """Rank without outcomes. Consult governance only after each candidate reaches the queue."""
    import numpy as np

    if not 0 < limit <= len(pool):
        raise ValueError("Invalid admitted feedback count")
    orders = {
        "uncertain": sorted(range(len(pool)), key=lambda i: (abs(risk[i] - .5), pool[i].id)),
        "random": np.random.default_rng(seed).permutation(len(pool)),
    }
    logs = {}
    for strategy, order in orders.items():
        log, count = [], 0
        for i in order:
            r = pool[i]
            label = ledger[r.id]["final_label"]
            log.append(dict(id=r.id, p_spam=float(risk[i]), status=ledger[r.id]["status"],
                            admitted=bool(label), reference=LABELS[r.label], training_label=label))
            count += bool(label)
            if count == limit:
                break
        if count != limit:
            raise ValueError("Insufficient governed feedback for equal-sized batches")
        logs[strategy] = log
    return logs
