import hashlib
import html
import math
import re
import unicodedata
from collections import Counter, defaultdict
from dataclasses import dataclass
from pathlib import Path
from zipfile import ZipFile

import numpy as np
from sklearn.model_selection import StratifiedGroupKFold

from .assets import DATA_SHA


EMAIL = re.compile(r"\b[\w.+-]+@[\w.-]+\.[a-z]{2,}\b", re.I)
LINK = re.compile(r"(?:https?://|www\.)\S+|\b(?:[\w-]+\.)+(?:com|co\.uk|org|net|biz|info)\b(?:/\S*)?", re.I)
PHONE = re.compile(r"(?<!\w)\+?\d(?:[ ().-]*\d){6,}(?!\w)")
LABELS = ("ham", "spam")


def normalize(text: str) -> str:
    text = unicodedata.normalize("NFKC", html.unescape(text)).casefold()
    text = EMAIL.sub(" emailtoken ", text)
    text = LINK.sub(" urltoken ", text)
    text = PHONE.sub(" phonetoken ", text)
    text = re.sub(r"[£$€]", " moneytoken ", text)
    text = re.sub(r"\d+", " numtoken ", text)
    return " ".join(text.split())


@dataclass(frozen=True)
class Message:
    id: str
    text: str
    label: int
    family: str


def template_families(texts: list[str]) -> list[int]:
    """Connect equal word sequences or longer templates with trigram Jaccard >= .80."""
    parent = list(range(len(texts)))

    def root(index):
        while index != parent[index]:
            parent[index] = parent[parent[index]]
            index = parent[index]
        return index

    def connect(a, b):
        a, b = root(a), root(b)
        parent[max(a, b)] = min(a, b)

    seen = {}
    shingles = []
    frequencies = Counter()
    for index, text in enumerate(texts):
        words = tuple(re.findall(r"\w+", text))
        if words in seen:
            connect(index, seen[words])
        seen[words] = index
        grams = set(zip(words, words[1:], words[2:])) if len(words) >= 7 else set()
        shingles.append(grams)
        frequencies.update(grams)

    # A pair reaching .80 must share a prefix gram in this global rarity order.
    inverted = defaultdict(list)
    for index, grams in enumerate(shingles):
        if not grams:
            continue
        ordered = sorted(grams, key=lambda g: (frequencies[g], g))
        prefix = ordered[:len(grams) - math.ceil(4 * len(grams) / 5) + 1]
        candidates = {j for g in prefix for j in inverted[g]}
        for j in candidates:
            other = shingles[j]
            if 5 * len(grams & other) >= 4 * len(grams | other):
                connect(index, j)
        for g in prefix:
            inverted[g].append(index)
    return [root(i) for i in range(len(texts))]


def clean(lines) -> tuple[list[Message], dict]:
    by_text = defaultdict(list)
    counts = dict(raw_rows=0, invalid_rows=0, conflict_rows=0, duplicate_rows=0)
    for line in lines:
        counts["raw_rows"] += 1
        label, sep, raw = line.partition("\t")
        text = normalize(raw)
        if not sep or label not in LABELS or not re.search(r"\w", text):
            counts["invalid_rows"] += 1
            continue
        by_text[text].append(LABELS.index(label))
    entries = []
    for text, labels in by_text.items():
        if len(set(labels)) > 1:
            counts["conflict_rows"] += len(labels)
            continue
        counts["duplicate_rows"] += len(labels) - 1
        identifier = hashlib.sha256(text.encode()).hexdigest()[:20]
        entries.append((identifier, text, labels[0]))
    entries.sort()
    if len({row[0] for row in entries}) != len(entries):
        raise ValueError("Message ID collision")
    families = template_families([entry[1] for entry in entries])
    rows = [Message(*entry, entries[fam][0]) for entry, fam in zip(entries, families)]
    counts.update(clean_rows=len(rows), families=len(set(families)),
                  multi_message_families=sum(n > 1 for n in Counter(families).values()))
    return rows, counts


def load_corpus(archive: Path):
    with ZipFile(archive) as source:
        raw = source.read("SMSSpamCollection")
    if hashlib.sha256(raw).hexdigest() != DATA_SHA:
        raise ValueError("Unexpected SMS collection contents")
    return clean(raw.decode("utf-8").splitlines())


def split(rows: list[Message], seed: int) -> dict[str, list[Message]]:
    """Six folds for training, one for review, one for validation, two for test."""
    rows = sorted(rows, key=lambda row: row.id)
    labels = [row.label for row in rows]
    groups = [row.family for row in rows]
    folds = StratifiedGroupKFold(n_splits=10, shuffle=True, random_state=seed)
    names = ("train",) * 6 + ("feedback", "validation", "test", "test")
    parts = {name: [] for name in names}
    for name, (_, indices) in zip(names, folds.split(np.zeros(len(rows)), labels, groups)):
        parts[name].extend(rows[i] for i in indices)
    # Use a stable, label-independent order for batch routing and benchmarks.
    for part in parts.values():
        part.sort(key=lambda row: row.id)
    return parts


def slice_names(text: str) -> list[str]:
    groups = []
    if len(text.split()) <= 6:
        groups.append("short_6_words")
    if any(token in text for token in ("urltoken", "phonetoken", "emailtoken")):
        groups.append("contact_or_url")
    if "moneytoken" in text:
        groups.append("currency")
    if not groups:
        groups.append("other")
    return groups
