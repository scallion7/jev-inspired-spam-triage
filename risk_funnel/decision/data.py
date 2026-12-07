import csv
import io
from dataclasses import dataclass
import hashlib
from zipfile import ZipFile

from ..assets import verified_file
from ..corpus import LABELS, Message, clean, normalize, template_families


VERSION = "sms-routing-v1"
SENDERS = ("unknown", "saved", "blocked")
ROUTES = ("deliver", "review", "quarantine")
OPTIONS = (
    ("ham", "personal or expected correspondence"),
    ("spam", "unsolicited promotion or deceptive solicitation"),
    ("deliver", "ordinary message and sender is not blocked"),
    ("review", "spam from a saved contact"),
    ("quarantine", "blocked sender or spam from an unknown sender"),
)
YOUTUBE_SHA = "bd6182891adb3cfc8334b82c062176dfbebc563bf0ba07e31c2645f916865a0a"
YOUTUBE_URL = "https://archive.ics.uci.edu/static/public/380/youtube+spam+collection.zip"
STANDARD = ((0, 1), (2, 3, 4))
PERMUTATIONS = (((1, 0), (2, 3, 4)), ((0, 1), (3, 4, 2)), ((1, 0), (4, 2, 3)))


def route_label(risk, sender):
    if sender == "blocked":
        return 2
    if not risk:
        return 0
    return 1 if sender == "saved" else 2


@dataclass(frozen=True)
class State:
    id: str
    text: str
    sender: str


def state(row):
    # Synthetic context is reproducible from the ID alone, before inspecting the label.
    bucket = int(row.id[:8], 16) % 10
    sender = "unknown" if bucket < 5 else ("saved" if bucket < 9 else "blocked")
    return State(row.id, row.text, getattr(row, "sender", sender))


def targets(rows):
    return [(r.label, route_label(r.label, state(r).sender)) for r in rows]


def second_corpus(cache, sms):
    archive = verified_file(cache / "uci-youtube.zip", YOUTUBE_URL, YOUTUBE_SHA)
    lines = []
    with ZipFile(archive) as source:
        for name in sorted(n for n in source.namelist() if n.startswith("Youtube") and n.endswith(".csv")):
            with source.open(name) as stream:
                for row in csv.DictReader(io.TextIOWrapper(stream, encoding="utf-8-sig", newline="")):
                    lines.append(f"{LABELS[int(row['CLASS'])]}\t{row['CONTENT']}")
    external, audit = clean(lines)
    families = template_families([r.text for r in [*sms, *external]])
    owned = set(families[:len(sms)])
    held = [r for r, family in zip(external, families[len(sms):]) if family not in owned]
    audit.update(held_out=len(held), excluded_sms_overlap=len(external) - len(held))
    return held, audit


@dataclass(frozen=True)
class ReturnedMessage(Message):
    sender: str
    reason: str


def incoming_cases(path, reserved):
    if path is None:
        return []
    rows = []
    with path.open(encoding="utf-8-sig", newline="") as stream:
        reader = csv.DictReader(stream)
        if not {"text","risk","sender","reason"} <= set(reader.fieldnames or []):
            raise ValueError("Field case CSV requires text, risk, sender and reason")
        for item in reader:
            text = normalize(item["text"] or "")
            if not text or item["risk"] not in LABELS or item["sender"] not in SENDERS or not (item["reason"] or "").strip():
                raise ValueError("Field cases require text, risk, sender and a review reason")
            key = hashlib.sha256(text.encode()).hexdigest()[:20]
            rows.append(ReturnedMessage(key, text, LABELS.index(item["risk"]), key, item["sender"], item["reason"].strip()))
    groups = template_families([r.text for r in [*reserved, *rows]])
    new = groups[len(reserved):]
    if set(new) & set(groups[:len(reserved)]) or len(new) != len(set(new)):
        raise ValueError("An incoming case duplicates a reserved or previously supplied template")
    return rows
