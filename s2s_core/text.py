"""Incremental, bounded segmentation shared by command line and library."""

import re
import unicodedata

from .config import Boundaries

STOP = re.compile(r"""[.!?…。！？]+[»”’"')\]}]*""")
ABBR = {
    "mr",
    "mrs",
    "dr",
    "prof",
    "ms",
    "sr",
    "sra",
    "srta",
    "dra",
    "напр",
    "т.е",
    "т.д",
    "каб",
    "г",
    "мин",
    "сек",
    "ч",
    "янв",
    "фев",
    "мар",
    "апр",
    "июн",
    "июл",
    "авг",
    "сен",
    "окт",
    "ноя",
    "дек",
}


class SentenceChunker:
    def __init__(self, options=None):
        self.options = options or Boundaries()
        self.pending = ""
        self.initial = True

    def _boundary(self, final):
        text = self.pending
        cfg = self.options
        target = cfg.first if self.initial else cfg.target
        fences = []
        for mark in STOP.finditer(text):
            end = mark.end()
            if end > cfg.maximum:
                break
            tail = text[end:]
            if not final and not tail.strip():
                break
            if tail and not tail[0].isspace() and mark[0][0] not in "。！？":
                continue
            if mark[0] == "." and tail.strip():
                word = re.search(r"[\w.]+$", text[: mark.start()])
                previous = word[0] if word else ""
                if (
                    previous.lower() in ABBR
                    and "\n" not in tail[: len(tail) - len(tail.lstrip())]
                ):
                    continue
                if len(previous) == 1 and previous.isupper():
                    continue
                if previous.isdigit() and tail.lstrip()[0].isdigit():
                    continue
            fences.append(end)
            if (
                len(fences) == 1
                and self.initial
                and cfg.merge_opener
                and end <= 22
                and len(text[:end].split()) <= 2
                and "?" not in mark[0]
            ):
                continue
            if len(fences) >= cfg.sentences or end >= target:
                return end
        if fences and len(text) >= target:
            return fences[-1]
        if len(text) > cfg.maximum:
            # At the hard bound prefer clauses, then spaces. Never split a word.
            for pattern in (r"[,;:—]\s", r"\s"):
                cuts = list(re.finditer(pattern, text[: cfg.maximum + 1]))
                if cuts:
                    return cuts[-1].end() - 1
            raise ValueError("unbroken token exceeds chunk maximum")
        return len(text) if final else 0

    def _drain(self, final):
        result = []
        while self.pending:
            end = self._boundary(final)
            if not end:
                break
            value = self.pending[:end].strip()
            self.pending = self.pending[end:].lstrip()
            if any(c.isalnum() for c in value):
                result.append(value)
                self.initial = False
        return result

    def feed(self, delta):
        if len(delta) > 16384:
            raise ValueError("oversized text delta")
        self.pending = (self.pending + delta).lstrip()
        return self._drain(False)

    def flush(self):
        return self._drain(True)


class Normalizer:
    def __init__(self, cfg):
        self.cfg = cfg
        self.accent = None

    def __call__(self, text):
        cfg = self.cfg
        text = " ".join(unicodedata.normalize("NFC", text).split())
        if cfg.numbers_ru:
            from .numbers_ru import expand

            text = expand(text)
        if cfg.accent_dir:
            if self.accent is None:
                from pathlib import Path

                from ruaccent.v2.pipeline import TIERS, Pipeline

                root = Path(cfg.accent_dir)
                if not (root / TIERS["small"][0]).is_dir():
                    raise FileNotFoundError("missing RUAccent small tier")
                self.accent = Pipeline("small", workdir=str(root), threads=1)
            text = self.accent.process_all(text)
        for word, pronunciation in cfg.lexicon.items():
            text = re.sub(
                r"(?<!\w)" + re.escape(word) + r"(?!\w)",
                lambda _, pronunciation=pronunciation: pronunciation,
                text,
            )
        if (
            cfg.engine in ("vox", "shtorm")
            and not STOP.search(text[-1:])
            and not re.search(r"""[.?!…][»”’"')\]}]+$""", text)
        ):
            text = text.rstrip(",") + "."
        return text
