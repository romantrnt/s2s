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

    def _boundary(self, final, pause=False):
        text = self.pending
        cfg = self.options
        target = cfg.first if self.initial else cfg.target
        if "<" in text and re.search(r"<(?:[A-Za-z/!?]|$)", text):
            if len(text) > cfg.maximum:
                raise ValueError("marked segment exceeds chunk maximum")
            return len(text) if final else 0
        cap = cfg.first_words if self.initial else cfg.later_words
        limit = None
        if cap:
            for index, match in enumerate(re.finditer(r"\S+", text)):
                if index == cap:
                    limit = match.start()
                    break
        fences = []
        for mark in STOP.finditer(text):
            end = mark.end()
            if end > cfg.maximum or (limit is not None and end > limit):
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
        if limit is not None and limit <= cfg.maximum:
            if fences:
                return fences[-1]
            # Prefer later clause ends over arbitrary word breaks.
            clauses = [
                m.end()
                for m in re.finditer(r"[,;:—]\s+", text[:limit])
                if len(text[: m.end()].split()) * 2 >= cap
            ]
            return clauses[-1] if clauses else limit
        if fences and (pause or len(text) >= target):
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

    def on_pause(self):
        """Release at most one complete sentence group with actual lookahead."""
        end = self._boundary(False, pause=True)
        if not end:
            return []
        value = self.pending[:end].strip()
        self.pending = self.pending[end:].lstrip()
        if not any(c.isalnum() for c in value):
            return []
        self.initial = False
        return [value]

    def flush(self):
        return self._drain(True)


# Opaque spans are copied byte-for-byte, including whitespace and digit sequences.
OPAQUE = re.compile(
    r"""(<(?:[^>"']|"[^"]*"|'[^']*')*>|&(?:\w+|#\d+);|https?://[^\s<>]+|[\w.+-]+@[\w.-]+\.\w+|(?:\x60[^\x60]*\x60)|\{\{[^{}]*\}\})"""
)
WORD = re.compile(r"(?<![\w+])(?:\+?[а-яё]\u0301?)+(?!\w)", re.I)


def _table(mapping):
    if not mapping:
        return None
    if "" in mapping or len(mapping) > 4096:
        raise ValueError("invalid pronunciation table")
    return re.compile(
        r"(?<![\w+])(?:"
        + "|".join(re.escape(k) for k in sorted(mapping, key=len, reverse=True))
        + r")(?![\w\u0301])"
    )


class Normalizer:
    """A reusable language profile, independent of the speech provider."""

    def __init__(
        self, cfg, profile=None, stress=None, *, providers=None, before=None, after=None
    ):
        from .config import Profile, Stress
        from .stress import StressEngine

        self.cfg = cfg
        self.profile = profile or Profile()
        self.before = before
        self.after = after
        self.accent = None
        self.counted = None
        if cfg.accent_dir and stress and stress.mode != "off":
            raise ValueError("select one accent configuration")
        self.engine = StressEngine(stress or Stress(), providers=providers)
        self.mapping = {**self.profile.pronunciations, **cfg.lexicon}
        self.exceptions = _table(self.mapping)
        self.abbreviations = _table(self.profile.abbreviations)

    def close(self):
        self.engine.close()

    def _segment(self, text, first):
        from .stress import mark

        text = re.sub(r"\s+", " ", unicodedata.normalize("NFC", text))
        if self.before:
            text = self.before(text)
        if self.abbreviations:
            text = self.abbreviations.sub(lambda m: self.profile.abbreviations[m[0]], text)
        if self.profile.counted_ru:
            from .morphology import CountedNouns

            if self.counted is None:
                self.counted = CountedNouns()
            text = self.counted.expand(text, self.exceptions)
        if (
            self.cfg.numbers_ru
            or self.profile.dates_ru
            or self.profile.clock_ru
            or self.profile.units_ru
        ):
            from .numbers_ru import expand

            text = expand(
                text,
                dates=self.profile.dates_ru,
                numbers=self.cfg.numbers_ru,
                units=self.profile.units_ru,
                clock=self.profile.clock_ru,
            )
        if len(text) > 16384:
            raise ValueError("expanded text exceeds budget")
        replacements = {}
        if self.exceptions:
            for m in self.exceptions.finditer(text):
                replacements[m.span()] = self.mapping[m[0]]
        matches = list(WORD.finditer(text))
        words = [m[0].casefold() for m in matches]
        for i, m in enumerate(matches):
            a, b = m.span()
            if any(x < b and y > a for x, y in replacements):
                continue
            if "+" in m[0] or "\u0301" in m[0]:
                replacements[m.span()] = m[0]
                continue
            for rule in self.profile.homographs:
                if words[i] != rule.word.casefold():
                    continue
                if rule.before and (
                    i == 0
                    or words[i - 1] != rule.before.casefold()
                    or not text[matches[i - 1].end() : a].isspace()
                ):
                    continue
                if rule.after and (
                    i + 1 == len(words)
                    or words[i + 1] != rule.after.casefold()
                    or not text[b : matches[i + 1].start()].isspace()
                ):
                    continue
                reading = rule.reading
                if m[0].isupper():
                    reading = reading.upper()
                elif m[0].istitle():
                    reading = (
                        reading.title()
                        if "+" not in reading
                        else re.sub("[а-яё]", lambda z: z[0].upper(), reading, count=1)
                    )
                replacements[m.span()] = reading
                break
        if matches and self.engine.lanes:
            # Model offsets refer to unmarked input. Keep both edges for each
            # original span so supplied marks never shift a following vote.
            offsets = [0]
            cleaned = []
            for i, ch in enumerate(text):
                if not (
                    ch == "\u0301"
                    or (ch == "+" and text[i + 1 : i + 2].lower() in set("аеёиоуыэюя"))
                ):
                    cleaned.append(ch)
                offsets.append(len(cleaned))
            raw = self.engine.positions("".join(cleaned), first=first)
            votes = {
                m.span(): raw[key]
                for m in matches
                if (key := (offsets[m.start()], offsets[m.end()])) in raw
            }
            for m in matches:
                if m.span() not in votes or any(
                    x < m.end() and y > m.start() for x, y in replacements
                ):
                    continue
                replacements[m.span()] = mark(m[0], votes[m.span()], self.engine.cfg.style)
        if self.cfg.accent_dir and matches:
            from .accent_models import RUAccent

            if self.accent is None:
                self.accent = RUAccent(self.cfg.accent_dir)
            for row in self.accent.engine.analyze(text):
                a, b = row["start"], row["end"]
                if any(x < b and y > a for x, y in replacements):
                    continue
                if text[a:b] == row["word"]:
                    replacements[a, b] = row["out"]
        result = []
        cursor = 0
        for (a, b), reading in sorted(replacements.items()):
            if a < cursor:
                continue
            result.extend((text[cursor:a], reading))
            cursor = b
        result.append(text[cursor:])
        rendered = "".join(result)
        return self.after(rendered) if self.after else rendered

    def __call__(self, text, *, first=False):
        if len(text) > 16384:
            raise ValueError("normalization budget exceeded")
        parts = OPAQUE.split(text) if self.profile.protect_markup else [text]
        rendered = "".join(
            self._segment(p, first) if i % 2 == 0 and p else p for i, p in enumerate(parts)
        ).strip()
        if (
            self.cfg.engine in ("vox", "shtorm")
            and rendered
            and not STOP.search(rendered[-1:])
            and not re.search(r"""[.?!…][»”’"')\]}]+$""", rendered)
            and not (len(parts) > 1 and not parts[-1].strip())
        ):
            rendered = rendered.rstrip(",") + "."
        return rendered
