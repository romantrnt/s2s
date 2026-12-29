"""Stress votes are scoped to one exact phrase. Only the caller edits the text."""

import asyncio
import math
import threading
from collections import Counter, OrderedDict
from concurrent.futures import ProcessPoolExecutor, ThreadPoolExecutor, wait
from multiprocessing import get_context
from time import monotonic

from .accent_models import CYR, VOWELS, Accentik, RUAccent, Vote


class StressUnavailable(RuntimeError):
    pass


class _Predictor:
    def __init__(self, kind, cfg, model=None):
        self.kind, self.cfg, self.model = kind, cfg, model

    def __call__(self, phrase):
        if self.model is None:
            self.model = (
                RUAccent(self.cfg.ru_dir)
                if self.kind == "ruaccent"
                else Accentik(self.cfg.graph, self.cfg.tokenizer)
            )
        return self.model(phrase)


def _init_worker(kind, cfg):
    global _model
    _model = _Predictor(kind, cfg)


def _infer(phrase):
    return _model(phrase)


def _valid(vote, word):
    return (
        isinstance(vote, Vote)
        and type(vote.offset) is int
        and 0 <= vote.offset < len(word)
        and word[vote.offset].lower() in VOWELS
        and math.isfinite(vote.confidence)
        and 0 <= vote.confidence <= 1
    )


def decide(word, primary, second, mode, accentik_floor=0.95, strategy="conservative"):
    """Return (vowel character offset or None, reason), without blending scores."""
    if mode == "off":
        return None, "off"
    if mode == "accentik":
        if not _valid(second, word):
            return None, "missing"
        return (
            (second.offset, "accepted")
            if second.confidence >= accentik_floor
            else (None, "weak")
        )
    if mode == "paired" and strategy != "conservative":
        if strategy not in ("balanced", "coverage"):
            raise ValueError("unknown pair strategy")
        # Missing means the running model supplied no vote for this span.
        # A corrupt vote, failed worker or conflict must never trigger rescue.
        if (primary is not None and not _valid(primary, word)) or (
            second is not None and not _valid(second, word)
        ):
            return None, "invalid"
        coverage = strategy == "coverage"
        if primary is None:
            if second and second.confidence >= (0.95 if coverage else 0.995):
                return second.offset, "accentik_only"
            return None, "missing"
        if second is None:
            if primary.confidence >= (0.98 if coverage and primary.homograph else 0.995):
                return primary.offset, "ruaccent_only"
            return None, "missing"
        if primary.offset != second.offset:
            return None, "disagree"
        if (
            coverage
            or second.confidence >= 0.90
            or (primary.confidence >= 0.90 and second.confidence >= 0.60)
        ):
            return primary.offset, "agreement"
    if not _valid(primary, word):
        return None, "missing"
    strong = primary.confidence >= (0.98 if primary.homograph else 0.995)
    if mode == "ruaccent":
        return (primary.offset, "accepted") if strong else (None, "weak")
    if not _valid(second, word):
        return None, "missing"
    if primary.offset != second.offset:
        return None, "disagree"
    if primary.confidence < (0.92 if primary.homograph else 0.985) or second.confidence < (
        0.5 if strong else 0.8
    ):
        return None, "weak"
    return primary.offset, "accepted"


class StressEngine:
    """One bounded job per model. A timed-out worker cannot accept more work until idle."""

    def __init__(self, cfg, *, providers=None):
        self.cfg = cfg
        self.stats = Counter()
        self.cache = OrderedDict()
        self.pending = {}
        self.lock = threading.Lock()
        self.closed = False
        self.ready = False
        self.lanes = {}
        names = {"off": [], "paired": ["ruaccent", "accentik"]}.get(cfg.mode, [cfg.mode])
        for name in names:
            if cfg.worker == "process":
                if providers:
                    raise ValueError("injected providers require thread workers")
                pool = ProcessPoolExecutor(
                    1,
                    mp_context=get_context("spawn"),
                    initializer=_init_worker,
                    initargs=(name, cfg),
                )
                self.lanes[name] = (pool, _infer)
            else:
                pool = ThreadPoolExecutor(1, thread_name_prefix=name)
                self.lanes[name] = (pool, _Predictor(name, cfg, (providers or {}).get(name)))

    def __enter__(self):
        return self

    def __exit__(self, *args):
        self.close()

    def close(self):
        self.closed = True
        for pool, _ in self.lanes.values():
            pool.shutdown(wait=False, cancel_futures=True)
        self.cache.clear()

    def _run(self, text, seconds):
        tasks = {}
        start = monotonic()
        for name, (pool, infer) in self.lanes.items():
            previous = self.pending.get(name)
            if previous and not previous.done():
                self.stats["busy"] += 1
                continue
            try:
                self.pending[name] = tasks[name] = pool.submit(infer, text)
            except RuntimeError:
                self.stats["error"] += 1
        done, _ = wait(tasks.values(), timeout=max(0, seconds - (monotonic() - start)))
        results = {}
        for name, job in tasks.items():
            if job not in done:
                self.stats["timeout"] += 1
                job.cancel()
                continue
            try:
                votes = job.result()
                if not isinstance(votes, dict):
                    raise TypeError
                results[name] = votes
            except Exception:
                self.stats["error"] += 1
            finally:
                self.pending.pop(name, None)
        if len(results) != len(self.lanes) and self.cfg.fallback == "error":
            raise StressUnavailable("stress worker unavailable or late")
        return results

    def _warm(self):
        if self.closed:
            raise StressUnavailable("engine closed")
        if not self.ready and self.lanes:
            responses = self._run("На двери висит замок.", 15)
            self.ready = True
            self.stats["warm_workers"] = len(responses)
        return self.stats["warm_workers"]

    def warmup(self):
        with self.lock:
            return self._warm()

    def positions(self, text, *, first=False):
        if self.closed:
            raise StressUnavailable("engine closed")
        if not self.lanes:
            return {}
        if len(text) > 220:
            self.stats["ineligible"] += 1
            return {}
        if not self.lock.acquire(blocking=False):
            if self.cfg.fallback == "error":
                raise StressUnavailable("stress engine busy")
            return {}
        try:
            self._warm()
            if text in self.cache:
                self.stats["hit"] += 1
                self.cache.move_to_end(text)
                return self.cache[text].copy()
            self.stats["miss"] += 1
            mode = self.cfg.mode
            seconds = (self.cfg.first_ms if first else self.cfg.later_ms) / 1000
            answers = self._run(text, seconds)
            if self.closed:
                return {}
            complete = len(answers) == len(self.lanes)
            if not complete:
                if self.cfg.fallback != "ruaccent" or "ruaccent" not in answers:
                    return {}
                mode = "ruaccent"
                self.stats["fallback"] += 1
            selected = {}
            for m in CYR.finditer(text):
                word = m[0].lower()
                if "ё" in word or sum(c in VOWELS for c in word) < 2:
                    continue
                span = m.span()
                index, reason = decide(
                    word,
                    answers.get("ruaccent", {}).get(span),
                    answers.get("accentik", {}).get(span),
                    mode,
                    self.cfg.accentik_floor,
                    self.cfg.strategy,
                )
                self.stats[reason] += 1
                if index is not None:
                    selected[span] = index
            if self.cfg.cache and complete and not self.closed:
                self.cache[text] = selected.copy()
                if len(self.cache) > self.cfg.cache:
                    self.cache.popitem(last=False)
            return selected
        finally:
            self.lock.release()

    def __call__(self, text, *, first=False):
        if "+" in text or "\u0301" in text or "<" in text:
            return text
        positions = self.positions(text, first=first)
        return CYR.sub(lambda m: mark(m[0], positions.get(m.span()), self.cfg.style), text)

    async def annotate(self, text, *, first=False):
        return await asyncio.to_thread(self, text, first=first)


def mark(word, offset, style):
    if offset is None:
        return word
    if style == "acute":
        return word[: offset + 1] + "\u0301" + word[offset + 1 :]
    return word[:offset] + "+" + word[offset:]
