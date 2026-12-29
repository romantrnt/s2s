"""Offline stress providers. No model downloads or imports of checkpoint code."""

import math
import re
from dataclasses import dataclass
from pathlib import Path

import numpy as np

CYR = re.compile(r"[а-яёА-ЯЁ]+")
VOWELS = "аеёиоуыэюя"


@dataclass(frozen=True)
class Vote:
    offset: int
    confidence: float
    homograph: bool = False


class RUAccent:
    """Expose only scores attributable to the selected reading."""

    def __init__(self, directory):
        from ruaccent.v2.pipeline import Pipeline

        root = Path(directory).resolve(strict=True)
        if not all((root / name).is_dir() for name in ("homograph_small", "stress_small")):
            raise FileNotFoundError("missing local RUAccent small weights")

        class Local(Pipeline):
            @staticmethod
            def _resolve(*args, **kwargs):
                return root

        self.engine = Local("small", workdir=str(root), threads=1)
        self.engine.stress.CACHE_MAX = 0

    @staticmethod
    def votes(text, records):
        result = {}
        for row in records:
            word = row["word"]
            marked = row["out"]
            span = row["start"], row["end"]
            p = row.get("prob")
            kind = row["source"]
            if kind not in {"small", "homograph"} or p is None or not 0 <= p <= 1:
                continue
            if (
                text[slice(*span)] != word
                or marked.count("+") != 1
                or marked.replace("+", "") != word
            ):
                continue
            if kind == "homograph":
                choices = row.get("cands") or []
                scores = row.get("probs") or []
                if (
                    len(scores) < 2
                    or len(choices) != len(scores)
                    or not all(0 <= x <= 1 for x in scores)
                ):
                    continue
                best = int(np.argmax(scores))
                if (
                    choices[best] != marked
                    or abs(scores[best] - p) > 0.001
                    or abs(sum(scores) - 1) > 0.001
                ):
                    continue
            result[span] = Vote(marked.index("+"), float(p), kind == "homograph")
        return result

    def __call__(self, text):
        try:
            return self.votes(text, self.engine.analyze(text))
        finally:
            cache = getattr(self.engine.homograph.tok, "_cache", None)
            if cache is not None:
                cache.clear()


def encode(text, tokenizer):
    """Build a single audio-v3 stress-head batch using character offsets."""
    plain = text.translate(str.maketrans("ёЁ", "еЕ"))
    encoded = tokenizer.encode(plain)
    tokens = len(encoded.ids)
    if not 0 < tokens <= 128:
        return None
    pieces = [[] for _ in plain]
    for idx, (left, right) in enumerate(encoded.offsets):
        for pos in range(left, right):
            pieces[pos].append(idx)
    spans = {}
    for m in CYR.finditer(plain):
        positions = [i for i in range(*m.span()) if plain[i].lower() in VOWELS]
        if not positions:
            continue
        if not all(pieces[m.start() : m.end()]):
            return None
        spans[m.span()] = positions
    if not spans:
        return None
    width = max(map(len, spans.values()))
    dims = len(spans), width
    ids = np.full((1, ((tokens + 7) // 8) * 8), 50283, dtype=np.int64)
    ids[0, :tokens] = encoded.ids
    attention = np.zeros_like(ids)
    attention[0, :tokens] = 1
    arrays = dict(
        tokens=ids,
        attention=attention,
        word_first=np.array([pieces[a][0] for a, b in spans], dtype=np.int64),
        word_last=np.array([pieces[b - 1][-1] for a, b in spans], dtype=np.int64),
        valid=np.zeros(dims, dtype=bool),
        scalars=np.zeros((*dims, 4), dtype=np.float32),
    )
    for key in ("letters", "count", "rank", "candidate_first", "candidate_last"):
        arrays[key] = np.zeros(dims, dtype=np.int64)
    for row, ((left, right), positions) in enumerate(spans.items()):
        n = len(positions)
        size = right - left
        arrays["valid"][row, :n] = True
        arrays["count"][row, :n] = min(n, 63)
        for j, pos in enumerate(positions):
            arrays["candidate_first"][row, j] = pieces[pos][0]
            arrays["candidate_last"][row, j] = pieces[pos][-1]
            arrays["letters"][row, j] = VOWELS.index(plain[pos].lower())
            arrays["rank"][row, j] = min(j, 63)
            arrays["scalars"][row, j] = [
                (pos - left) / size,
                (right - pos - 1) / size,
                j / max(1, n - 1),
                1 / size,
            ]
    return arrays, spans


class Accentik:
    """Russian word stress based on Accentik by TeraSpace, audio-v3 FP32 ONNX."""

    def __init__(self, graph, tokenizer):
        import onnxruntime as ort
        from tokenizers import Tokenizer

        self.tokenizer = Tokenizer.from_file(str(Path(tokenizer).resolve(strict=True)))
        self.tokenizer.no_truncation()
        self.tokenizer.no_padding()
        opts = ort.SessionOptions()
        opts.intra_op_num_threads = 1
        opts.inter_op_num_threads = 1
        opts.add_session_config_entry("session.intra_op.allow_spinning", "0")
        self.session = ort.InferenceSession(
            str(Path(graph).resolve(strict=True)),
            sess_options=opts,
            providers=["CPUExecutionProvider"],
        )

    def __call__(self, text):
        try:
            batch = encode(text, self.tokenizer)
        finally:
            clear = getattr(self.tokenizer.model, "_clear_cache", None)
            if clear:
                clear()
        if batch is None:
            return {}
        inputs, spans = batch
        scores = self.session.run(["logits"], inputs)[0]
        if scores.shape != inputs["valid"].shape:
            raise ValueError("unexpected Accentik output")
        out = {}
        for logits, (span, positions) in zip(scores, spans.items(), strict=True):
            logits = logits[: len(positions)].astype(np.float64)
            if not np.all(np.isfinite(logits)):
                continue
            best = int(logits.argmax())
            score = 1 / math.fsum(np.exp(logits - logits[best]))
            out[span] = Vote(positions[best] - span[0], score)
        return out
