"""Score independent fixtures without timing skipped worker calls as inference."""

import argparse
import re
import subprocess
import sys
from collections import Counter
from statistics import median, quantiles
from time import perf_counter

from examples.stress_cases import CALIBRATION, HOLDOUT, PROTECTED
from s2s_core import Config, Normalizer, Profile, Stress
from s2s_core.config import Speech

MODES = ("ruaccent", "accentik", "conservative", "balanced", "coverage")


def make(cfg, mode, cache=0):
    paired = mode not in ("ruaccent", "accentik")
    settings = Stress(
        mode="paired" if paired else mode,
        strategy=mode if paired else "conservative",
        ru_dir=cfg.ru_dir,
        graph=cfg.graph,
        tokenizer=cfg.tokenizer,
        fallback="error",
        cache=cache,
        first_ms=500,
        later_ms=500,
    )
    return Normalizer(Speech(), Profile(pronunciations={"маршрут": "маршр+ут"}), settings)


def score(line, out):
    text = line.replace("+", "")
    if out.replace("+", "") != text:
        raise AssertionError("text changed")
    marks = {m.start() - j for j, m in enumerate(re.finditer(r"\+", out))}
    target = line.index("+")
    span = next(m for m in re.finditer("[а-яё]+", text, re.I) if m.start() <= target < m.end())
    included = {i for i in marks if span.start() <= i < span.end()}
    return "ok" if included == {target} else "wrong" if included else "skip"


def summary(times):
    return "/".join(
        f"{t:.3f}" for t in [median(times), quantiles(times, n=100, method="inclusive")[94]]
    )


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("config")
    parser.add_argument("--test", action="store_true")
    parser.add_argument("--cold", type=int, default=0)
    parser.add_argument("--once", choices=MODES, help=argparse.SUPPRESS)
    args = parser.parse_args()
    cfg = Config.load(args.config).stress
    if args.once:
        t = perf_counter()
        n = make(cfg, args.once)
        try:
            n("Новый телефон работает.", first=True)
        finally:
            elapsed = 1000 * (perf_counter() - t)
            n.close()
        print(elapsed)
        return
    groups = HOLDOUT if args.test else {"calibration": CALIBRATION}
    for mode in MODES:
        if args.cold >= 2:
            cold = [
                float(
                    subprocess.check_output(
                        [
                            sys.executable,
                            "-m",
                            "examples.stress_quality",
                            args.config,
                            "--once",
                            mode,
                        ]
                    )
                )
                for _ in range(args.cold)
            ]
            print(mode, "cold", summary(cold), flush=True)
        for cache in (0, 256):
            n = make(cfg, mode, cache)
            counts = Counter()
            times = []
            try:
                n.engine.warmup()
                for run in range(4):
                    for group, rows in groups.items():
                        for line in rows:
                            text = line.replace("+", "")
                            t = perf_counter()
                            out = n(text, first=True)
                            if run:
                                times.append(1000 * (perf_counter() - t))
                            elif not cache:
                                counts[group, score(line, out)] += 1
                if cache and n.engine.stats["hit"] < len(times):
                    raise AssertionError("cache miss")
                if not cache:
                    if args.test:
                        for text, expected in PROTECTED:
                            if n(text) != expected:
                                raise AssertionError((mode, text, n(text)))
                    print(
                        {
                            g: tuple(counts[g, k] for k in ("ok", "wrong", "skip"))
                            for g in groups
                        }
                    )
                    print(
                        mode,
                        tuple(
                            sum(counts[g, k] for g in groups) for k in ("ok", "wrong", "skip")
                        ),
                        dict(n.engine.stats),
                    )
                print(
                    mode,
                    "cached" if cache else "warm",
                    summary(times),
                    "over50",
                    sum(t > 50 for t in times),
                    flush=True,
                )
            finally:
                n.close()


if __name__ == "__main__":
    main()
