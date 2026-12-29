"""Run locally with licensed models. No text or audio logs."""

import argparse
import statistics
import time

from s2s_core import Config, StressEngine

CASES = [
    "На холме стоит старинный з+амок.",
    "Я закрыл дверной зам+ок.",
    "На столе стоит молок+о.",
    "Вдали видна высокая гор+а.",
    "Рядом с домом шумит рек+а.",
    "На ветке сидит вор+она.",
    "Мы купили новую маш+ину.",
    "За окном наступила весн+а.",
    "В корзине лежит +яблоко.",
    "На стене висит карт+ина.",
    "Завтра будет хорошая пог+ода.",
    "Вечером открыли окн+о.",
]


# Additional manually labeled contrastive pairs. Never used for threshold selection.
HOLDOUT = [
    "Мы купили пшеничную мук+у.",
    "Эту м+уку трудно вынести.",
    "В школе открылись новые кружк+и.",
    "На полке стоят кр+ужки.",
    "Ребёнок начал пл+акать.",
    "Пора плат+ить за билет.",
    "Я м+ою посуду.",
    "Он взял мо+ю книгу.",
    "Печник сложил п+ечи.",
    "Дрова лежат у печ+и.",
    "Здесь много чистой вод+ы.",
    "В+оды озера спокойны.",
    "Сегодня я звон+ю домой.",
    "Он позвон+ит завтра.",
    "Книга ст+оит недорого.",
    "У входа сто+ит автобус.",
    "Стрелок попал в миш+ень.",
    "Повар прочитал рец+епт.",
    "Мы пришли уж+е давно.",
    "Тропа стала +уже.",
    "Я купил новый атл+ас для платья.",
    "Открой географический +атлас.",
    "Садовник собирает семен+а.",
    "На снегу видны след+ы.",
]


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("config")
    p.add_argument("--rounds", type=int, default=10)
    p.add_argument("--worker", choices=["thread", "process"], default="thread")
    p.add_argument("--holdout", action="store_true")
    args = p.parse_args()
    cases = HOLDOUT if args.holdout else CASES
    cfg = Config.load(args.config).stress
    if cfg.mode != "paired" or args.rounds < 1:
        p.error("need paired configuration and positive rounds")
    for mode in ("ruaccent", "accentik", "paired"):
        settings = cfg.model_copy(
            update=dict(
                mode=mode,
                strategy="conservative",
                cache=0,
                style="plus",
                fallback="abstain",
                worker=args.worker,
            )
        )
        with StressEngine(settings) as engine:
            if engine.warmup() != len(engine.lanes):
                raise RuntimeError("model startup failed")
            for sentence in CASES:
                engine(sentence.replace("+", ""), first=True)
            if engine.stats["busy"] or engine.stats["timeout"]:
                raise RuntimeError("warm path exceeded deadline")
            engine.stats.clear()
            times = []
            correct = wrong = skipped = 0
            for run in range(args.rounds):
                for case in cases:
                    plain = case.replace("+", "")
                    start = time.perf_counter()
                    result = engine(plain, first=True)
                    times.append(1000 * (time.perf_counter() - start))
                    if any(engine.stats[k] for k in ("busy", "timeout", "error")):
                        raise RuntimeError("invalid timing sample, check deadlines")
                    if run == 0:
                        for ref, out in zip(case.split(), result.split(), strict=True):
                            if "+" in ref:
                                if "+" not in out:
                                    skipped += 1
                                elif ref == out:
                                    correct += 1
                                else:
                                    wrong += 1
            print(
                mode,
                "correct/wrong/skipped",
                correct,
                wrong,
                skipped,
                "ms p50/p95",
                round(statistics.median(times), 2),
                round(statistics.quantiles(times, n=100, method="inclusive")[94], 2),
                dict(engine.stats),
                flush=True,
            )


if __name__ == "__main__":
    main()
