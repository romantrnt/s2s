"""Read simple Russian numerals and explicit calendar dates."""

import re
from datetime import date

from num2words import num2words

MONTHS = (
    "января февраля марта апреля мая июня июля августа сентября октября ноября декабря".split()
)
DATE = re.compile(r"(?<!\w)(?:\d{2}\.\d{2}\.\d{4}|\d{4}-\d{2}-\d{2})(?!\w)")
NUMBER = re.compile(r"(?<![\w.])[-−+]?\d{1,12}(?:[.,]\d{1,6})?(?!\w)")


def _number(m):
    raw = m[0].replace(",", ".").replace("−", "-")
    prefix = {"-": "минус ", "+": "плюс "}.get(raw[0], "")
    raw = raw.lstrip("+-")
    if raw.startswith("0") and len(raw) > 1 and "." not in raw:
        return prefix + " ".join(num2words(int(x), lang="ru") for x in raw)
    return prefix + num2words(raw, lang="ru")


def expand(text, *, dates=False, numbers=True):
    def plain(s):
        return NUMBER.sub(_number, s) if numbers else s

    if not dates:
        return plain(text)
    out = []
    end = 0
    for match in DATE.finditer(text):
        out.append(plain(text[end : match.start()]))
        raw = match[0]
        try:
            d = date.fromisoformat(raw if "-" in raw else "-".join(reversed(raw.split("."))))
            day = num2words(d.day, lang="ru", to="ordinal", gender="neuter")
            year = num2words(d.year, lang="ru", to="ordinal", case="genitive")
            out.append(f"{day} {MONTHS[d.month - 1]} {year} года")
        except ValueError:
            out.append(raw)
        end = match.end()
    return "".join(out) + plain(text[end:])
