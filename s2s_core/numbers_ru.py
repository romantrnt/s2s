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


# Forms in order: nominative singular, genitive singular, genitive plural,
# dative singular, dative plural. Only explicit unit codes trigger agreement.
UNITS = {
    "ч": ("masculine", "час часа часов часу часам"),
    "мин": ("feminine", "минута минуты минут минуте минутам"),
    "км": ("masculine", "километр километра километров километру километрам"),
    "м": ("masculine", "метр метра метров метру метрам"),
    "кг": ("masculine", "килограмм килограмма килограммов килограмму килограммам"),
    "л": ("masculine", "литр литра литров литру литрам"),
}
MEASURE = re.compile(r"(?<![\w.,+−-])(\d{1,6})[ \u00a0]*(км|кг|мин|л|ч|м)(?!\w)")
CLOCK = re.compile(r"(?<![\w:])(\d{1,2}):(\d{2})(?![\w:])")


def _measure(value, unit, case="nominative"):
    gender, names = UNITS[unit]
    last = 0 if 11 <= value % 100 <= 14 else value % 10
    index = 0 if last == 1 else 1 if 2 <= last <= 4 else 2
    if case == "genitive":
        index = 1 if last == 1 else 2
    if case == "dative":
        index = 3 if last == 1 else 4
    return num2words(value, lang="ru", gender=gender, case=case) + " " + names.split()[index]


def _unit(m):
    prefix = m.string[: m.start()]
    case = "nominative"
    if re.search(r"\b(?:от|до|без|около|после|более|менее)\s+$", prefix, re.I):
        case = "genitive"
    elif re.search(r"\b(?:к|по)\s+$", prefix, re.I):
        case = "dative"
    return _measure(int(m[1]), m[2], case)


def _time(m):
    hour, minute = int(m[1]), int(m[2])
    if hour > 23 or minute > 59:
        return m[0]
    return _measure(hour, "ч") + " " + _measure(minute, "мин")


def expand(text, *, dates=False, numbers=True, units=False, clock=False):
    def plain(s):
        if units:
            s = MEASURE.sub(_unit, s)
        if clock:
            pieces = []
            cursor = 0
            for m in CLOCK.finditer(s):
                left = s[cursor : m.start()]
                pieces.extend((NUMBER.sub(_number, left) if numbers else left, _time(m)))
                cursor = m.end()
            s = s[cursor:]
            return "".join(pieces) + (NUMBER.sub(_number, s) if numbers else s)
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
