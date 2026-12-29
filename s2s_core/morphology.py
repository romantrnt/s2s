"""Opt-in Russian cardinal phrases. Resolve one adjacent inanimate common noun."""

import re

# Avoid consuming components of times, ranges, decimal fractions and identifiers.
COUNT = re.compile(r"(?<![\w+./,:−–—-])([1-9]\d{0,5}|0) +([а-яё]{2,48})(?![\w+\u0301-])")
GENDER = {"femn": "feminine", "masc": "masculine", "neut": "neuter"}
CASES = {
    "nomn": "nominative",
    "gent": "genitive",
    "datv": "dative",
    "ablt": "instrumental",
    "loct": "prepositional",
    "accs": "accusative",
}
GOVERNORS = {
    "gent": "без до после от около более менее для из у кроме",
    "datv": "к ко благодаря вопреки",
    "ablt": "между над перед",
    "loct": "о об при",
    "accs": "через про",
}
FORM = {word: case for case, words in GOVERNORS.items() for word in words.split()}


class CountedNouns:
    def __init__(self):
        from pymorphy3 import MorphAnalyzer

        self.morph = MorphAnalyzer(lang="ru")

    def expand(self, text, locks):
        from num2words import num2words

        locked = [m.span() for m in locks.finditer(text)] if locks else []

        def read(m):
            if any(a < m.end() and b > m.start() for a, b in locked):
                return m[0]
            previous = re.search(r"([а-яё]+) +$", text[: m.start()], re.I)
            prep = previous[1].lower() if previous else ""
            if prep in {"в", "во", "на", "по", "с", "со", "за", "под"}:
                return m[0]
            case = FORM.get(prep, "nomn")
            parsed = [w for w in self.morph.parse(m[2]) if w.is_known and w.tag.POS == "NOUN"]
            if not parsed:
                return m[0]
            variants = {(w.normal_form, w.tag.gender, w.tag.animacy) for w in parsed}
            if len(variants) != 1:
                return m[0]
            word = parsed[0]
            if (
                word.tag.gender not in GENDER
                or word.tag.animacy != "inan"
                or word.tag.grammemes.intersection(
                    {"Abbr", "Geox", "Orgn", "Name", "Surn", "Patr", "Fixd", "Sgtm", "Pltm"}
                )
            ):
                return m[0]
            n = int(m[1])
            last = 0 if 11 <= n % 100 <= 14 else n % 10
            number = "sing" if last == 1 else "plur"
            noun_case = case
            if case in ("nomn", "accs") and last != 1:
                noun_case = "gent"
                if 2 <= last <= 4:
                    number = "sing"
            if n % 1000 == 0 and n:
                noun_case, number = "gent", "plur"
            noun = word.inflect({noun_case, number})
            if noun is None:
                return m[0]
            numeral = num2words(n, lang="ru", gender=GENDER[word.tag.gender], case=CASES[case])
            return numeral + " " + noun.word

        return COUNT.sub(read, text)
