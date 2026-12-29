import re

from num2words import num2words


def expand(text):
    def speak(match):
        raw = match[0].replace(",", ".")
        if raw.startswith("0") and len(raw) > 1 and "." not in raw:
            return " ".join(num2words(int(x), lang="ru") for x in raw)
        return num2words(raw, lang="ru")

    return re.sub(r"(?<![\w.])\d{1,12}(?:[.,]\d{1,6})?(?!\w)", speak, text)
