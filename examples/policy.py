"""Only allow an explicit vocabulary. No external judge required."""

import asyncio

from s2s_core import Config, Runtime


async def main():
    allowed = {"ready", "start", "stop"}

    def approve(text):
        return all(word.casefold() in allowed for word in text.split())

    with Runtime(Config(service={"validator": "full"}), validator=approve) as runtime:
        audio = await runtime.render("Ready")
        print(audio.rate, len(audio.samples))


if __name__ == "__main__":
    asyncio.run(main())
