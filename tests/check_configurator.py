"""Optional browser smoke test. Run from the checkout after installing Playwright."""

import os
import tomllib
from pathlib import Path

from playwright.sync_api import sync_playwright

from s2s_core import Config

ROOT = Path(__file__).resolve().parents[1]


def main():
    with sync_playwright() as pw:
        browser = pw.chromium.launch(executable_path=os.getenv("CHROMIUM_PATH"))
        page = browser.new_page()
        page.goto((ROOT / "docs/index.html").as_uri() + "#configure")
        variants = page.evaluate((ROOT / "tests/configurator.js").read_text(encoding="utf8"))
        assert len(variants) == 432
        for state, source, run in variants:
            data = tomllib.loads(source)
            config = Config.model_validate(data)
            assert config.rvc.enabled == state["rvc"]
            assert config.service.chat == state["chat"]
            assert config.service.validator == state["validation"]
            assert config.speech.engine == state["voice"]
            if state["input"] == "text":
                assert "asr" not in data
                assert (" ask " if state["chat"] else " say ") in run
            else:
                assert config.asr.engine == state["asr"]
                assert run.endswith(" mic" if state["input"] == "mic" else " file input.wav")

        for mode in ("ruaccent", "accentik", "paired"):
            page.click("#step-stress")
            page.check(f"[name=stress][value={mode}]")
            if mode == "paired":
                for strategy in ("conservative", "coverage", "balanced"):
                    page.check(f"[name=strategy][value={strategy}]")
                    assert (
                        Config.model_validate(
                            tomllib.loads(page.inner_text("#toml"))
                        ).stress.strategy
                        == strategy
                    )
            page.check("#isolate")
            cfg = Config.model_validate(tomllib.loads(page.inner_text("#toml")))
            assert cfg.stress.mode == mode and cfg.stress.worker == "process"
            assert cfg.stress.fallback == "error"
            page.click("#step-output")
            page.fill("#release", "4")
            page.fill("#overlap", "5")
            assert page.is_disabled("#release")
            assert (
                Config.model_validate(tomllib.loads(page.inner_text("#toml"))).audio.overlap_ms
                == 5
            )
            page.fill("#overlap", "0")
            page.fill("#gain", "60")
            assert (
                Config.model_validate(tomllib.loads(page.inner_text("#toml"))).audio.gain == 0.6
            )
        page.click("#step-output")
        page.fill("#pcmBlock", "50")
        page.check("#stateful")
        page.click("#step-chunks")
        page.fill("#openingWords", "12")
        page.fill("#laterWords", "30")
        page.fill("#pause", "120")
        page.click("#step-input")
        page.check("[name=input][value=mic]")
        page.fill("#bargeWait", "320")
        page.click("#step-output")
        page.check("#buffered")
        page.fill("#prefill", "60")
        page.fill("#lowWater", "65")
        assert page.is_disabled("#save")
        page.fill("#lowWater", "10")
        page.click("#step-rvc")
        page.check("#rvc")
        page.check("#residentRvc")
        page.click("#step-voice")
        page.check("[name=voice][value=shtorm]")
        page.check("#units")
        page.check("#residentVoice")
        page.fill("#voiceTimeout", "73")
        page.check("#counted")
        current = Config.model_validate(tomllib.loads(page.inner_text("#toml")))
        assert (
            current.profile.counted_ru
            and current.speech.resident
            and current.speech.worker_timeout == 73
        )
        assert (
            current.rvc.resident
            and current.audio.prefill_ms == 60
            and current.audio.low_water_ms == 10
        )
        assert current.profile.clock_ru and current.profile.units_ru
        assert current.capture.barge_confirm_ms == 320
        assert current.audio.streaming_resample and current.audio.pcm_block_ms == 50
        assert (
            current.chunks.first_words,
            current.chunks.later_words,
            current.chunks.pause_ms,
        ) == (12, 30, 120)
        page.click("#resetConfig")
        assert not page.is_checked("#rvc")
        page.click("#neuralPreset")
        with page.expect_download() as event:
            page.click("#save")
        downloaded = Config.load(event.value.path())
        preset = Config.load(ROOT / "examples/neural.toml")
        assert downloaded.asr == preset.asr
        assert downloaded.speech == preset.speech
        assert downloaded.chunks == preset.chunks
        page.set_viewport_size({"width": 360, "height": 800})
        page.click("#step-stress")
        page.check("[name=stress][value=paired]")
        assert page.evaluate("document.documentElement.scrollWidth <= innerWidth")
        page.click("#step-input")
        page.check("[name=input][value=text]")
        assert page.is_disabled("#step-asr")
        for view in ("file", "commands", "pipeline"):
            page.click(f'button[data-view="{view}"]')
            assert page.evaluate("document.documentElement.scrollWidth <= innerWidth")
        browser.close()
    print("432 combinations, reset, exported preset and mobile views passed")


if __name__ == "__main__":
    main()
