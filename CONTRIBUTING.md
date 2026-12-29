# Contributing

Start with an issue describing your use case, platform, Python version and minimal synthetic reproduction. Keep personal audio, credentials and model files out of issues and commits.

## Local checks

```bash
python -m pip install -e '.[demo]' ruff
ruff check .
ruff format --check .
python -m unittest discover -s tests
for f in examples/*.toml; do s2s -c "$f" check; done
s2s schema > docs/schema.json
python examples/benchmark.py
```

Keep model imports lazy. Add an adapter contract test that runs without weights. For hardware results include engine revision, model terms, input duration, cold and warm runs, device and output sample rate. Separate queue and sink timings from audible output. Exercise abort, empty output, invalid samples and recovery. Update the compatibility matrix only with evidence.

The Pages site is plain HTML, CSS and JavaScript. Serve it with `python -m http.server 8000 --bind 127.0.0.1 --directory docs`. Check narrow screens and validate generated TOML with the CLI before submitting changes.

Read [NOTICE.md](NOTICE.md) before proposing code. Discuss licensing with the maintainer before submitting material from another project.

## Configurator checks

Install the package first. For changes to the documentation tool, run the optional Chromium test locally.

```bash
python -m pip install playwright
python -m playwright install chromium
python tests/check_configurator.py
```

Set `CHROMIUM_PATH` to use an existing Chromium executable. The test loads the local page, checks all 432 base combinations against the Python schema, downloads the neural preset and exercises the narrow layout. No models are needed.
