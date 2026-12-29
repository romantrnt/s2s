const el = (id) => document.getElementById(id);
const form = el("choices");
const workspace = document.querySelector(".workspace");
const small = matchMedia("(max-width: 760px)");
const panes = new Map();
let selected = small.matches ? null : "voice";
let view = "pipeline";
const value = (id) => el(id).value.trim();
const checked = (id) => el(id).checked;
const pick = (key) => form.elements.namedItem(key).value;
const choice = (key, options) =>
  options
    .map(
      ([val, title, detail], i) =>
        '<label class="option"><input type="radio" name="' +
        key +
        '" value="' +
        val +
        '" ' +
        (!i ? "checked" : "") +
        ">" +
        "<span>" +
        title +
        "<small>" +
        detail +
        "</small></span></label>",
    )
    .join("");
const field = (id, label, initial, attrs = "") =>
  '<label class="field">' +
  label +
  '<input id="' +
  id +
  '" value="' +
  initial +
  '" maxlength="256" ' +
  attrs +
  "></label>";
const number = (id, label, initial, min, max) =>
  field(
    id,
    label,
    initial,
    'required type="number" min="' + min + '" max="' + max + '"',
  );
const toggle = (id, label, on = false) =>
  '<label class="toggle"><input id="' +
  id +
  '" type="checkbox" ' +
  (on ? "checked" : "") +
  ">" +
  label +
  "</label>";
const group = (id, contents) =>
  '<fieldset id="' + id + '">' + contents + "</fieldset>";
const device = (id, gpu = false) => toggle(id, "Use CUDA", gpu);

function stage(key, title, contents, help) {
  const row = document.createElement("div");
  row.className = "stage";
  row.innerHTML =
    '<button type="button" class="step" id="step-' +
    key +
    '" aria-controls="settings-' +
    key +
    '">' +
    "<span>" +
    title +
    '</span><small id="summary-' +
    key +
    '"></small></button>' +
    '<div class="settings" id="settings-' +
    key +
    '" role="group" aria-label="' +
    title +
    '">' +
    "<h2>" +
    title +
    "</h2>" +
    contents +
    '<p class="hint">' +
    help +
    "</p></div>";
  el("stages").append(row);
  const button = row.querySelector("button");
  panes.set(key, { row, button, panel: row.querySelector(".settings") });
  button.addEventListener("click", () => {
    selected = small.matches && selected === key ? null : key;
    display();
    if (small.matches && selected) button.scrollIntoView({ block: "start" });
  });
}

// Only constant labels and defaults are inserted as markup. Settings are plain text.
stage(
  "input",
  "Input",
  choice("input", [
    ["file", "WAV file", "Read a local PCM16 file."],
    ["mic", "Microphone", "Listen for speech and detect turns."],
    ["text", "Typed text", "Skip recognition and send text directly."],
  ]) +
    group(
      "captureFields",
      field("inputDevice", "Input device", "", "placeholder='System default'") +
        number("bargeWait", "Interrupt confirmation, ms (0 inherits)", 0, 0, 1500) +
        toggle("gap", "Restart onset after 64 ms of quiet") +
        number("silence", "End of turn, ms", 480, 64, 3000) +
        toggle("silero", "Use Silero VAD") +
        toggle("barge", "Interrupt on confirmed speech", true),
    ) +
    group(
      "channelFields",
      number("channel", "Input channel, starting at 0", 0, 0, 31),
    ),
  'Run <code>s2s devices</code> for device indices. <a href="#live">Capture settings</a>',
);

stage(
  "asr",
  "Recognition",
  choice("asr", [
    ["sphinx", "PocketSphinx", "Bundled English model. Runs on CPU."],
    [
      "whisper",
      "Faster Whisper",
      "Local multilingual model in CTranslate2 format.",
    ],
    ["api", "Compatible API", "Sends audio to your transcription server."],
  ]) +
    group(
      "whisperFields",
      field(
        "whisperPath",
        "Model directory",
        "models/whisper-small",
        "required",
      ) +
        number("beam", "Beam size", 1, 1, 10) +
        number("threads", "CPU threads, 0 for automatic", 0, 0, 128) +
        toggle("filter", "Filter silence inside Whisper") +
        device("whisperGPU"),
    ) +
    group(
      "apiFields",
      field("apiModel", "Transcription model", "whisper-1", "required"),
    ) +
    group(
      "languageFields",
      field("language", "Language code or auto", "auto", "required"),
    ),
  'The API shares its address with the other network stages. <a href="#engines">Recognition setup</a>',
);

stage(
  "chat",
  "Chat",
  toggle("chat", "Generate a streaming reply") +
    group(
      "chatFields",
      field("chatModel", "Chat model", "local", "required") +
        '<label class="field">System prompt<textarea id="prompt" rows="4" maxlength="4096"></textarea></label>',
    ),
  'Leave chat off to speak the transcript or typed text as supplied. <a href="#api">Chat interface</a>',
);

stage(
  "validation",
  "Validation",
  choice("validation", [
    ["off", "Bypass", "Send text to synthesis without a judge."],
    [
      "chunk",
      "Check each chunk",
      "Earlier chunks may play before a rejection.",
    ],
    [
      "full",
      "Check the full reply",
      "Wait for approval before any audio is generated.",
    ],
  ]) +
    group(
      "judgeFields",
      field("judge", "Judge model", "", "placeholder='Use chat model'"),
    ),
  'A judge sends text to the configured API. <a href="#policy">Custom validators</a>',
);

stage(
  "service",
  "API connection",
  field(
    "base",
    "API base URL",
    "http://127.0.0.1:8080/v1",
    "required type='url'",
  ),
  "Use HTTPS or loopback HTTP. Supply credentials in <code>S2S_API_KEY</code> when running locally. Never paste keys here.",
);

stage(
  "chunks",
  "Text chunks",
  number("sentences", "Sentences per chunk", 2, 1, 3) +
    number("first", "First target, characters", 120, 16, 600) +
    number("target", "Later target, characters", 240, 16, 600) +
    number("openingWords", "First word limit (0 disables)", 0, 0, 200) +
    number("laterWords", "Later word limit (0 disables)", 0, 0, 200) +
    number("pause", "Flush complete sentences after idle, ms", 0, 0, 5000) +
    toggle("merge", "Merge short openers", true),
  'Targets guide sentence grouping. At 600 characters the splitter looks for a clause or space. <a href="#timing">Latency and limits</a>',
);

stage(
  "stress",
  "Russian word stress",
  choice("stress", [
    ["off", "Bypass", "Leave stress to the voice."],
    ["paired", "RUAccent + Accentik", "Keep conflicting votes unmarked."],
    ["ruaccent", "RUAccent v2", "Local small models."],
    ["accentik", "Accentik v3", "Local FP32 stress head."],
  ]) +
    group("ruFields", field("ruDir", "RUAccent directory", "models/ruaccent", "required")) +
    group("accentikFields",
      field("graph", "ONNX graph", "models/accentik.onnx", "required") +
      field("tokenizer", "Tokenizer", "models/accentik/tokenizer.json", "required")) +
    group("pairFields", choice("strategy", [
      ["balanced", "Balanced", "Accept supported agreement or a very strong single reading."],
      ["conservative", "Conservative", "Require two votes and stricter thresholds."],
      ["coverage", "Coverage", "Accept every agreement, even weak ones."],
    ])) +
    group("stressFields",
      number("stressFirst", "First deadline, ms", 50, 1, 2000) +
      number("stressLater", "Later deadline, ms", 80, 1, 2000) +
      toggle("isolate", "Isolate models in separate processes") +
      toggle("strict", "Stop if a worker fails", true)),
  'Use a voice that understands + before vowels, such as Shtorm. <a href="#stress-guide">Weights and dictionaries</a>',
);

stage(
  "voice",
  "Speech synthesis",
  choice("voice", [
    ["espeak", "eSpeak", "System voice. No model download."],
    ["piper", "Piper", "Local ONNX voice with a matching JSON file."],
    ["vox", "VoxCPM2", "Multilingual synthesis at 48 kHz."],
    ["shtorm", "Shtorm", "Russian VoxCPM2 with explicit stress marks."],
  ]) +
    group(
      "espeakFields",
      field("accent", "Voice code", "en-us", "required") +
        number("speed", "Words per minute", 145, 80, 400),
    ) +
    group(
      "piperFields",
      field(
        "piperPath",
        "Voice file",
        "models/es_AR-daniela-high.onnx",
        "required",
      ) + device("piperGPU"),
    ) +
    group(
      "voxFields",
      field("voxPath", "Model directory", "models/VoxCPM2", "required") +
        device("voxGPU", true),
    ) +
    group(
      "shtormFields",
      field(
        "shtormPath",
        "Model directory",
        "models/Shtorm-VoxCPM2-RU",
        "required",
      ) +
        device("shtormGPU", true) +
        toggle("numbers", "Expand Russian numbers") +
        toggle("units", "Read metric units and clock times") +
        toggle("counted", "Inflect Russian counts with common nouns"),
    ) +
    toggle("residentVoice", "Isolate and reuse a synthesis process") +
    group("workerSettings",
      number("voiceTimeout", "Worker timeout, s", 90, 1, 600),
    ),
  'Paths are relative to your working directory. <a href="#engines">Install voices and models</a>',
);

stage(
  "rvc",
  "Voice conversion",
  toggle("rvc", "Convert speech with RVC") +
    group(
      "rvcFields",
      field(
        "python",
        "Worker interpreter",
        ".venv-rvc/bin/python",
        "required",
      ) +
        field(
          "checkpoint",
          "Voice checkpoint",
          "models/voice.pth",
          "required",
        ) +
        field("index", "Retrieval index (optional)", "models/voice.index") +
        number("pitch", "Pitch shift, semitones", 0, -24, 24) +
        device("rvcGPU") +
        toggle("residentRvc", "Reuse the conversion process"),
    ),
  'Experimental. Only use authorized voices. Override this choice with <code>S2S_RVC=1</code> or <code>S2S_RVC=0</code>. <a href="#conversion">Worker setup</a>',
);

stage(
  "output",
  "Output",
  number("pcmBlock", "Queue block limit, ms (0 disables)", 0, 0, 2000) +
    toggle("stateful", "Keep resampler state within each phrase") +
    number("gain", "Output gain, %", 100, 1, 100) +
    number("overlap", "Crossfade between phrases, ms", 0, 0, 20) +
    number("release", "Fade out per phrase, ms", 0, 0, 20) +
    number("reuse", "Keep speech in memory, seconds", 0, 0, 120) +
    number("rate", "Output sample rate, Hz", 24000, 8000, 96000) +
    group(
      "speakerFields",
      field(
        "outputDevice",
        "Output device",
        "",
        "placeholder='System default'",
      ) +
      toggle("buffered", "Prefill a callback buffer") +
      group("prefillFields",
        number("prefill", "Start and refill target, ms", 80, 10, 480) +
        number("lowWater", "Refill below, ms", 0, 0, 479)),
    ),
  '<span id="destination"></span> The sample rate applies after conversion.',
);

function display() {
  if (!small.matches && !selected) selected = "voice";
  for (const [key, { button, panel }] of panes) {
    button.setAttribute("aria-expanded", String(key === selected));
    panel.hidden = key !== selected;
  }
  workspace.dataset.view = view;
  document
    .querySelectorAll(".views button")
    .forEach((btn) =>
      btn.setAttribute("aria-pressed", String(btn.dataset.view === view)),
    );
}
function show(id, visible) {
  el(id).hidden = !visible;
  el(id).disabled = !visible;
}
function deviceName(id) {
  const raw = value(id);
  return /^\d{1,5}$/.test(raw) ? Number(raw) : raw;
}
function codeFile(sections) {
  const blocks = [];
  for (const [key, settings] of Object.entries(sections)) {
    if (!Object.keys(settings).length) continue;
    blocks.push(
      [
        "[" + key + "]",
        ...Object.entries(settings).map(
          ([k, v]) =>
            k + " = " + JSON.stringify(v).replace(/\u007f/g, "\\u007f"),
        ),
      ].join("\n"),
    );
  }
  return blocks.join("\n\n") + "\n";
}
function paint(source) {
  const code = el("toml");
  code.replaceChildren();
  source
    .trimEnd()
    .split("\n")
    .forEach((line) => {
      const span = document.createElement("span");
      if (line.startsWith("[")) {
        span.className = "section-name";
        span.textContent = line;
      } else if (line) {
        const split = line.indexOf(" = ") + 3;
        code.append(line.slice(0, split));
        span.textContent = line.slice(split);
        span.className = line[split] === '"' ? "literal" : "number";
      }
      code.append(span, "\n");
    });
}

let problem = null;
function update() {
  const input = pick("input"),
    engine = pick("voice"),
    asr = pick("asr");
  const chat = checked("chat"),
    validation = pick("validation"),
    rvc = checked("rvc");
  const mic = input === "mic",
    text = input === "text",
    api = !text && asr === "api";
  const stress = pick("stress");
  const useService = api || chat || validation !== "off";
  const extra = new Set(),
    config = {};
  panes.get("asr").button.disabled = text;
  panes.get("service").row.hidden = !useService;
  if ((selected === "asr" && text) || (selected === "service" && !useService))
    selected = "input";
  for (const [name, enabled] of Object.entries({
    pairFields: stress === "paired",
    stressFields: stress !== "off",
    ruFields: stress === "ruaccent" || stress === "paired",
    accentikFields: stress === "accentik" || stress === "paired",
    captureFields: mic,
    channelFields: !text,
    whisperFields: !text && asr === "whisper",
    apiFields: api,
    languageFields: !text && asr !== "sphinx",
    chatFields: chat,
    judgeFields: validation !== "off",
    rvcFields: rvc,
    speakerFields: mic,
    prefillFields: mic && checked("buffered"),
    workerSettings: checked("residentVoice"),
    espeakFields: engine === "espeak",
    piperFields: engine === "piper",
    voxFields: engine === "vox",
    shtormFields: engine === "shtorm",
  }))
    show(name, enabled);
  el("base").disabled = !useService;
  // Move the chunk stage instead of the focused validation controls.
  const judgeRow = panes.get("validation").row,
    chunkRow = panes.get("chunks").row;
  if (validation === "chunk" && chunkRow.nextElementSibling !== judgeRow)
    judgeRow.before(chunkRow);
  if (validation !== "chunk" && judgeRow.nextElementSibling !== chunkRow)
    judgeRow.after(chunkRow);
  let validURL = false;
  try {
    const url = new URL(value("base"));
    validURL =
      !url.username &&
      !url.password &&
      !url.search &&
      !url.hash &&
      (url.protocol === "https:" ||
        (url.protocol === "http:" &&
          ["localhost", "127.0.0.1", "[::1]"].includes(url.hostname)));
  } catch {}
  el("base").setCustomValidity(
    validURL
      ? ""
      : "Use HTTPS or a loopback URL without credentials, query or fragment.",
  );
  const capture = {};
  if (mic) {
    extra.add("live");
    if (value("inputDevice")) capture.input_device = deviceName("inputDevice");
    if (value("outputDevice"))
      capture.output_device = deviceName("outputDevice");
    if (+value("bargeWait")) capture.barge_confirm_ms = +value("bargeWait");
    if (checked("gap")) capture.onset_gap_ms = 64;
    if (checked("silero")) extra.add("vad");
    Object.assign(capture, {
      vad: checked("silero") ? "silero" : "energy",
      silence_ms: +value("silence"),
      barge_in: checked("barge"),
    });
  }
  if (!text && +value("channel")) capture.channel = +value("channel");
  if (+value("rate") !== 24000) capture.output_rate = +value("rate");
  config.capture = capture;
  if (!text) {
    config.asr = { engine: asr };
    if (asr === "sphinx") extra.add("demo");
    else {
      config.asr.language = value("language");
      if (api) config.asr.model = value("apiModel");
      else {
        extra.add("whisper");
        config.asr.model = value("whisperPath");
        if (+value("beam") !== 1) config.asr.beam = +value("beam");
        if (+value("threads")) config.asr.cpu_threads = +value("threads");
        if (checked("filter")) config.asr.vad_filter = true;
        if (checked("whisperGPU"))
          Object.assign(config.asr, { device: "cuda", compute: "float16" });
      }
    }
  }
  if (useService) {
    config.service = {
      base: value("base"),
      model: chat ? value("chatModel") : "local",
      chat,
      validator: validation,
    };
    if (chat && value("prompt")) config.service.prompt = el("prompt").value;
    if (validation !== "off" && value("judge"))
      config.service.judge_model = value("judge");
  }
  const chunks = {};
  for (const [id, initial] of Object.entries({
    first: 120,
    target: 240,
    sentences: 2,
  })) {
    if (+value(id) !== initial) chunks[id] = +value(id);
  }
  if (!checked("merge")) chunks.merge_opener = false;
  if (+value("openingWords")) chunks.first_words = +value("openingWords");
  if (+value("laterWords")) chunks.later_words = +value("laterWords");
  if (+value("pause")) chunks.pause_ms = +value("pause");
  config.chunks = chunks;
  if (stress !== "off") {
    extra.add("stress");
    config.stress = {
      mode: stress,
      worker: checked("isolate") ? "process" : "thread",
      first_ms: +value("stressFirst"),
      later_ms: +value("stressLater"),
      fallback: checked("strict") ? "error" : "abstain",
    };
    if (stress === "paired") config.stress.strategy = pick("strategy");
    if (stress !== "accentik") config.stress.ru_dir = value("ruDir");
    if (stress !== "ruaccent") {
      config.stress.graph = value("graph");
      config.stress.tokenizer = value("tokenizer");
    }
  }
  config.speech = { engine };
  if (checked("residentVoice")) {
    config.speech.resident = true;
    config.speech.worker_timeout = +value("voiceTimeout");
  }
  if (engine === "espeak") {
    config.speech.voice = value("accent");
    config.speech.speed = +value("speed");
  } else {
    extra.add(engine === "piper" ? "piper" : "vox");
    config.speech.model = value(engine + "Path");
    config.speech.device = checked(engine + "GPU") ? "cuda" : "cpu";
    if (engine === "shtorm" && checked("units")) {
      config.profile = { units_ru: true, clock_ru: true };
      extra.add("ru");
    }
    if (engine === "shtorm" && checked("counted")) {
      config.profile = { ...config.profile, counted_ru: true };
      extra.add("morphology");
    }
    if (engine === "shtorm" && checked("numbers")) {
      config.speech.numbers_ru = true;
      extra.add("ru");
    }
  }
  config.rvc = {
    enabled: rvc,
    python: value("python"),
    model: value("checkpoint"),
    index: value("index"),
  };
  if (!rvc) {
    for (const id of ["python", "checkpoint"]) {
      if (!value(id))
        config.rvc[id === "checkpoint" ? "model" : id] = el(id).defaultValue;
    }
  } else {
    config.rvc.device = checked("rvcGPU") ? "cuda:0" : "cpu:0";
    if (checked("residentRvc")) config.rvc.resident = true;
    config.rvc.pitch = +value("pitch");
  }

  const audio = {};
  el("lowWater").max = Math.max(0, +value("prefill") - 1);
  if (mic && checked("buffered")) {
    audio.prefill_ms = +value("prefill");
    audio.low_water_ms = +value("lowWater");
  }
  if (+value("pcmBlock")) audio.pcm_block_ms = +value("pcmBlock");
  if (checked("stateful")) audio.streaming_resample = true;
  if (+value("gain") !== 100) audio.gain = +value("gain") / 100;
  el("release").disabled = +value("overlap") > 0;
  if (+value("overlap")) audio.overlap_ms = +value("overlap");
  else if (+value("release")) audio.release_ms = +value("release");
  if (+value("reuse")) audio.tts_cache_seconds = +value("reuse");
  config.audio = audio;
  const summary = {
    stress: {off: "Bypass", paired: "Paired · " + pick("strategy"), ruaccent: "RUAccent", accentik: "Accentik"}[stress],
    input: { mic: "Microphone", file: "WAV file", text: "Typed text" }[input],
    asr: text
      ? "Skipped for text"
      : { sphinx: "PocketSphinx", whisper: "Faster Whisper", api: "API" }[asr],
    chat: chat ? "Streaming" : "Bypass",
    validation: { off: "Bypass", full: "Full reply", chunk: "Per chunk" }[
      validation
    ],
    service: "Shared endpoint",
    chunks:
      value("sentences") === "1"
        ? "1 sentence"
        : value("sentences") + " sentences",
    voice: {
      espeak: "eSpeak",
      piper: "Piper",
      vox: "VoxCPM2",
      shtorm: "Shtorm",
    }[engine],
    rvc: rvc ? "RVC" : "Bypass",
    output: mic ? "Speaker" : "WAV file",
  };
  for (const [key, label] of Object.entries(summary))
    el("summary-" + key).textContent = label;
  el("destination").textContent = mic
    ? "Playback uses the selected speaker."
    : "The CLI creates reply.wav and never overwrites it.";
  const spoken =
    {
      piper: value("piperPath").includes("ru_RU")
        ? "Доброе утро."
        : "Buen día.",
      shtorm: "Привет.",
    }[engine] || "Hello.";
  const cmd = text
    ? (chat ? "ask" : "say") + ' "' + spoken + '"'
    : mic
      ? "mic"
      : "file input.wav";
  const commands =
    "python -m pip install '." +
    (extra.size ? "[" + [...extra].join(",") + "]" : "") +
    "'\ns2s -c local.toml check\ns2s -c local.toml --metrics " +
    cmd;
  el("requires").textContent = [
    input === "file"
      ? "Provide input.wav."
      : mic
        ? "Use a headset and capture only with consent."
        : "",
    engine === "espeak"
      ? "Install the espeak executable."
      : "Supply your local voice model.",
    stress !== "off" ? "Supply local stress models and a compatible Russian voice." : "",
    useService ? "Start the configured API server." : "",
    rvc ? "Prepare the separate RVC environment." : "",
  ]
    .filter(Boolean)
    .join(" ");
  for (const input of form.querySelectorAll(
    "input[required]:not([type=number]):not([type=url])",
  ))
    input.setCustomValidity(input.value.trim() ? "" : "Enter a value.");
  problem = form.querySelector(":invalid:is(input,textarea)");
  for (const { button, panel } of panes.values())
    button.classList.toggle("invalid", !!problem && panel.contains(problem));
  el("feedback").textContent = problem
    ? problem.closest("label").firstChild.textContent +
      " — " +
      problem.validationMessage
    : "";
  document
    .querySelectorAll("[data-copy],#save")
    .forEach((b) => (b.disabled = !!problem));
  if (problem) {
    el("toml").textContent =
      "Correct the highlighted stage to generate a file.";
    el("run").textContent = "";
  } else {
    paint(codeFile(config));
    el("run").textContent = commands;
  }
  display();
}

form.addEventListener("input", update);
form.addEventListener("submit", (e) => e.preventDefault());
el("resetConfig").onclick = () => {
  form.reset();
  selected = small.matches ? null : "voice";
  update();
};
el("neuralPreset").onclick = () => {
  form.reset();
  form.elements.namedItem("asr").value = "whisper";
  form.elements.namedItem("voice").value = "piper";
  el("whisperPath").value = "models/whisper-tiny";
  el("language").value = "ru";
  el("beam").value = "3";
  el("piperPath").value =
    "models/piper/ru/ru_RU/denis/medium/ru_RU-denis-medium.onnx";
  el("sentences").value = "1";
  el("merge").checked = false;
  selected = "voice";
  update();
  panes.get("voice").button.focus();
  if (small.matches)
    panes.get("voice").button.scrollIntoView({ block: "start" });
};
el("save").onclick = () => {
  if (problem) return;
  const url = URL.createObjectURL(
    new Blob([el("toml").textContent], { type: "text/plain" }),
  );
  const link = document.createElement("a");
  link.href = url;
  link.download = "local.toml";
  link.click();
  setTimeout(() => URL.revokeObjectURL(url), 5000);
};
for (const button of document.querySelectorAll("[data-copy]")) {
  button.onclick = async () => {
    const node = el(button.dataset.copy);
    try {
      await navigator.clipboard.writeText(node.textContent);
      el("feedback").textContent = "Copied to clipboard.";
      const original =
        button.dataset.copy === "toml" ? "Copy TOML" : "Copy commands";
      button.textContent = "Copied";
      setTimeout(() => {
        button.textContent = original;
        if (!problem) el("feedback").textContent = "";
      }, 1600);
    } catch {
      const range = document.createRange();
      range.selectNodeContents(node);
      window.getSelection().removeAllRanges();
      window.getSelection().addRange(range);
      el("feedback").textContent =
        "Text selected. Use your device’s Copy command.";
      setTimeout(() => {
        if (!problem) el("feedback").textContent = "";
      }, 3000);
    }
  };
}
for (const button of document.querySelectorAll(".views button")) {
  button.onclick = () => {
    view = button.dataset.view;
    display();
    window.scrollTo(0, 0);
  };
}
small.addEventListener("change", display);
function navigate() {
  const tool = location.hash === "#configure";
  document.title = tool
    ? "Configure a pipeline · S2S"
    : "S2S • Speech pipelines in Python";
  if (tool) window.scrollTo(0, 0);
  highlight();
}
function highlight() {
  if (location.hash === "#configure") return;
  const current = [...document.querySelectorAll(".layout section")]
    .filter((s) => s.getBoundingClientRect().top < 140)
    .pop();
  document
    .querySelectorAll('nav a[href^="#"]')
    .forEach((a) =>
      a.classList.toggle("active", a.hash === "#" + (current?.id || "start")),
    );
}
document.querySelectorAll('a[href="#configure"]').forEach((link) =>
  link.addEventListener("click", () => {
    if (location.hash === "#configure") window.scrollTo(0, 0);
  }),
);
window.addEventListener("scroll", highlight, { passive: true });
window.addEventListener("hashchange", navigate);
navigate();
update();
