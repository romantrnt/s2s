const el = id => document.getElementById(id);
function update() {
  const input = el("input").value, engine = el("voice").value;
  const text = input === "text", chat = el("chat").checked;
  const asr = el("asr").value, validator = el("validation").value;
  const rvc = el("rvc").checked;
  const extras = new Set(), toml = [], stages = [input];
  el("asr").disabled = text;
  if (input === "mic") extras.add("live");
  if (!text) {
    stages.push(asr);
    toml.push('[asr]', 'engine = "' + asr + '"');
    if (asr === "sphinx") extras.add("demo");
    if (asr === "whisper") {
      extras.add("whisper");
      toml.push('model = "models/whisper-small"', 'language = "auto"');
    }
    if (asr === "api") toml.push('model = "whisper-1"', 'language = "auto"');
    toml.push("");
  }
  if (chat || validator !== "off" || (!text && asr === "api")) {
    toml.push("[service]", 'base = "http://127.0.0.1:8080/v1"', 'model = "local"',
      "chat = " + chat, 'validator = "' + validator + '"', "");
  }
  if (chat) stages.push("chat");
  if (validator === "full") stages.push("judge");
  stages.push("chunks");
  if (validator === "chunk") stages.push("judge");
  stages.push(engine);
  toml.push("[speech]", 'engine = "' + engine + '"');
  if (engine !== "espeak") {
    const models = {piper:"es_AR-daniela-high.onnx", vox:"VoxCPM2", shtorm:"Shtorm-VoxCPM2-RU"};
    extras.add(engine === "piper" ? "piper" : "vox");
    toml.push('model = "models/' + models[engine] + '"');
    if (engine !== "piper") toml.push('device = "cuda"');
  }
  toml.push("", "[rvc]", "enabled = " + rvc, 'python = ".venv-rvc/bin/python"', 'model = "models/voice.pth"', 'index = "models/voice.index"');
  if (rvc) stages.push("RVC");
  stages.push(input === "mic" ? "speaker" : "WAV");
  el("route").textContent = stages.join(" → ");
  el("toml").textContent = toml.join("\n") + "\n";
  const spoken = {piper:"Buen día.", shtorm:"Привет."}[engine] || "Hello.";
  const cmd = text ? (chat ? "ask" : "say") + ' "' + spoken + '"' : input === "file" ? "file input.wav" : "mic";
  el("run").textContent = "python -m pip install '." + (extras.size ? "[" + [...extras].join(",") + "]" : "") +
    "'\ns2s -c local.toml check\ns2s -c local.toml --metrics " + cmd;
}
el("choices").addEventListener("change", update);
el("save").onclick = () => {
  const link = document.createElement("a");
  link.href = URL.createObjectURL(new Blob([el("toml").textContent], {type:"text/plain"}));
  link.download = "local.toml";
  link.click();
  setTimeout(() => URL.revokeObjectURL(link.href), 5000);
};
function highlight() {
  const current = [...document.querySelectorAll("section")].filter(s => s.getBoundingClientRect().top < 140).pop();
  document.querySelectorAll('nav a[href^="#"]').forEach(a => a.classList.toggle("active", a.hash === "#" + (current?.id || "start")));
}
window.addEventListener("scroll", highlight, {passive:true});
highlight();
update();
