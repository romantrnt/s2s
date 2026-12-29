// Browser test fixture. Evaluate on the configuration page in an isolated tab.
() => {
  const form = document.querySelector("#choices");
  form.reset();
  const results = [];
  for (const input of ["text", "mic", "file"])
    for (const asr of ["sphinx", "whisper", "api"])
      for (const voice of ["espeak", "piper", "vox", "shtorm"])
        for (const validation of ["off", "chunk", "full"])
          for (const chat of [false, true])
            for (const rvc of [false, true]) {
              const choices = {input, asr, voice, validation, chat, rvc};
              for (const [name, value] of Object.entries(choices)) {
                if (typeof value === "boolean") document.getElementById(name).checked = value;
                else form.elements.namedItem(name).value = value;
              }
              form.dispatchEvent(new Event("input", { bubbles: true }));
              if (document.getElementById("save").disabled) throw Error(JSON.stringify(choices));
              results.push([choices, document.getElementById("toml").textContent,
                            document.getElementById("run").textContent]);
            }
  return results;
}
