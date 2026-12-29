# Ownership and dependencies

This repository contains a standalone implementation of a speech pipeline. No general redistribution license has been granted for this source. Contact the repository owner before reuse or redistribution beyond applicable rights. Public visibility alone does not grant an open-source license.

No upstream engine source, pretrained weights, recordings, prompts from deployed systems or retrieval indexes are bundled. The examples use synthetic text. Optional engines are installed separately. Before deploying or redistributing a combined product, review the exact package versions, transitive dependencies, checkpoint terms and voice permissions.

- [Piper](https://github.com/OHF-Voice/piper1-gpl) uses GPL terms. Check each [voice model card](https://huggingface.co/rhasspy/piper-voices) separately. [eSpeak NG](https://github.com/espeak-ng/espeak-ng) is an external executable with its own GPL terms.
- [PocketSphinx](https://github.com/cmusphinx/pocketsphinx) includes English assets in its Python distribution. [Faster Whisper](https://github.com/SYSTRAN/faster-whisper) needs a separately obtained model.
- [VoxCPM2](https://huggingface.co/openbmb/VoxCPM2) and [Shtorm](https://huggingface.co/ArtShtorm/Shtorm-VoxCPM2-RU) list Apache-2.0 on their model cards. Verify the exact revision and any additional [RUAccent assets](https://huggingface.co/ruaccent/accentuator-v2).
- [RVC Python](https://github.com/daswer123/rvc-python) is a separate worker dependency. Check the provenance of the feature extractor, pitch models, checkpoint and retrieval data. Obtain explicit permission to use a person's voice. Treat all model files as untrusted until their origin and integrity have been verified.
- [Silero VAD](https://github.com/snakers4/silero-vad), [soxr](https://github.com/dofuuz/python-soxr), [PortAudio](https://www.portaudio.com/) and other native dependencies may impose additional obligations.

Pin and review the complete dependency set for your deployment. No license badge, release tag or package registry publication is implied.
