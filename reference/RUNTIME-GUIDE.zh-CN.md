**完整参考。** 示例、技术细节、证据与限制。[先阅读概览](../README.zh-CN.md)。命令均在仓库根目录运行。

---

<img src="../docs/mark.png" alt="" width="58" align="left">

# S2S

[![Test](https://github.com/romantrnt/s2s/actions/workflows/test.yml/badge.svg)](https://github.com/romantrnt/s2s/actions/workflows/test.yml)
[![Python 3.11+](https://img.shields.io/badge/Python-3.11%2B-285678)](../pyproject.toml)
[![Documentation](https://img.shields.io/badge/docs-configuration_lab-ad480f)](https://romantrnt.github.io/s2s/#configure)

[English](../README.md) · [Русский](../README.ru.md) · **简体中文**

**用 Python 搭建语音到语音的处理流程。** 可以转写 WAV 文件，把输入的文字读出来，也可以将麦克风接入流式对话模型。更换音色时可以保留原来的识别器，用一个环境变量就能开启或关闭声音转换。

[![观看普通话版影片 — 第一个采样点](../docs/film/first-sample-zh.jpg)](https://romantrnt.github.io/s2s/film/?lang=zh)

**[▶ 第一个采样点](https://romantrnt.github.io/s2s/film/?lang=zh)** · 3:50 · 1080p · [下载 MP4 (56.6 MiB)](https://github.com/romantrnt/s2s/releases/download/first-sample-v3/S2S_ZH_v3.mp4)

从麦克风收到问题，到扬声器播放回答的第一个采样点。普通话合成配音。仅限非商业观看。

[文档](https://romantrnt.github.io/s2s/) · [生成配置](https://romantrnt.github.io/s2s/#configure) · [示例](../examples) · [Python API](https://romantrnt.github.io/s2s/#api) · [性能测试](https://romantrnt.github.io/s2s/#timing)

[流式 PCM、语言配置和双模型重音标注](../docs/voice.md)可以独立使用，也可以在同一个运行环境中组合使用。俄语单词重音标注使用了 [TeraSpace 的 Accentik](https://huggingface.co/TeraSpace/accentik)。

## 第一次语音交互

请使用 Linux，并准备好 Git、Python 3.11–3.13 和 `espeak` 命令。在 Debian 或 Ubuntu 上，请先安装 `espeak` 和 `python3-venv`。

```bash
git clone https://github.com/romantrnt/s2s.git
cd s2s
python3 -m venv .venv
source .venv/bin/activate
python -m pip install '.[demo]'
s2s demo -o reply.wav
```

示例先合成语音，再用 PocketSphinx 识别，最后把识别结果读出来，保存为 24 kHz 单声道 WAV 文件。安装后可以离线运行，无需麦克风或 API 密钥。小型英文识别模型有时会听错合成语音中的词。

```bash
s2s asr reply.wav                         # 仅转写
s2s say "Welcome." -o welcome.wav         # 跳过识别和对话，直接合成语音
s2s --metrics file welcome.wav -o out.wav
```

## 一轮对话的处理流程

```python
import asyncio
from s2s_core import Runtime

async def main():
    with Runtime(observe=print) as speech:
        audio = await speech.render("Welcome.", direct=True)
        print(audio.rate, len(audio.samples))

asyncio.run(main())
```

```mermaid
flowchart LR
  Mic["麦克风"] --> VAD["语音端点检测"] --> ASR
  WAV --> ASR
  ASR --> Text["文本"]
  Text --> Chat["对话模型（可选）"] --> Split["文本分块"]
  Text --> Split
  Split --> Speak["文本规范化与语音合成"]
  Speak --> Convert["RVC（可选）"] --> Out["扬声器或 WAV 文件"]
  Speak --> Out
  VAD -. 打断 .-> Out
```

校验器既可以在合成前检查完整回答，也可以在文本块到达时逐块检查。试用[自定义规则](../examples/policy.py)或[兼容的对话接口](../examples/chat.toml)。已经播放的语音无法撤回。

## 选择声音

请先安装可选依赖并准备[所需的本地模型文件](https://romantrnt.github.io/s2s/#engines)。以下示例使用 Piper 的西班牙语音色，最后一条命令还需要配置好 RVC 环境。

```bash
python -m pip install '.[piper]'
s2s -c examples/piper.toml say "Buen día." -o base.wav
S2S_RVC=1 s2s -c examples/piper.toml say "Buen día." -o converted.wav
```

| 组件 | 可选依赖 | 配置示例 | 已验证的内容 |
|---|---|---|---|
| PocketSphinx 和 eSpeak | `demo` | 默认配置 | 在 CPU 上完成从语音输入到语音输出的整轮处理 |
| Faster Whisper | `whisper` | [西班牙语](../examples/piper.toml) · [俄语](../examples/neural.toml) | 在 CPU 上用多语种 tiny 模型识别俄语输入 |
| 兼容的识别、对话及评判接口 | 基础安装 | [API](../examples/api.toml) · [评判](../examples/chat.toml) | 模拟 HTTP 响应 |
| Piper | `piper` | [基础配置](../examples/piper.toml) · [RVC](../examples/piper-rvc.toml) | 在 CPU 上使用 Denis medium 合成俄语 |
| VoxCPM2 | `vox` | [基础配置](../examples/vox.toml) · [RVC](../examples/vox-rvc.toml) | 适配器接口契约测试 |
| Shtorm-VoxCPM2-RU | `vox,ru` | [基础配置](../examples/shtorm.toml) · [RVC](../examples/shtorm-rvc.toml) | 适配器接口契约测试 |
| RVC v2 | [独立解释器](https://romantrnt.github.io/s2s/#conversion) | `S2S_RVC=1` | 实验功能，已测试路由和失败回退 |
| PortAudio 搭配能量阈值或 Silero VAD | `live`，可选 `vad` | [录音](../examples/live.toml) | 用合成信号测试端点检测和检测器选择 |

要使用麦克风，先运行 `s2s devices` 查看设备。运行 `s2s -c examples/live.toml listen` 可以转写一句话，把 `listen` 换成 `mic` 即可连续对话。请使用耳机麦克风，录音前征得同意，并核对配置中的 API 地址。实际硬件、GPU 吞吐量、转换后的音质及其他神经网络模型组合仍有待验证。

## 用神经网络完成一轮语音交互

[CPU 操作指南](https://romantrnt.github.io/s2s/#neural)先用 Piper Denis 合成俄语，再用 Faster Whisper tiny 转写，最后由 Piper 朗读结果。[可选测试](../examples/neural.py)还会检查增量文本输入、取消和下一轮对话。请先在本地准备好两个模型。

```bash
python -m pip install '.[piper,whisper]'
python examples/neural.py
```

这项测试验证了音频处理流程。tiny 模型识别合成语音时出现了个别词语错误。

如需标注俄语重音，可以[比较五种 CPU 模式](../docs/voice.md#measurements)，也可以在配置本地模型后运行 `python -m examples.stress_quality examples/stress.toml --test`。双模型默认使用 Balanced 模式。若要求两个模型的判断完全一致，请选择 Conservative。

## 测量与扩展

[让模型常驻内存并调整播放参数](../docs/workers.md)。可使用[独立的 Piper 进程](../examples/resident.toml)、可选的常驻声音转换进程、回调缓冲区设置和俄语名词变格功能。Piper 使用 Denis 在 CPU 上完成测试。RVC 的数据传输测试使用了合成数据。

[运行检查与调优指南](../docs/acceptance.md)涵盖打断阈值、词数限制、重采样和队列容量。运行 `python -m examples.processing_bench` 可测试合成信号，运行 `s2s inspect output.wav` 可查看音频统计信息。

运行 `python examples/benchmark.py`，用合成语音进行一次冷启动和五次预热后的测试。在一次 Linux CPU 测试中，从输入 PCM 就绪到输出第一个 PCM 采样点，**冷启动耗时 406 毫秒，预热后中位数为 166 毫秒**。该测量不含硬件、对话和声音转换耗时。[测量方法及局限](https://romantrnt.github.io/s2s/#timing)。

使用 `s2s schema` 输出 JSON Schema，使用 `s2s -c local.toml check` 验证配置。请参阅[贡献指南](../CONTRIBUTING.md)和[权属及模型使用条款](../NOTICE.md)。代码中未附带模型权重或语音录音。
