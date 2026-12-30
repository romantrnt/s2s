<img src="docs/mark.png" alt="" width="58" align="left">

# S2S

[![Test](https://github.com/romantrnt/s2s/actions/workflows/test.yml/badge.svg)](https://github.com/romantrnt/s2s/actions/workflows/test.yml)
[![Python 3.11+](https://img.shields.io/badge/Python-3.11%2B-285678)](pyproject.toml)
[![Documentation](https://img.shields.io/badge/docs-configuration_lab-ad480f)](https://romantrnt.github.io/s2s/#configure)

[English](README.md) | [Русский](README.ru.md) | [**简体中文**](README.zh-CN.md)

在 Python 中组合语音识别、可选对话、回复验证与语音合成。先完成一次本地 WAV → WAV 处理，再逐个替换阶段，无需重建整个流水线。

[**文档**](https://romantrnt.github.io/s2s/) · [生成配置](https://romantrnt.github.io/s2s/#configure) · [完整运行时指南](reference/RUNTIME-GUIDE.zh-CN.md)

<a name="your-first-speech-turn"></a>

## 完成第一次语音处理

需要 Linux、Git、**Python 3.11–3.13** 与 **`espeak` 可执行程序**。在 Debian 或 Ubuntu 上先安装 `espeak` 和 `python3-venv`。

```sh
git clone https://github.com/romantrnt/s2s.git
cd s2s
python3 -m venv .venv
source .venv/bin/activate
python -m pip install '.[demo]'
s2s demo -o reply.wav
```

```sh
s2s asr reply.wav
s2s say "Welcome." -o welcome.wav
s2s --metrics file welcome.wav -o out.wav
```

默认演示配置中，eSpeak 说出“two three”，PocketSphinx 转录，再由 eSpeak 将转录结果写入 `reply.wav`：**24 kHz** 单声道 PCM。无需麦克风或 API 密钥，安装完成后可离线运行。小型英语识别器可能听错合成语音；这是音频路径演示，不是识别准确率基准。

<a name="first-sample"></a>

## 追踪回复的第一个采样点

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

识别、对话与合成独立配置。输入文本可跳过识别；`direct=True` 还跳过对话。一个 `Runtime` 管理一条输出通道，并可跨轮次复用引擎。流式输出采用有界队列与取消机制，不必等所有生成结束才开始输出声音。

验证可针对整段回复或每个分块；已经播放的音频无法收回。[策略示例](examples/policy.py) · [无设备流式回环](examples/loopback.py) · [取消与缓冲](docs/acceptance.md)。

<a name="compose-a-turn"></a>

## 从 Python 使用同一运行时

```python
import asyncio
from s2s_core import Runtime

async def main():
    with Runtime() as speech:
        audio = await speech.render("Welcome.", direct=True)
        print(audio.rate, len(audio.samples))

asyncio.run(main())
```

下面使用已安装的默认引擎朗读输入文本并返回音频，不经过 ASR 或对话。`python -m examples.loopback` 展示合成 PCM → 增量识别 → 输出，不打开捕获设备。[Python API](https://romantrnt.github.io/s2s/#api)。

<a name="choose-a-voice"></a>

## 明确替换一个阶段

[配置实验室](https://romantrnt.github.io/s2s/#configure)生成 `local.toml` 与对应命令，不在浏览器里执行推理。将文件保存在克隆目录，运行 `s2s -c local.toml check` 验证，再准备所需的本地模型文件。

| 想尝试的路径 | 入口 | 已有证据 |
|---|---|---|
| 小型离线语音处理 | [默认 PocketSphinx + eSpeak](https://romantrnt.github.io/s2s/#install) | 真实 CPU 往返，无需另行下载模型。 |
| 神经语音识别与合成 | [Whisper tiny + Piper Denis](examples/neural.toml) · [准备说明](https://romantrnt.github.io/s2s/#neural) | 俄语合成输入与输出的 CPU 推理；tiny ASR 出现词语错误。 |
| HTTP 对话、识别或验证 | [API](examples/api.toml) · [回复策略](examples/chat.toml) | HTTP 模拟与契约测试。 |
| VoxCPM2、Shtorm 或 RVC | [引擎指南](reference/RUNTIME-GUIDE.zh-CN.md#选择声音) | 适配器契约；RVC 路由、回退及工作进程传输使用合成测试夹具。 |

提供适配器不等于验证了每种模型组合、转换声音、麦克风或 GPU 路径。[所需文件与条款](https://romantrnt.github.io/s2s/#engines) · [权利与依赖说明](NOTICE.md)。

<a name="measure-and-extend"></a>

## 测量实际运行的路径

一次记录的 Linux CPU 测试，从可用的输入 PCM 到第一个输出 PCM，测得**冷启动 406 毫秒**、**预热后中位数 166 毫秒**。这些数字不含捕获硬件、对话或声音转换，并非端到端对话延迟。

`python examples/benchmark.py` 可重复该合成方法。对自己的配置，应分别检查 `--metrics`、模型预热、队列预算与播放设备。

- [保持工作进程预热](docs/workers.md)：隔离的 Piper、可选常驻转换与播放缓冲。
- [俄语发音](docs/voice.md)：语言配置与配对重音模式，附 CPU 测量示例。
- [运行时验收](docs/acceptance.md)：打断、重采样、限制与队列行为。
- [完整运行时指南](reference/RUNTIME-GUIDE.zh-CN.md)：保留原有全部命令、适配器表与扩展路径。

<a name="walkthrough"></a>

## 观看流程讲解

[![First Sample](docs/film/first-sample-zh.jpg)](https://romantrnt.github.io/s2s/film/?lang=zh)

《第一个采样点》· 3:50 · 合成声音。从语音问题追踪到回复的首个采样点。仅供非商业观看。

[First Sample](https://romantrnt.github.io/s2s/film/?lang=zh) · [MP4](https://github.com/romantrnt/s2s/releases/download/first-sample-v3/S2S_ZH_v3.mp4)

[贡献指南](CONTRIBUTING.md) · [模型与依赖条款](NOTICE.md)

公开可见不代表授予开源再分发许可。源码树不含模型权重或声音录音。

<details>
<summary>完整参考目录</summary>

<a name="第一次语音交互"></a>
[第一次语音交互](reference/RUNTIME-GUIDE.zh-CN.md#第一次语音交互)

<a name="一轮对话的处理流程"></a>
[一轮对话的处理流程](reference/RUNTIME-GUIDE.zh-CN.md#一轮对话的处理流程)

<a name="选择声音"></a>
[选择声音](reference/RUNTIME-GUIDE.zh-CN.md#选择声音)

<a name="用神经网络完成一轮语音交互"></a>
[用神经网络完成一轮语音交互](reference/RUNTIME-GUIDE.zh-CN.md#用神经网络完成一轮语音交互)

<a name="测量与扩展"></a>
[测量与扩展](reference/RUNTIME-GUIDE.zh-CN.md#测量与扩展)

</details>
