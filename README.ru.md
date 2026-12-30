<img src="docs/mark.png" alt="" width="58" align="left">

# S2S

[![Test](https://github.com/romantrnt/s2s/actions/workflows/test.yml/badge.svg)](https://github.com/romantrnt/s2s/actions/workflows/test.yml)
[![Python 3.11+](https://img.shields.io/badge/Python-3.11%2B-285678)](pyproject.toml)
[![Documentation](https://img.shields.io/badge/docs-configuration_lab-ad480f)](https://romantrnt.github.io/s2s/#configure)

[English](README.md) | [**Русский**](README.ru.md) | [简体中文](README.zh-CN.md)

Соберите распознавание речи, необязательный диалог, проверку ответа и синтез в Python. Начните с локального прохода WAV → WAV, затем заменяйте отдельные этапы, не пересобирая весь конвейер.

[**Документация**](https://romantrnt.github.io/s2s/) · [Собрать конфигурацию](https://romantrnt.github.io/s2s/#configure) · [Полное руководство](reference/RUNTIME-GUIDE.ru.md)

<a name="your-first-speech-turn"></a>

## Первый речевой проход

Нужны Linux, Git, **Python 3.11–3.13** и **исполняемый `espeak`**. На Debian или Ubuntu сначала установите `espeak` и `python3-venv`.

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

В исходной конфигурации демо eSpeak произносит «two three», PocketSphinx распознаёт речь, затем eSpeak озвучивает результат в `reply.wav`: моно PCM, **24 кГц**. Микрофон и ключ API не нужны; после установки проход работает офлайн. Компактный английский распознаватель может ошибаться на синтетических голосах: это демонстрация аудиотракта, а не бенчмарк точности.

<a name="first-sample"></a>

## До первого сэмпла ответа

```mermaid
flowchart LR
  Mic["Микрофон"] --> VAD["Определение границ речи"] --> ASR
  WAV --> ASR
  ASR --> Text["Текст"]
  Text --> Chat["Языковая модель по выбору"] --> Split["Разбиение на фрагменты"]
  Text --> Split
  Split --> Speak["Нормализация и синтез"]
  Speak --> Convert["RVC по выбору"] --> Out["Динамик или WAV"]
  Speak --> Out
  VAD -. прерывание .-> Out
```

Распознавание, диалог и синтез выбираются отдельно. Готовый текст минует распознавание; `direct=True` также пропускает диалог. Один `Runtime` владеет одной полосой вывода и переиспользует движки между репликами. Потоковый вывод использует ограниченные очереди и отмену: не обязательно ждать окончания всей генерации, чтобы начать звук.

Проверка может охватывать целый ответ или отдельные фрагменты. Уже прозвучавший звук отозвать нельзя. [Пример проверки](examples/policy.py) · [потоковая петля без устройств](examples/loopback.py) · [отмена и буферизация](docs/acceptance.md).

<a name="compose-a-turn"></a>

## Тот же Runtime в Python

```python
import asyncio
from s2s_core import Runtime

async def main():
    with Runtime() as speech:
        audio = await speech.render("Welcome.", direct=True)
        print(audio.rate, len(audio.samples))

asyncio.run(main())
```

Пример озвучивает готовый текст исходным движком и возвращает аудио, без распознавания и диалога. `python -m examples.loopback` показывает путь синтетический PCM → инкрементальное распознавание → вывод, не открывая устройство захвата. [Python API](https://romantrnt.github.io/s2s/#api).

<a name="choose-a-voice"></a>

## Меняйте конкретный этап

[Конфигуратор](https://romantrnt.github.io/s2s/#configure) создаёт `local.toml` и соответствующие команды. Он не запускает модели в браузере. Сохраните файл в клоне, проверьте через `s2s -c local.toml check`, затем подготовьте нужные локальные модели.

| Что попробовать | Откуда начать | Какие проверки уже есть |
|---|---|---|
| Небольшой речевой проход офлайн | [Исходные PocketSphinx + eSpeak](https://romantrnt.github.io/s2s/#install) | Реальный проход на CPU, без отдельной загрузки модели. |
| Нейросетевые распознавание и синтез | [Whisper tiny + Piper Denis](examples/neural.toml) · [подготовка](https://romantrnt.github.io/s2s/#neural) | CPU-инференс на синтетической русской речи; tiny ASR ошибался в словах. |
| HTTP-диалог, ASR или проверка | [API](examples/api.toml) · [проверка ответа](examples/chat.toml) | HTTP-моки и тесты контрактов. |
| VoxCPM2, Shtorm или RVC | [Руководство по движкам](reference/RUNTIME-GUIDE.ru.md#выбор-голоса) | Контракты адаптеров; маршрутизация, fallback RVC и транспорт worker проверены на синтетических фикстурах. |

Наличие адаптера не означает проверки всех сочетаний моделей, преобразованных голосов, микрофонов или GPU. [Нужные файлы и условия](https://romantrnt.github.io/s2s/#engines) · [права и зависимости](NOTICE.md).

<a name="measure-and-extend"></a>

## Измеряйте свой фактический маршрут

В одном зафиксированном запуске Linux CPU получены **406 мс на холодном старте** и **166 мс медианы после прогрева** от готового входного PCM до первого выходного PCM. Захват, диалог и преобразование голоса в эти числа не входят; это не полная задержка разговора.

`python examples/benchmark.py` повторяет синтетическую методику. Для своей конфигурации отдельно смотрите `--metrics`, прогрев, бюджеты очередей и устройство воспроизведения.

- [Прогретые процессы](docs/workers.md): отдельный Piper, необязательное resident-преобразование и буферы вывода.
- [Русское произношение](docs/voice.md): языковые профили и парные режимы ударений с измеренными CPU-примерами.
- [Проверки Runtime](docs/acceptance.md): прерывание, ресэмплинг, лимиты и очереди.
- [Полное руководство](reference/RUNTIME-GUIDE.ru.md): все прежние команды, таблица адаптеров и способы расширения.

<a name="walkthrough"></a>

## Посмотрите разбор

[![First Sample](docs/film/first-sample-ru.jpg)](https://romantrnt.github.io/s2s/film/?lang=ru)

«Первый сэмпл» · 3:50 · синтетические голоса. Путь вопроса от речи до первого сэмпла ответа. Только некоммерческий просмотр.

[First Sample](https://romantrnt.github.io/s2s/film/?lang=ru) · [MP4](https://github.com/romantrnt/s2s/releases/download/first-sample-v3/S2S_RU_v3-elevenlabs.io.mp4)

[Участие в разработке](CONTRIBUTING.md) · [Условия моделей и зависимостей](NOTICE.md)

Публичность репозитория не предоставляет открытую лицензию на перераспространение. В дереве исходников нет весов моделей или голосовых записей.

<details>
<summary>Полное оглавление руководства</summary>

<a name="первый-голосовой-запрос"></a>
[Первый голосовой запрос](reference/RUNTIME-GUIDE.ru.md#первый-голосовой-запрос)

<a name="как-проходит-запрос"></a>
[Как проходит запрос](reference/RUNTIME-GUIDE.ru.md#как-проходит-запрос)

<a name="выбор-голоса"></a>
[Выбор голоса](reference/RUNTIME-GUIDE.ru.md#выбор-голоса)

<a name="пример-с-нейросетями"></a>
[Пример с нейросетями](reference/RUNTIME-GUIDE.ru.md#пример-с-нейросетями)

<a name="замеры-и-расширение"></a>
[Замеры и расширение](reference/RUNTIME-GUIDE.ru.md#замеры-и-расширение)

</details>
