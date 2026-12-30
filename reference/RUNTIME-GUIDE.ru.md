**Полное руководство.** Разобранные примеры, технические детали, доказательства и ограничения. [Начать с обзора](../README.ru.md). Команды выполняются из корня репозитория.

---

<img src="../docs/mark.png" alt="" width="58" align="left">

# S2S

[![Test](https://github.com/romantrnt/s2s/actions/workflows/test.yml/badge.svg)](https://github.com/romantrnt/s2s/actions/workflows/test.yml)
[![Python 3.11+](https://img.shields.io/badge/Python-3.11%2B-285678)](../pyproject.toml)
[![Documentation](https://img.shields.io/badge/docs-configuration_lab-ad480f)](https://romantrnt.github.io/s2s/#configure)

[English](../README.md) · **Русский** · [简体中文](../README.zh-CN.md)

**Соберите речевой конвейер на Python.** Расшифруйте WAV, озвучьте текст или подключите микрофон к языковой модели с потоковым ответом. Можно сменить голос, сохранив распознаватель, и включать преобразование голоса одной переменной окружения.

[![Смотреть на русском — Первый сэмпл · elevenlabs.io](../docs/film/first-sample-ru.jpg)](https://romantrnt.github.io/s2s/film/?lang=ru)

**[▶ Первый сэмпл · elevenlabs.io](https://romantrnt.github.io/s2s/film/?lang=ru)** · 3:50 · 1080p · [Скачать MP4 (66,5 МиБ)](https://github.com/romantrnt/s2s/releases/download/first-sample-v3/S2S_RU_v3-elevenlabs.io.mp4)

Проследите путь от вопроса в микрофоне до первого звука ответа. Голос диктора синтезирован в ElevenLabs. Только для некоммерческого просмотра.

[Документация](https://romantrnt.github.io/s2s/) · [Конфигуратор](https://romantrnt.github.io/s2s/#configure) · [Примеры](../examples) · [Python API](https://romantrnt.github.io/s2s/#api) · [Замеры](https://romantrnt.github.io/s2s/#timing)

[Потоковый PCM, языковые профили и две модели расстановки ударений](../docs/voice.md) работают вместе и по отдельности. Для русского языка используется [Accentik от TeraSpace](https://huggingface.co/TeraSpace/accentik).

## Первый голосовой запрос

Понадобится Linux с Git, Python 3.11–3.13 и командой `espeak`. В Debian или Ubuntu сначала установите пакеты `espeak` и `python3-venv`.

```bash
git clone https://github.com/romantrnt/s2s.git
cd s2s
python3 -m venv .venv
source .venv/bin/activate
python -m pip install '.[demo]'
s2s demo -o reply.wav
```

Демо синтезирует речь, распознаёт её через PocketSphinx и снова озвучивает полученный текст. Результат сохраняется в монофайл WAV с частотой 24 кГц. После установки всё работает локально, без микрофона и ключей API. Компактная английская модель иногда ошибается при распознавании синтетической речи.

```bash
s2s asr reply.wav                         # только распознавание
s2s say "Welcome." -o welcome.wav         # сразу озвучить текст
s2s --metrics file welcome.wav -o out.wav
```

## Как проходит запрос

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

Валидатор может проверять весь ответ до синтеза или каждый фрагмент по мере поступления. Подключите [свои правила](../examples/policy.py) или [совместимый чат через API](../examples/chat.toml). Уже прозвучавшую часть ответа отозвать нельзя.

## Выбор голоса

Установите дополнительные зависимости и подготовьте [локальные файлы моделей](https://romantrnt.github.io/s2s/#engines). В примере используется испанский голос Piper. Для последней команды нужна настроенная среда RVC.

```bash
python -m pip install '.[piper]'
s2s -c examples/piper.toml say "Buen día." -o base.wav
S2S_RVC=1 s2s -c examples/piper.toml say "Buen día." -o converted.wav
```

| Компонент | Зависимости | Настройки | Что проверено |
|---|---|---|---|
| PocketSphinx и eSpeak | `demo` | По умолчанию | Полный путь от речи до речи на CPU |
| Faster Whisper | `whisper` | [Испанский](../examples/piper.toml) · [Русский](../examples/neural.toml) | Распознавание русской речи на CPU многоязычной моделью tiny |
| Совместимые API распознавания, чата и проверки | Базовая установка | [API](../examples/api.toml) · [Проверка](../examples/chat.toml) | Имитация HTTP-ответов |
| Piper | `piper` | [Базовый](../examples/piper.toml) · [RVC](../examples/piper-rvc.toml) | Синтез русской речи на CPU голосом Denis medium |
| VoxCPM2 | `vox` | [Базовый](../examples/vox.toml) · [RVC](../examples/vox-rvc.toml) | Тест интерфейса адаптера |
| Shtorm-VoxCPM2-RU | `vox,ru` | [Базовый](../examples/shtorm.toml) · [RVC](../examples/shtorm-rvc.toml) | Тест интерфейса адаптера |
| RVC v2 | [Отдельный интерпретатор](https://romantrnt.github.io/s2s/#conversion) | `S2S_RVC=1` | Экспериментальный режим. Проверены маршрутизация и возврат к исходному голосу |
| PortAudio с порогом энергии или Silero VAD | `live`, дополнительно `vad` | [Запись](../examples/live.toml) | Выбор детектора и определение конца реплики на синтетических данных |

Команда `s2s devices` покажет устройства. Для одной реплики выполните `s2s -c examples/live.toml listen`, для диалога замените `listen` на `mic`. Используйте гарнитуру, запрашивайте согласие на запись и проверяйте адреса внешних API. Работа с физическими устройствами, производительность GPU, качество преобразования голоса и другие сочетания нейросетей пока не проверены.

## Пример с нейросетями

В [примере для CPU](https://romantrnt.github.io/s2s/#neural) Piper Denis озвучивает русский текст, Faster Whisper tiny распознаёт фразу, а Piper произносит результат. [Отдельная проверка](../examples/neural.py) охватывает поступление текста частями, отмену ответа и следующий запрос. Сначала подготовьте обе модели локально.

```bash
python -m pip install '.[piper,whisper]'
python examples/neural.py
```

Так проверяется прохождение аудио. Модель tiny допускала ошибки на синтетической речи.

Для русских ударений [сравните пять режимов на CPU](../docs/voice.md#measurements) или после установки моделей выполните `python -m examples.stress_quality examples/stress.toml --test`. При совместной работе двух моделей по умолчанию выбран Balanced. В режиме Conservative требуется полное согласие.

## Замеры и расширение

[Оставляйте модели в памяти и настраивайте воспроизведение](../docs/workers.md). Доступны [отдельный процесс Piper](../examples/resident.toml), постоянно работающий процесс преобразования голоса, настройка буфера обратного вызова и склонение русских существительных. Piper проверен на CPU с голосом Denis. Передача данных в RVC проверена на синтетическом примере.

В [руководстве по проверке и настройке](../docs/acceptance.md) описаны пороги прерывания, ограничения по числу слов, изменение частоты дискретизации и размеры очередей. Выполните `python -m examples.processing_bench` для теста с синтетическими сигналами или `s2s inspect output.wav` для анализа файла.

Команда `python examples/benchmark.py` выполняет один холодный и пять прогретых запусков на синтетической речи. В одном тесте на CPU под Linux от поступления входного PCM до первого выходного сэмпла прошло **406 мс при холодном запуске и 166 мс по медиане после прогрева**. Время работы устройств, чата и преобразования голоса исключено. [Методика и ограничения](https://romantrnt.github.io/s2s/#timing).

Команда `s2s schema` выводит JSON Schema, а `s2s -c local.toml check` проверяет настройки. См. [правила участия](../CONTRIBUTING.md) и [условия использования кода и моделей](../NOTICE.md). В поставку кода не входят веса моделей и голосовые записи.
