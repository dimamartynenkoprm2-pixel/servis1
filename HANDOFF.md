# Как подхватить работу в другом чате

Репозиторий: https://github.com/dimamartynenkoprm2-pixel/servis1

Это голосовая лаборатория для ИИ-психолога: здесь выбраны и проверены голоса,
написан модуль синтеза и записаны тестовые образцы.

## Что где лежит

| Файл / папка | Что это | Нужен ли в приложении |
|---|---|---|
| `silero_tts.py` | Готовый модуль синтеза: `synthesize(text, voice)` возвращает WAV (bytes) | **Да, это ядро** |
| `voices.json` | Список 4 голосов и голос по умолчанию (`eugene`) | **Да** |
| `preferences.json` | Решение по голосам: какие одобрены, какие отклонены | Да, как журнал решений |
| `voice-lab/prepared/*.wav` | Эталонные образцы 4 голосов (по 3 фразы, обработаны) | Нет, для прослушивания |
| `voice-lab/*.wav` | Сырые образцы (v4, v5.6, Piper) для сравнения | Нет |
| `index.html` | Страница прослушивания голосов | Нет, демо |
| `generate_silero.py` | Пересборка образцов Silero v5.6 | Нет, утилита |
| `generate_voices.py` | Пересборка образцов Piper (нужны ONNX из `voice-lab-src/`) | Нет, утилита |
| `voice-lab-src/` | ONNX-модели Piper, 242 МБ | **Нет, в git не входит** |
| `voice-cache/` | Кэш синтеза, создаётся сам | Нет |

## Выбранные голоса

- `eugene` — по умолчанию, мужской
- `xenia` — женский
- `aidar` — мужской
- `kseniya` — женский

Отклонены: baya, все RHVoice, все Piper, Silero v4, facebook/mms-tts-rus.

## Как запустить синтез с нуля

```bash
git clone https://github.com/dimamartynenkoprm2-pixel/servis1.git
cd servis1
pip install torch --index-url https://download.pytorch.org/whl/cpu
pip install omegaconf

python silero_tts.py "Здравствуйте. Как вы себя чувствуете?" aidar out.wav
python silero_tts.py            # список голосов
```

Модель Silero v5.6 (~141 МБ) скачается автоматически из
https://models.silero.ai/models/tts/ru/v5_6_ru.pt в кэш torch при первом вызове.

Из кода:

```python
from silero_tts import synthesize, DEFAULT_VOICE, VOICES

wav_bytes = synthesize("Как вы себя чувствуете?", voice="eugene")
```

Модуль: грузит модель один раз, режет текст на предложения, нормализует громкость
до −1.5 dBFS, кэширует фразы на диск. Неизвестный голос бросает
`UnknownVoiceError`, сбой синтеза — исключение: тихой подмены браузерным голосом нет.

## Что не входит в репозиторий

- `voice-lab-src/*.onnx` — модели Piper (4 файла по ~60 МБ). Скачать:
  https://huggingface.co/rhasspy/piper-voices/tree/main/ru/ru_RU
  (файлы `*.onnx` и `*.onnx.json` для denis, dmitri, irina, ruslan)
- Модель Silero v5.6 — качается автоматически при первом синтезе.

## Если нужно переслушать

```bash
python -m http.server 3000
# открыть http://127.0.0.1:3000
```
