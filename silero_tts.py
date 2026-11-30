"""Синтез речи для ИИ-психолога: Silero v5.6_ru, четыре одобренных голоса.

Голоса и голос по умолчанию берутся из voices.json. Модель грузится один раз,
длинный текст делится на предложения, результат кэшируется на диск.
При ошибке синтеза модуль бросает исключение — тихой подмены голоса нет.
"""

from __future__ import annotations

import hashlib
import io
import json
import logging
import re
import threading
import wave
from pathlib import Path

import torch

log = logging.getLogger(__name__)

HERE = Path(__file__).resolve().parent
MANIFEST = json.loads((HERE / "voices.json").read_text(encoding="utf-8"))
SAMPLE_RATE = int(MANIFEST["sample_rate"])
MODEL_ID = MANIFEST["model"]
VOICES = {v["id"]: v for v in MANIFEST["voices"]}
DEFAULT_VOICE = MANIFEST["default_voice"]
CACHE_DIR = HERE / "voice-cache"

_model = None
_model_lock = threading.Lock()


class UnknownVoiceError(ValueError):
    """Запрошен голос, которого нет в voices.json."""


def _get_model():
    global _model
    if _model is None:
        with _model_lock:
            if _model is None:
                torch.set_num_threads(max(1, min(4, torch.get_num_threads())))
                model, _ = torch.hub.load(
                    repo_or_dir="snakers4/silero-models",
                    model="silero_tts",
                    language="ru",
                    speaker=MODEL_ID,
                    trust_repo=True,
                )
                model.to(torch.device("cpu"))
                _model = model
    return _model


def _split_sentences(text: str) -> list[str]:
    parts = re.split(r"(?<=[.!?…])\s+", text.strip())
    return [p for p in parts if p]


def _to_wav_bytes(audio: "torch.Tensor", sample_rate: int) -> bytes:
    peak = float(audio.abs().max()) if audio.numel() else 0.0
    if peak > 0:
        audio = audio * (0.84 / peak)  # -1.5 dBFS
    pcm = (audio.clamp(-1, 1) * 32767).to(torch.int16).numpy().tobytes()
    buf = io.BytesIO()
    with wave.open(buf, "wb") as wav:
        wav.setnchannels(1)
        wav.setsampwidth(2)
        wav.setframerate(sample_rate)
        wav.writeframes(pcm)
    return buf.getvalue()


def _cache_path(text: str, voice: str, sample_rate: int) -> Path:
    key = hashlib.sha1(f"{voice}|{sample_rate}|{text}".encode()).hexdigest()
    return CACHE_DIR / f"{voice}_{sample_rate}_{key}.wav"


def synthesize(
    text: str,
    voice: str = DEFAULT_VOICE,
    *,
    sample_rate: int = SAMPLE_RATE,
    use_cache: bool = True,
) -> bytes:
    """Вернуть WAV (bytes) для текста выбранным голосом."""
    if voice not in VOICES:
        raise UnknownVoiceError(
            f"голос {voice!r} не найден, доступны: {', '.join(VOICES)}"
        )
    text = text.strip()
    if not text:
        raise ValueError("пустой текст")

    cached = _cache_path(text, voice, sample_rate)
    if use_cache and cached.exists() and cached.stat().st_size > 44:
        return cached.read_bytes()

    model = _get_model()
    speaker = VOICES[voice]["speaker"]
    chunks = [
        model.apply_tts(text=s, speaker=speaker, sample_rate=sample_rate)
        for s in _split_sentences(text)
    ]
    if not chunks:
        raise RuntimeError("синтез не вернул звук")

    pause = torch.zeros(int(sample_rate * 0.15))
    audio = chunks[0]
    for chunk in chunks[1:]:
        audio = torch.cat([audio, pause, chunk])

    wav = _to_wav_bytes(audio, sample_rate)
    if use_cache:
        CACHE_DIR.mkdir(parents=True, exist_ok=True)
        cached.write_bytes(wav)
    return wav


def main() -> None:
    import sys

    if len(sys.argv) < 2:
        print(f"доступные голоса: {', '.join(VOICES)} (по умолчанию {DEFAULT_VOICE})")
        print('использование: python silero_tts.py "текст" [голос] [out.wav]')
        raise SystemExit(2)

    text = sys.argv[1]
    voice = sys.argv[2] if len(sys.argv) > 2 else DEFAULT_VOICE
    out = Path(sys.argv[3]) if len(sys.argv) > 3 else Path(f"{voice}.wav")
    logging.basicConfig(level=logging.INFO)
    out.write_bytes(synthesize(text, voice))
    print(f"saved {out} ({out.stat().st_size} bytes, voice={voice})")


if __name__ == "__main__":
    main()
