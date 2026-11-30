"""Генерация образцов для теста голосов ИИ-психолога (Piper)."""
import wave
from pathlib import Path

from piper import PiperVoice, SynthesisConfig

PHRASES = [
    "Здравствуйте. Я рад, что вы решили поговорить. Расскажите, что вас беспокоит больше всего?",
    "Похоже, вам сейчас непросто. Ваши чувства совершенно понятны и естественны.",
    "Давайте не будем спешить. Я здесь, чтобы выслушать вас внимательно, без всяких оценок.",
]
VOICES = ["denis", "dmitri", "irina", "ruslan"]
OUT = Path("voice-lab")

for name in VOICES:
    voice = PiperVoice.load(f"voice-lab-src/{name}.onnx")
    for i, phrase in enumerate(PHRASES, 1):
        cfg = SynthesisConfig()
        path = OUT / f"piper_{name}_{i}.wav"
        with wave.open(str(path), "wb") as wav:
            voice.synthesize_wav(phrase, wav, syn_config=cfg)
        print("saved", path)
