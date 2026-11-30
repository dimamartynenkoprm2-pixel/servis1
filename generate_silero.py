"""Генерация образцов silero-голосов (v5_6_ru) для теста голосов ИИ-психолога."""
import wave
from pathlib import Path

import torch

PHRASES = [
    "Здравствуйте. Я рад, что вы решили поговорить. Расскажите, что вас беспокоит больше всего?",
    "Похоже, вам сейчас непросто. Ваши чувства совершенно понятны и естественны.",
    "Давайте не будем спешить. Я здесь, чтобы выслушать вас внимательно, без всяких оценок.",
]
VOICES = ["eugene", "xenia", "aidar", "baya", "kseniya"]
SR = 48000
OUT = Path("voice-lab")

torch.set_num_threads(4)
model, _ = torch.hub.load(
    repo_or_dir="snakers4/silero-models",
    model="silero_tts",
    language="ru",
    speaker="v5_6_ru",
    trust_repo=True,
)
model.to(torch.device("cpu"))

for name in VOICES:
    for i, phrase in enumerate(PHRASES, 1):
        audio = model.apply_tts(text=phrase, speaker=name, sample_rate=SR)
        path = OUT / f"silero5_{name}_{i}.wav"
        data = (audio.clamp(-1, 1) * 32767).to(torch.int16).numpy().tobytes()
        with wave.open(str(path), "wb") as wav:
            wav.setnchannels(1)
            wav.setsampwidth(2)
            wav.setframerate(SR)
            wav.writeframes(data)
        print("saved", path)
