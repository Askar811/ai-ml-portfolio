"""
Jarvis background listener - always on, wake-word activated.
Say "Hey Jarvis" anytime and it will listen for your command.
Fully offline: openWakeWord (wake word) + faster-whisper (speech-to-text)
+ Ollama (brain) + pyttsx3 (voice). Can also open/close apps and search
the web directly via jarvis_commands.py. No API keys, no cloud.
"""

import time
import sys
import numpy as np
import sounddevice as sd
import requests
import pyttsx3
from openwakeword.model import Model as WakeWordModel
from faster_whisper import WhisperModel
from jarvis_commands import handle_command

OLLAMA_URL = "http://localhost:11434/api/chat"
LLM_MODEL = "phi4-mini"
SYSTEM_PROMPT = (
    "You are Jarvis, Askar's personal AI assistant. "
    "Be concise, warm, and direct. Keep replies short since they are spoken aloud."
)

SAMPLE_RATE = 16000
FRAME_SIZE = 1280
COMMAND_SECONDS = 5
WAKE_THRESHOLD = 0.5

history = []


def speak(text):
    print(f"Jarvis: {text}")
    try:
        engine = pyttsx3.init()
        engine.setProperty("rate", 175)
        engine.say(text)
        engine.runAndWait()
        engine.stop()
    except Exception as e:
        print(f"(speech error: {e})")


def get_llm_reply(user_text):
    global history
    messages = [{"role": "system", "content": SYSTEM_PROMPT}] + history + [
        {"role": "user", "content": user_text}
    ]
    try:
        resp = requests.post(
            OLLAMA_URL,
            json={
                "model": LLM_MODEL,
                "messages": messages,
                "stream": False,
                "keep_alive": "30m",
                "options": {
                    "num_predict": 150,
                    "temperature": 0.7,
                },
            },
            timeout=180,
        )
        resp.raise_for_status()
        reply = resp.json()["message"]["content"]
    except Exception as e:
        reply = f"I couldn't reach my brain: {e}"
    history.append({"role": "user", "content": user_text})
    history.append({"role": "assistant", "content": reply})
    del history[:-10]
    return reply


def get_reply(user_text):
    """Check for a system command first (open/close app, search), else ask the AI."""
    command_reply = handle_command(user_text)
    if command_reply is not None:
        return command_reply
    return get_llm_reply(user_text)


def record_command(duration=COMMAND_SECONDS):
    audio = sd.rec(int(duration * SAMPLE_RATE), samplerate=SAMPLE_RATE, channels=1, dtype="int16")
    sd.wait()
    return audio.flatten()


def transcribe(audio_int16, whisper_model):
    audio_float = audio_int16.astype(np.float32) / 32768.0
    segments, _ = whisper_model.transcribe(audio_float, language="en", beam_size=1)
    return " ".join(seg.text for seg in segments).strip()


def main_loop():
    print("Loading wake word model (Hey Jarvis)...")
    oww = WakeWordModel(wakeword_models=["hey_jarvis_v0.1"])

    print("Loading speech recognition model (this can take a moment on first run)...")
    whisper_model = WhisperModel("tiny.en", device="cpu", compute_type="int8")

    print("Warming up the AI model so first reply isn't slow...")
    try:
        requests.post(
            OLLAMA_URL,
            json={
                "model": LLM_MODEL,
                "messages": [{"role": "user", "content": "hi"}],
                "stream": False,
                "keep_alive": "30m",
                "options": {"num_predict": 1},
            },
            timeout=180,
        )
    except Exception as e:
        print(f"(warm-up skipped: {e})")

    print("Jarvis background listener is running. Say 'Hey Jarvis' anytime.")
    speak("Jarvis is online.")

    with sd.InputStream(channels=1, samplerate=SAMPLE_RATE, dtype="int16", blocksize=FRAME_SIZE) as stream:
        while True:
            try:
                frame, _ = stream.read(FRAME_SIZE)
                frame = frame.flatten()
                prediction = oww.predict(frame)
                score = max(prediction.values()) if prediction else 0.0

                if score > WAKE_THRESHOLD:
                    print("Wake word detected.")
                    speak("Yes?")
                    cmd_audio = record_command()
                    text = transcribe(cmd_audio, whisper_model)
                    if text:
                        print(f"You said: {text}")
                        reply = get_reply(text)
                        speak(reply)
                    else:
                        speak("I didn't catch that.")
                    oww.reset()
            except Exception as e:
                print(f"(listener error, continuing: {e})")
                time.sleep(1)


if __name__ == "__main__":
    try:
        main_loop()
    except KeyboardInterrupt:
        sys.exit(0)
