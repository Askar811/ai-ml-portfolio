# Offline Voice Assistant

A personal assistant for Windows that wakes on "Hey Jarvis", understands speech, and replies out loud. Everything runs on the local machine, with no API keys and no cloud calls for the AI.

## How it works

1. **Wake word:** openWakeWord listens to the microphone for "Hey Jarvis".
2. **Speech to text:** faster-whisper (`tiny.en`, int8 on CPU) transcribes a 5-second command.
3. **Commands first:** simple requests such as "open notepad" or "search for..." are matched with patterns and handled at once.
4. **Language model:** everything else goes to `phi4-mini` through Ollama, with recent conversation as context.
5. **Reply:** pyttsx3 speaks the answer. A Flask page gives the same chat in a browser.

To keep replies quick on a CPU, the model is warmed up at start, kept in memory for 30 minutes, and limited to 150 tokens per reply.

## Run it

Needs Windows, Python 3.12 or similar, and [Ollama](https://ollama.com).

```bash
ollama pull phi4-mini
pip install -r requirements.txt
python jarvis_launcher.py
```

## Notes

- The web page listens on your local network without a login, so use it only on a network you trust.
- HTTPS is optional: add your own `jarvis_cert.pem` and `jarvis_key.pem`. Never commit the key.

Developed with the help of AI coding assistants.
