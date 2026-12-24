"""
Master launcher for Jarvis. Starts:
1. Ollama (the local AI brain)
2. The phone/PC web interface (Flask, for browser access over wifi)
3. The always-on "Hey Jarvis" wake-word listener (this PC's microphone)

This is the single script that runs silently at Windows login.
"""

import subprocess
import sys
import os
import time

BASE_DIR = os.path.dirname(os.path.abspath(__file__))
CREATE_NO_WINDOW = 0x08000000


def start_background(args):
    return subprocess.Popen(
        args,
        creationflags=CREATE_NO_WINDOW if sys.platform == "win32" else 0,
        cwd=BASE_DIR,
    )


def main():
    try:
        start_background(["ollama", "serve"])
    except FileNotFoundError:
        print("Ollama not found on PATH - assuming it's already running as a service.")
    time.sleep(3)

    start_background([sys.executable, os.path.join(BASE_DIR, "app.py")])

    import jarvis_listener
    jarvis_listener.main_loop()


if __name__ == "__main__":
    main()
