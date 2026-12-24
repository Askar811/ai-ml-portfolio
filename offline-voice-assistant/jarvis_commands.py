"""
Jarvis system commands - lets Jarvis open apps, search the web, and close apps
directly on your PC. No API key, no cloud - just Windows' own launchers.

How it works: incoming text is checked against simple patterns like
"open notepad" or "search for python tutorials" BEFORE it's sent to the AI.
If it matches, it's handled instantly here. Otherwise it falls through to
the normal AI conversation.
"""

import re
import subprocess
import webbrowser
from urllib.parse import quote

# --------------------------------------------------------------------------
# App name -> how to open it, and (optionally) the process name to close it.
# Add your own apps here if "open X" doesn't work - see the bottom of this
# file for how to find the right values.
# --------------------------------------------------------------------------
APP_MAP = {
    "notepad":            {"open": "notepad.exe",   "process": "notepad.exe"},
    "calculator":         {"open": "calc.exe",       "process": "CalculatorApp.exe"},
    "calc":                {"open": "calc.exe",       "process": "CalculatorApp.exe"},
    "paint":               {"open": "mspaint.exe",    "process": "mspaint.exe"},
    "word":                 {"open": "winword",        "process": "WINWORD.EXE"},
    "excel":               {"open": "excel",          "process": "EXCEL.EXE"},
    "powerpoint":          {"open": "powerpnt",       "process": "POWERPNT.EXE"},
    "chrome":              {"open": "chrome",         "process": "chrome.exe"},
    "google chrome":       {"open": "chrome",         "process": "chrome.exe"},
    "edge":                 {"open": "msedge",         "process": "msedge.exe"},
    "firefox":             {"open": "firefox",        "process": "firefox.exe"},
    "spotify":             {"open": "spotify:",       "process": "Spotify.exe"},
    "file explorer":       {"open": "explorer.exe",   "process": None},
    "explorer":            {"open": "explorer.exe",   "process": None},
    "settings":            {"open": "ms-settings:",   "process": None},
    "control panel":       {"open": "control.exe",    "process": None},
    "task manager":        {"open": "taskmgr.exe",    "process": None},
    "command prompt":      {"open": "cmd.exe",        "process": "cmd.exe"},
    "terminal":            {"open": "wt.exe",         "process": "WindowsTerminal.exe"},
    "vs code":              {"open": "code",           "process": "Code.exe"},
    "visual studio code":  {"open": "code",           "process": "Code.exe"},
    "vscode":              {"open": "code",           "process": "Code.exe"},
}


def _open_app(target):
    """Launch an app, URI (settings:, spotify:), or .exe by name."""
    try:
        subprocess.Popen(f'start "" "{target}"', shell=True)
        return True
    except Exception:
        return False


def _close_app(process_name):
    try:
        subprocess.run(
            ["taskkill", "/F", "/IM", process_name],
            capture_output=True, timeout=5
        )
        return True
    except Exception:
        return False


def _find_app(name):
    """Fuzzy-match a spoken app name against APP_MAP."""
    name = name.strip().lower()
    if name in APP_MAP:
        return name, APP_MAP[name]
    for key in APP_MAP:
        if key in name or name in key:
            return key, APP_MAP[key]
    return None, None


def handle_command(text):
    """
    Returns a spoken confirmation string if this text was a system command
    Jarvis handled directly, or None if it should go to the AI instead.
    """
    t = text.strip().lower()

    # --- "open <app or website>" -----------------------------------------
    m = re.match(r"^open (?:the )?(.+)$", t)
    if m:
        target_raw = m.group(1).strip()

        # Looks like a website?
        if "." in target_raw and " " not in target_raw:
            url = target_raw if target_raw.startswith("http") else f"https://{target_raw}"
            webbrowser.open(url)
            return f"Opening {target_raw}."

        key, app = _find_app(target_raw)
        if app:
            if _open_app(app["open"]):
                return f"Opening {key.title()}."
            return f"I found {key}, but couldn't launch it."
        return f"I don't know how to open '{target_raw}' yet. You can add it to APP_MAP in jarvis_commands.py."

    # --- "close <app>" ------------------------------------------------------
    m = re.match(r"^close (?:the )?(.+)$", t)
    if m:
        target_raw = m.group(1).strip()
        key, app = _find_app(target_raw)
        if app and app["process"]:
            if _close_app(app["process"]):
                return f"Closing {key.title()}."
            return f"I couldn't close {key}."
        return f"I don't know how to close '{target_raw}'."

    # --- YouTube search: "search youtube for X" / "play X on youtube" ------
    m = re.match(r"^(?:search youtube for|youtube search for|youtube) (.+)$", t)
    if m:
        query = m.group(1).strip()
        webbrowser.open(f"https://www.youtube.com/results?search_query={quote(query)}")
        return f"Searching YouTube for {query}."

    m = re.match(r"^play (.+) on youtube$", t)
    if m:
        query = m.group(1).strip()
        webbrowser.open(f"https://www.youtube.com/results?search_query={quote(query)}")
        return f"Searching YouTube for {query}."

    # --- Spotify search: "play X on spotify" --------------------------------
    m = re.match(r"^play (.+) on spotify$", t)
    if m:
        query = m.group(1).strip()
        webbrowser.open(f"https://open.spotify.com/search/{quote(query)}")
        return f"Searching Spotify for {query}."

    # --- General web search: "search for X" / "google X" ---------------------
    m = re.match(r"^(?:search for|search|google)\s+(.+)$", t)
    if m:
        query = m.group(1).strip()
        webbrowser.open(f"https://www.google.com/search?q={quote(query)}")
        return f"Searching Google for {query}."

    return None  # not a system command - let the AI handle it normally
