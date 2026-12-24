from flask import Flask, render_template, request, jsonify
import requests
from jarvis_commands import handle_command

app = Flask(__name__)

OLLAMA_URL = "http://localhost:11434/api/chat"
MODEL = "phi4-mini"
SYSTEM_PROMPT = (
    "You are Jarvis, Askar's personal AI assistant. "
    "Be concise, warm, and direct. Since replies are often spoken aloud, "
    "keep answers short and conversational unless asked for detail."
)

@app.route("/")
def index():
    return render_template("index.html")

@app.route("/chat", methods=["POST"])
def chat():
    data = request.get_json(force=True)
    user_msg = data.get("message", "").strip()
    history = data.get("history", [])
    if not user_msg:
        return jsonify({"reply": ""})

    # First check if this is a system command (open/close an app, search, etc.)
    # Handled instantly, no AI call needed.
    command_reply = handle_command(user_msg)
    if command_reply is not None:
        return jsonify({"reply": command_reply})

    messages = [{"role": "system", "content": SYSTEM_PROMPT}] + history + [
        {"role": "user", "content": user_msg}
    ]
    try:
        resp = requests.post(
            OLLAMA_URL,
            json={
                "model": MODEL,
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
        return jsonify({"reply": reply})
    except requests.exceptions.ConnectionError:
        return jsonify({
            "reply": "I can't reach Ollama. Give it a few seconds and try again."
        }), 200
    except Exception as e:
        return jsonify({"reply": f"Something went wrong: {e}"}), 200

if __name__ == "__main__":
    import os
    cert_path = os.path.join(os.path.dirname(os.path.abspath(__file__)), "jarvis_cert.pem")
    key_path = os.path.join(os.path.dirname(os.path.abspath(__file__)), "jarvis_key.pem")
    if os.path.exists(cert_path) and os.path.exists(key_path):
        app.run(host="0.0.0.0", port=5000, ssl_context=(cert_path, key_path))
    else:
        print("WARNING: no certificate found, running without HTTPS. "
              "Voice input will only work on this PC (localhost), not on your phone.")
        app.run(host="0.0.0.0", port=5000)
