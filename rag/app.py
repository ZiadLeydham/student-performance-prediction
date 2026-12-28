"""Opens the chat page in the browser. Double-click start.bat to run it."""
import json
import shutil
import socket
import subprocess
import time
import webbrowser
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path

PORT = 8765
URL = f"http://127.0.0.1:{PORT}"  # not "localhost", which Windows may try over IPv6 first and stall
PAGE = Path(__file__).parent / "page.html"


def is_running(port):
    with socket.socket() as s:
        s.settimeout(1)
        return s.connect_ex(("127.0.0.1", port)) == 0


def start_ollama():
    if is_running(11434):
        return
    if not shutil.which("ollama"):
        raise SystemExit("Ollama was not found. Open the Ollama app, then run this again.")
    print("Starting Ollama...")
    subprocess.Popen(
        ["ollama", "serve"],
        stdout=subprocess.DEVNULL,
        stderr=subprocess.DEVNULL,
        creationflags=subprocess.CREATE_NO_WINDOW,
    )
    for _ in range(30):
        if is_running(11434):
            return
        time.sleep(1)
    raise SystemExit("Ollama did not start. Open the Ollama app, then run this again.")


class Handler(BaseHTTPRequestHandler):
    def reply(self, status, kind, body):
        self.send_response(status)
        self.send_header("Content-Type", f"{kind}; charset=utf-8")
        self.send_header("Content-Length", str(len(body)))
        self.end_headers()
        self.wfile.write(body)

    def do_GET(self):
        if self.path == "/":
            self.reply(200, "text/html", PAGE.read_bytes())
        else:
            self.reply(404, "text/plain", b"Not found")

    def do_POST(self):
        try:
            question = json.loads(self.rfile.read(int(self.headers["Content-Length"])))["question"].strip()
            answer = rag.ask(question) if question else {"kind": "error", "answer": "Type a question first."}
        except Exception as problem:  # show it on the page instead of leaving the page waiting
            print("Error:", repr(problem))
            answer = {"kind": "error", "answer": "Something went wrong. Check that Ollama is open, then ask again."}
        self.reply(200, "application/json", json.dumps(answer).encode())

    def log_message(self, *args):
        pass  # keep the window quiet


if is_running(PORT):  # already open from an earlier double-click
    webbrowser.open(URL)
    raise SystemExit

start_ollama()
print("Loading the project files and the vector database...")
import rag  # here and not at the top, because it needs Ollama running

rag.get_collection()

print("Loading the chat model (the slowest step)...")
rag.fill_form("How many students are there?")

# 127.0.0.1 means only this PC can open the page.
server = ThreadingHTTPServer(("127.0.0.1", PORT), Handler)
print(f"\nReady: {URL}\nKeep this window open. Close it to stop the app.")
webbrowser.open(URL)
server.serve_forever()
