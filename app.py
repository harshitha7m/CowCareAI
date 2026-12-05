
import socket
import subprocess
import sys
import threading
import webbrowser
from pathlib import Path

ROOT = Path(__file__).resolve().parent
VENV_PYTHON = ROOT / ".venv" / "Scripts" / "python.exe"
HOST, PORT = "127.0.0.1", 8000
URL = f"http://{HOST}:{PORT}"

# Always run inside the project's virtual environment, whichever Python VS Code picked.
if VENV_PYTHON.exists() and Path(sys.prefix).resolve() != (ROOT / ".venv").resolve():
    sys.exit(subprocess.call([str(VENV_PYTHON), str(Path(__file__).resolve()), *sys.argv[1:]], cwd=ROOT))


def port_in_use():
    with socket.socket() as s:
        return s.connect_ex((HOST, PORT)) == 0


if __name__ == "__main__":
    if port_in_use():
        print(f"CowCareAI is already running at {URL} - opening it in your browser.")
        webbrowser.open(URL)
        sys.exit(0)
    import uvicorn

    print(f"Starting CowCareAI on {URL}  (models load in the background; press Ctrl+C to stop)")
    threading.Timer(4.0, lambda: webbrowser.open(URL)).start()
    sys.path.insert(0, str(ROOT))
    uvicorn.run("backend.api.main:app", host=HOST, port=PORT, app_dir=str(ROOT))
