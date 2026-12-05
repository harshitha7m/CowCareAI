"""Check the Telegram alert setup (reads .env; never prints the token).

Run:  python telegram_check.py          -> checks token + chat id, lists chats that messaged the bot
      python telegram_check.py --send   -> also sends a test message
"""
import subprocess
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parent
VENV_PYTHON = ROOT / ".venv" / "Scripts" / "python.exe"
if VENV_PYTHON.exists() and Path(sys.prefix).resolve() != (ROOT / ".venv").resolve():
    sys.exit(subprocess.call([str(VENV_PYTHON), str(Path(__file__).resolve()), *sys.argv[1:]], cwd=ROOT))

import requests  # noqa: E402

env = ROOT / ".env"
if not env.exists():
    sys.exit("No .env file. Copy .env.example to .env and fill TELEGRAM_BOT_TOKEN and TELEGRAM_CHAT_ID.")
vals = {}
for line in env.read_text(encoding="utf-8").splitlines():
    if "=" in line and not line.strip().startswith("#"):
        k, v = line.split("=", 1)
        vals[k.strip()] = v.strip().strip('"').strip("'")
tok, chat = vals.get("TELEGRAM_BOT_TOKEN", ""), vals.get("TELEGRAM_CHAT_ID", "")
if not tok or not chat:
    sys.exit("TELEGRAM_BOT_TOKEN and/or TELEGRAM_CHAT_ID is empty in .env")
api = f"https://api.telegram.org/bot{tok}"

me = requests.get(f"{api}/getMe", timeout=15).json()
if not me.get("ok"):
    sys.exit(f"Bot token rejected by Telegram: {me.get('description')}")
bot = me["result"]["username"]
print(f"OK  token valid - bot @{bot}")

ch = requests.get(f"{api}/getChat", params={"chat_id": chat}, timeout=15).json()
if ch.get("ok"):
    print(f"OK  chat {chat} reachable ({ch['result'].get('type')})")
else:
    print(f"!!  chat {chat}: {ch.get('description')}")
    print(f"    Fix: open Telegram, search @{bot}, press START (or send /start), then run this again.")

seen = {}
for u in requests.get(f"{api}/getUpdates", timeout=15).json().get("result", []):
    for key in ("message", "my_chat_member", "edited_message", "channel_post"):
        if u.get(key, {}).get("chat"):
            c = u[key]["chat"]
            seen[str(c["id"])] = c.get("username") or c.get("title") or c.get("first_name") or c.get("type")
if seen:
    print("Chats that have messaged the bot:", ", ".join(f"{i} ({n})" for i, n in seen.items()))
    if chat not in seen:
        print("    Your TELEGRAM_CHAT_ID is not among them - put one of these ids in .env.")

if "--send" in sys.argv and ch.get("ok"):
    r = requests.post(f"{api}/sendMessage", json={"chat_id": chat, "text": "CowCareAI: Telegram check OK"}, timeout=15).json()
    print("OK  test message sent" if r.get("ok") else f"!!  send failed: {r.get('description')}")
print("Remember to restart the app (Ctrl+C, then run app.py again) after editing .env.")
