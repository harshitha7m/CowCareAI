"""Test configuration: isolated SQLite DB, no .env secrets, no real Telegram calls."""
import os
import sys
import tempfile
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
_tmp = tempfile.mkdtemp(prefix="cowcare_test_")
os.environ["COWCARE_DB_PATH"] = str(Path(_tmp) / "test.sqlite3")
os.environ["COWCARE_SKIP_DOTENV"] = "1"
os.environ.pop("TELEGRAM_BOT_TOKEN", None)
os.environ.pop("TELEGRAM_CHAT_ID", None)
