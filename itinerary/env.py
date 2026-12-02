"""Load KEY=VALUE lines from .env into os.environ (no extra dependency),
and ask for the API key once if it is missing."""
import getpass
import os
import sys


def _read_text(path):
    raw = open(path, "rb").read()
    # Windows PowerShell 5.1's `echo x > .env` writes UTF-16; accept it.
    if raw.startswith((b"\xff\xfe", b"\xfe\xff")):
        return raw.decode("utf-16")
    return raw.decode("utf-8-sig")


def load_dotenv(path=".env"):
    if not os.path.exists(path):
        return
    values = {}  # later lines win, so a key appended by ensure_api_key replaces a placeholder
    for line in _read_text(path).splitlines():
        line = line.strip()
        if not line or line.startswith("#") or "=" not in line:
            continue
        key, value = line.split("=", 1)
        values[key.strip()] = value.strip().strip('"').strip("'")
    for key, value in values.items():
        os.environ.setdefault(key, value)  # a real environment variable still wins


def ensure_api_key(path=".env", name="GEMINI_API_KEY"):
    """First run: ask for the key (hidden input) and save it to .env, which is
    gitignored. The key is never passed on the command line, so it stays out
    of shell history and process lists."""
    current = os.environ.get(name, "")
    if current and current != "paste-your-key-here":
        return
    if not sys.stdin.isatty():
        raise SystemExit(f"{name} is not set. Put it in {path} (see .env.example).")
    print(f"No {name} found. Get a free key at https://aistudio.google.com/apikey")
    key = getpass.getpass("Paste it here (input is hidden): ").strip()
    if not key:
        raise SystemExit("No key given.")
    with open(path, "a", encoding="utf-8") as f:
        f.write(f"\n{name}={key}\n")
    os.environ[name] = key
    print(f"Saved to {path} (gitignored).\n")
