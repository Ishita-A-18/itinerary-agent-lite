import os

from itinerary.env import load_dotenv


def test_later_line_replaces_placeholder(tmp_path, monkeypatch):
    monkeypatch.delenv("GEMINI_API_KEY", raising=False)
    p = tmp_path / ".env"
    p.write_text("GEMINI_API_KEY=paste-your-key-here\n\nGEMINI_API_KEY=real-key\n", encoding="utf-8")
    load_dotenv(str(p))
    assert os.environ["GEMINI_API_KEY"] == "real-key"


def test_utf16_env_file_from_powershell_echo(tmp_path, monkeypatch):
    monkeypatch.delenv("GEMINI_API_KEY", raising=False)
    p = tmp_path / ".env"
    p.write_bytes("GEMINI_API_KEY=k123\r\n".encode("utf-16"))  # what PS 5.1 `echo > .env` writes
    load_dotenv(str(p))
    assert os.environ["GEMINI_API_KEY"] == "k123"


def test_real_environment_variable_wins(tmp_path, monkeypatch):
    monkeypatch.setenv("GEMINI_API_KEY", "from-shell")
    p = tmp_path / ".env"
    p.write_text("GEMINI_API_KEY=from-file\n", encoding="utf-8")
    load_dotenv(str(p))
    assert os.environ["GEMINI_API_KEY"] == "from-shell"
