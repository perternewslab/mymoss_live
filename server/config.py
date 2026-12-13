"""Paths and environment-driven settings. Nothing here imports a model or opens a socket.

Settings come from the process environment first and then from ``.env.local`` in
the checkout (never committed). Secrets are only ever read, never logged.
"""

import os
import secrets
from dataclasses import dataclass
from functools import cache
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]


@cache
def _dotenv():
    values = {}
    path = ROOT / ".env.local"
    if path.is_file():
        for line in path.read_text("utf-8").splitlines():
            line = line.strip()
            if line and not line.startswith("#") and "=" in line:
                key, _, value = line.partition("=")
                values[key.strip()] = value.strip().strip("'\"")
    return values


def env(name, default=""):
    value = os.environ.get(name)
    if value is None:
        value = _dotenv().get(name)
    return default if value is None or value == "" else value


DATA = Path(env("LIVE_DATA", str(ROOT / "data")))
MODELS = Path(env("LIVE_MODELS", str(DATA / "models")))
RUN = DATA / "run"
VOICES = ROOT / "server" / "voices"


def _key_file(name):
    RUN.mkdir(parents=True, exist_ok=True)
    path = RUN / name
    if not path.exists():
        with open(path, "x", encoding="ascii") as handle:
            handle.write(secrets.token_hex(32))
        path.chmod(0o600)
    return path.read_text("ascii").strip()


def speech_key():
    """Shared loopback secret between the gateway and the speech workers."""
    return _key_file("speech.key")


def llm_key():
    """Bearer for the local llama.cpp server."""
    return _key_file("llm.key")


@dataclass(frozen=True)
class Settings:
    asr_url: str
    tts_url: str
    local_url: str  # OpenAI-compatible base URL of the on-GPU model, "" to disable
    local_model: str
    cloud_url: str  # hosted OpenAI-compatible base URL, "" to disable
    cloud_key: str
    cloud_model: str
    deep_model: str
    front: str  # hybrid | local | cloud
    search: bool

    @property
    def has_cloud(self):
        # In local mode the hosted endpoints are not even created, so no code path can reach them by accident.
        return bool(self.cloud_url and self.cloud_key) and self.front != "local"

    @property
    def has_local(self):
        return bool(self.local_url)


@cache
def settings():
    front = env("LIVE_FRONT", "hybrid")
    if front not in ("hybrid", "local", "cloud"):
        raise ValueError("LIVE_FRONT must be hybrid, local or cloud")
    return Settings(
        asr_url=env("LIVE_ASR_URL", "ws://127.0.0.1:18781"),
        tts_url=env("LIVE_TTS_URL", "ws://127.0.0.1:18782"),
        local_url=env("LIVE_LOCAL_URL", "http://127.0.0.1:18778/v1"),
        local_model=env("LIVE_LOCAL_MODEL", "front"),
        cloud_url=env("LIVE_CLOUD_URL", "https://api.deepseek.com"),
        cloud_key=env("DEEPSEEK_API_KEY"),
        cloud_model=env("LIVE_CLOUD_MODEL", "deepseek-flash"),
        deep_model=env("LIVE_DEEP_MODEL", "deepseek-v4-pro"),
        front=front,
        search=env("LIVE_SEARCH", "0" if front == "local" else "1") != "0",
    )
