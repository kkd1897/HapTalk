from enum import Enum
import os

try:
    from dotenv import load_dotenv

    load_dotenv()
except ImportError:
    pass

from .utilities import strtobool


class AppMode(Enum):
    DEBUG = 0  # Skip NI-DAQ hardware playback and display debug metadata
    TEST = 1   # Enable NI-DAQ vibrotactile hardware playback


def parse_app_mode(value: str | None = None) -> AppMode:
    """Parse CH_APP_MODE ('DEBUG' or 'TEST') into an AppMode enum."""
    raw = (value if value is not None else os.getenv("CH_APP_MODE", "DEBUG")).strip().upper()
    if raw == "DEBUG":
        return AppMode.DEBUG
    if raw == "TEST":
        return AppMode.TEST
    raise ValueError("Invalid value for CH_APP_MODE. Set it to 'DEBUG' or 'TEST'.")


CH_APP_MODE: AppMode = parse_app_mode()
CH_DISABLE_OPENAI: bool = strtobool(os.getenv("CH_DISABLE_OPENAI", "false"))
CH_DISABLE_FIREBASE: bool = strtobool(os.getenv("CH_DISABLE_FIREBASE", "true"))

HAPTALK_DAQ_CHANNEL: str = os.getenv("HAPTALK_DAQ_CHANNEL", "Dev1/ao0")
HAPTALK_AUDIO_PREVIEW_SPEEDUP: float = float(os.getenv("HAPTALK_AUDIO_PREVIEW_SPEEDUP", "3.0"))
HAPTALK_WHISPER_MODEL: str = os.getenv("HAPTALK_WHISPER_MODEL", "base")
HAPTALK_LANGUAGE: str = os.getenv("HAPTALK_LANGUAGE", "ko")
