from __future__ import annotations

import os
from dataclasses import dataclass

from dotenv import load_dotenv


@dataclass(frozen=True)
class Config:
    # Agora credentials
    agora_app_id: str
    agora_app_certificate: str
    agora_customer_key: str
    agora_customer_secret: str
    agora_channel_name: str
    agora_stt_language: str
    agora_publisher_uid: int
    agora_stt_bot_uid: str

    # General
    log_level: str
    use_mock_transcriber: bool
    wake_phrase: str
    vad_aggressiveness: int
    silence_duration_ms: int
    max_utterance_ms: int
    confirmation_timeout_s: int
    target_window_name: str
    audio_device: str | None

    # Local wake word
    use_local_wake_word: bool
    wake_word_model_path: str
    wake_word_threshold: float

    # Confirmation
    require_confirmation: bool

    # Continue recording
    continue_recording: bool
    continue_timeout_s: int

    # Push-to-talk
    ptt_key: str

    # Audio processing
    noise_reduction: bool

    # Smallest AI
    smallest_api_key: str

    # Overlay
    show_overlay: bool

    # Hardcoded audio format
    sample_rate: int = 16000
    channels: int = 1


def _env(key: str, default: str = "") -> str:
    return os.environ.get(key, default)


def _env_bool(key: str, default: bool = False) -> bool:
    return _env(key, str(default)).lower() in ("true", "1", "yes")


def _env_int(key: str, default: int = 0) -> int:
    raw = _env(key, str(default))
    return int(raw) if raw else default


def _env_float(key: str, default: float = 0.0) -> float:
    raw = _env(key, str(default))
    return float(raw) if raw else default


def load_config() -> Config:
    load_dotenv()

    use_mock = _env_bool("USE_MOCK_TRANSCRIBER", False)

    return Config(
        agora_app_id=_env("AGORA_APP_ID") if not use_mock else _env("AGORA_APP_ID", "mock"),
        agora_app_certificate=_env("AGORA_APP_CERTIFICATE") if not use_mock else _env("AGORA_APP_CERTIFICATE", "mock"),
        agora_customer_key=_env("AGORA_CUSTOMER_KEY") if not use_mock else _env("AGORA_CUSTOMER_KEY", "mock"),
        agora_customer_secret=_env("AGORA_CUSTOMER_SECRET") if not use_mock else _env("AGORA_CUSTOMER_SECRET", "mock"),
        agora_channel_name=_env("AGORA_CHANNEL_NAME", "voice-to-cli"),
        agora_stt_language=_env("AGORA_STT_LANGUAGE", "en-US"),
        agora_publisher_uid=_env_int("AGORA_PUBLISHER_UID", 1001),
        agora_stt_bot_uid=_env("AGORA_STT_BOT_UID", "1002"),
        log_level=_env("LOG_LEVEL", "INFO"),
        use_mock_transcriber=use_mock,
        wake_phrase=_env("WAKE_PHRASE", "hey cli"),
        vad_aggressiveness=_env_int("VAD_AGGRESSIVENESS", 3),
        silence_duration_ms=_env_int("SILENCE_DURATION_MS", 1500),
        max_utterance_ms=_env_int("MAX_UTTERANCE_MS", 15000),
        confirmation_timeout_s=_env_int("CONFIRMATION_TIMEOUT_S", 5),
        target_window_name=_env("TARGET_WINDOW_NAME"),
        audio_device=_env("AUDIO_DEVICE") or None,
        use_local_wake_word=_env_bool("USE_LOCAL_WAKE_WORD", False),
        wake_word_model_path=_env("WAKE_WORD_MODEL_PATH"),
        wake_word_threshold=_env_float("WAKE_WORD_THRESHOLD", 0.5),
        require_confirmation=_env_bool("REQUIRE_CONFIRMATION", False),
        continue_recording=_env_bool("CONTINUE_RECORDING", False),
        continue_timeout_s=_env_int("CONTINUE_TIMEOUT_S", 10),
        ptt_key=_env("PTT_KEY"),
        smallest_api_key=_env("SMALLEST_API_KEY"),
        noise_reduction=_env_bool("NOISE_REDUCTION", False),
        show_overlay=_env_bool("SHOW_OVERLAY", False),
    )
