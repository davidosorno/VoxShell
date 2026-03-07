from __future__ import annotations

import io
import logging
import time
import wave
from typing import Protocol

from voice_to_cli.agora_stt import AgoraChannelManager

logger = logging.getLogger(__name__)

CHUNK_DURATION_MS = 20
SILENCE_PAD_MS = 200
PACING_SLEEP_S = 0.015


class Transcriber(Protocol):
    def transcribe(self, audio_wav_bytes: bytes) -> str: ...


class AgoraTranscriber:
    def __init__(self, channel_manager: AgoraChannelManager) -> None:
        self._channel_manager = channel_manager

    def transcribe(self, audio_wav_bytes: bytes) -> str:
        try:
            pcm_data, sample_rate, num_channels = self._decode_wav(audio_wav_bytes)
            self._channel_manager.clear_transcription()

            chunk_samples = int(sample_rate * CHUNK_DURATION_MS / 1000)
            chunk_bytes = chunk_samples * 2 * num_channels
            offset = 0

            while offset < len(pcm_data):
                end = min(offset + chunk_bytes, len(pcm_data))
                self._channel_manager.push_audio(
                    pcm_data[offset:end], sample_rate, num_channels
                )
                offset = end
                time.sleep(PACING_SLEEP_S)

            # Pad with silence to trigger end-of-speech
            silence_samples = int(sample_rate * SILENCE_PAD_MS / 1000)
            silence = b"\x00" * (silence_samples * 2 * num_channels)
            self._channel_manager.push_audio(silence, sample_rate, num_channels)

            text = self._channel_manager.wait_for_transcription(timeout=10.0)
            logger.info("Transcription result: '%s'", text)
            return text.strip()
        except Exception:
            logger.exception("Transcription failed")
            return ""

    def _decode_wav(self, wav_bytes: bytes) -> tuple[bytes, int, int]:
        buf = io.BytesIO(wav_bytes)
        with wave.open(buf, "rb") as wf:
            sample_rate = wf.getframerate()
            num_channels = wf.getnchannels()
            pcm_data = wf.readframes(wf.getnframes())
        return pcm_data, sample_rate, num_channels


class MockTranscriber:
    _RESPONSES = [
        "hey cli list files",
        "hey cli show processes",
        "hey cli check disk space",
        "yes",
        "no",
    ]

    def __init__(self) -> None:
        self._index = 0

    def transcribe(self, audio_wav_bytes: bytes) -> str:
        response = self._RESPONSES[self._index % len(self._RESPONSES)]
        self._index += 1
        logger.info("Mock transcription: '%s'", response)
        return response
