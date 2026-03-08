from __future__ import annotations

import io
import logging
import threading
import time
import wave
from typing import Callable, Protocol

import httpx

from voice_to_cli.agora_stt import AgoraChannelManager

logger = logging.getLogger(__name__)

CHUNK_DURATION_MS = 20
SILENCE_PAD_MS = 200
PACING_SLEEP_S = 0.015
SMALLEST_API_URL = "https://waves-api.smallest.ai/api/v1/pulse/get_text"


class Transcriber(Protocol):
    def transcribe(self, audio_wav_bytes: bytes) -> str: ...


class AgoraTranscriber:
    def __init__(self, channel_manager: AgoraChannelManager) -> None:
        self._channel_manager = channel_manager

    def transcribe(self, audio_wav_bytes: bytes) -> str:
        try:
            t_start = time.monotonic()

            pcm_data, sample_rate, num_channels = self._decode_wav(audio_wav_bytes)
            duration_ms = len(pcm_data) / (sample_rate * 2 * num_channels) * 1000

            # Check audio energy to verify mic is capturing real audio
            import numpy as np
            samples = np.frombuffer(pcm_data, dtype=np.int16)
            rms = np.sqrt(np.mean(samples.astype(np.float64) ** 2))
            peak = np.max(np.abs(samples))
            logger.info(
                "Transcribing: %d bytes PCM, %.0fms, %dHz, %dch | RMS=%.0f, peak=%d",
                len(pcm_data), duration_ms, sample_rate, num_channels, rms, peak,
            )
            self._channel_manager.clear_transcription()

            chunk_samples = int(sample_rate * CHUNK_DURATION_MS / 1000)
            chunk_bytes = chunk_samples * 2 * num_channels
            offset = 0
            chunks_sent = 0

            t_push_start = time.monotonic()
            while offset < len(pcm_data):
                end = min(offset + chunk_bytes, len(pcm_data))
                self._channel_manager.push_audio(
                    pcm_data[offset:end], sample_rate, num_channels
                )
                offset = end
                chunks_sent += 1
                time.sleep(PACING_SLEEP_S)

            # Pad with silence to trigger end-of-speech
            silence_samples = int(sample_rate * SILENCE_PAD_MS / 1000)
            silence = b"\x00" * (silence_samples * 2 * num_channels)
            self._channel_manager.push_audio(silence, sample_rate, num_channels)
            t_push_end = time.monotonic()
            logger.info(
                "Pushed %d chunks in %.1fs, waiting for STT result...",
                chunks_sent, t_push_end - t_push_start,
            )

            t_wait_start = time.monotonic()
            text = self._channel_manager.wait_for_transcription(timeout=10.0)
            t_wait_end = time.monotonic()
            logger.info(
                "Transcription: '%s' | push=%.1fs, wait=%.1fs, total=%.1fs",
                text, t_push_end - t_push_start, t_wait_end - t_wait_start, t_wait_end - t_start,
            )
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


class SmallestAITranscriber:
    def __init__(self, api_key: str) -> None:
        self._api_key = api_key

    def transcribe(self, audio_wav_bytes: bytes) -> str:
        if not audio_wav_bytes:
            return ""

        headers = {
            "Authorization": f"Bearer {self._api_key}",
            "Content-Type": "audio/wav",
        }
        params = {"language": "en"}

        logger.info("[smallest] Sending %d bytes to Smallest AI", len(audio_wav_bytes))
        t_start = time.monotonic()

        try:
            response = httpx.post(
                SMALLEST_API_URL,
                headers=headers,
                params=params,
                content=audio_wav_bytes,
                timeout=30.0,
            )
            response.raise_for_status()
        except httpx.HTTPStatusError as exc:
            logger.error(
                "[smallest] API error %s: %s",
                exc.response.status_code,
                exc.response.text[:200],
            )
            return ""
        except httpx.RequestError as exc:
            logger.error("[smallest] Request failed: %s", exc)
            return ""

        result = response.json()
        transcript = result.get("transcription", "").strip()
        elapsed = time.monotonic() - t_start
        logger.info("[smallest] Result: %r (%.1fs)", transcript, elapsed)
        return transcript


class DualTranscriber:
    """Runs SmallestAI (fast) and Agora (background) in parallel.

    SmallestAI result is returned immediately. When Agora finishes later,
    the on_agora_result callback delivers its result separately.
    """

    def __init__(self, agora: AgoraTranscriber, smallest: SmallestAITranscriber) -> None:
        self._agora = agora
        self._smallest = smallest
        self._on_agora_result: Callable[[str], None] | None = None
        self._agora_lock = threading.Lock()

    def set_on_agora_result(self, callback: Callable[[str], None]) -> None:
        self._on_agora_result = callback

    def transcribe(self, audio_wav_bytes: bytes) -> str:
        # Start Agora in background — don't block on it
        thread = threading.Thread(
            target=self._agora_background, args=(audio_wav_bytes,), daemon=True,
        )
        thread.start()
        logger.info("[dual] Agora transcription started in background thread")

        # Run SmallestAI synchronously (typically fast)
        smallest_result = self._smallest.transcribe(audio_wav_bytes)
        logger.info("[dual] SmallestAI returned: %r — delivering immediately", smallest_result)

        return smallest_result

    def _agora_background(self, audio_wav_bytes: bytes) -> None:
        if not self._agora_lock.acquire(blocking=False):
            logger.warning("[dual] Agora already processing, skipping this utterance")
            return

        try:
            agora_result = self._agora.transcribe(audio_wav_bytes)

            if agora_result:
                logger.info("[dual] Agora background returned: %r", agora_result)
                if self._on_agora_result:
                    logger.info("[dual] Delivering Agora result via late callback")
                    self._on_agora_result(agora_result)
                else:
                    logger.warning("[dual] Agora returned %r but no callback registered", agora_result)
            else:
                logger.info("[dual] Agora background returned empty — no late delivery")
        finally:
            self._agora_lock.release()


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
