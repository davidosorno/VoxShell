from __future__ import annotations

import io
import logging
import struct
import threading
import wave
from collections import deque
from typing import Callable, Protocol

import numpy as np
import sounddevice as sd
import webrtcvad

logger = logging.getLogger(__name__)

FRAME_DURATION_MS = 30
PRE_ROLL_FRAMES = 10


class UtteranceSource(Protocol):
    def start(self) -> None: ...
    def stop(self) -> None: ...
    def get_utterance(self) -> bytes | None: ...
    def reset_wake_gate(self) -> None: ...
    def listen_for_confirmation(self) -> None: ...
    def force_wake(self) -> None: ...
    def force_end_utterance(self) -> None: ...


class AlwaysOnRecorder:
    def __init__(
        self,
        sample_rate: int = 16000,
        channels: int = 1,
        vad_aggressiveness: int = 2,
        silence_duration_ms: int = 800,
        max_utterance_ms: int = 15000,
        device: str | int | None = None,
        wake_word_detector: object | None = None,
        noise_reduction: bool = False,
        on_wake: Callable[[], None] | None = None,
    ) -> None:
        self._sample_rate = sample_rate
        self._channels = channels
        self._vad = webrtcvad.Vad(vad_aggressiveness)
        self._silence_duration_ms = silence_duration_ms
        self._max_utterance_ms = max_utterance_ms
        self._device = device
        self._wake_word_detector = wake_word_detector
        self._noise_reduction = noise_reduction
        self._on_wake = on_wake

        self._frame_size = int(sample_rate * FRAME_DURATION_MS / 1000)
        self._frame_bytes = self._frame_size * 2  # 16-bit mono
        self._silence_frames_needed = silence_duration_ms // FRAME_DURATION_MS
        self._max_frames = max_utterance_ms // FRAME_DURATION_MS

        self._frame_queue: deque[bytes] = deque(maxlen=5000)
        self._pre_roll: deque[bytes] = deque(maxlen=PRE_ROLL_FRAMES)
        self._utterance_queue: deque[bytes] = deque(maxlen=5)

        self._wake_gate_open = False
        self._ptt_triggered = False
        self._confirmation_mode = False
        self._force_end = False
        self._running = False
        self._stream: sd.RawInputStream | None = None
        self._processor_thread: threading.Thread | None = None
        self._utterance_ready = threading.Event()
        self._lock = threading.Lock()

    def start(self) -> None:
        self._running = True
        self._stream = sd.RawInputStream(
            samplerate=self._sample_rate,
            channels=self._channels,
            dtype="int16",
            blocksize=self._frame_size,
            device=self._device,
            callback=self._audio_callback,
        )
        self._processor_thread = threading.Thread(
            target=self._process_frames, daemon=True
        )
        self._processor_thread.start()
        self._stream.start()
        logger.info("Audio capture started (device=%s)", self._device or "default")

    def stop(self) -> None:
        self._running = False
        if self._stream:
            self._stream.stop()
            self._stream.close()
        self._utterance_ready.set()
        logger.info("Audio capture stopped")

    def get_utterance(self) -> bytes | None:
        while self._running:
            self._utterance_ready.wait(timeout=0.5)
            self._utterance_ready.clear()
            if self._utterance_queue:
                return self._utterance_queue.popleft()
        return None

    def reset_wake_gate(self) -> None:
        with self._lock:
            if self._ptt_triggered:
                # PTT toggle mode: keep gate open for next utterance
                self._confirmation_mode = False
                logger.debug("Wake gate kept open (PTT toggle active)")
                return
            self._wake_gate_open = False
            self._ptt_triggered = False
            self._confirmation_mode = False
        logger.debug("Wake gate reset")

    def listen_for_confirmation(self) -> None:
        with self._lock:
            self._confirmation_mode = True
            self._wake_gate_open = True
        logger.debug("Listening for confirmation")

    def force_wake(self) -> None:
        with self._lock:
            self._wake_gate_open = True
            self._ptt_triggered = True
        # Don't show overlay here — show it when speech is actually detected
        logger.info("Wake gate forced open (PTT toggle ON)")

    @property
    def was_ptt_triggered(self) -> bool:
        with self._lock:
            return self._ptt_triggered

    def force_end_utterance(self) -> None:
        with self._lock:
            self._force_end = True
            self._wake_gate_open = False
            self._ptt_triggered = False
        logger.info("PTT toggle OFF — force end utterance, gate closed")

    def _audio_callback(
        self, indata: bytes, frames: int, time_info: object, status: sd.CallbackFlags
    ) -> None:
        if status:
            logger.warning("Audio callback status: %s", status)
        self._frame_queue.append(bytes(indata))

    def _process_frames(self) -> None:
        utterance_frames: list[bytes] = []
        silence_count = 0
        in_utterance = False

        while self._running:
            if not self._frame_queue:
                threading.Event().wait(0.005)
                continue

            try:
                frame = self._frame_queue.popleft()
            except IndexError:
                continue

            is_speech = self._vad.is_speech(frame, self._sample_rate)

            with self._lock:
                gate_open = self._wake_gate_open
                confirmation = self._confirmation_mode

            if not in_utterance:
                self._pre_roll.append(frame)
                if is_speech and (gate_open or confirmation or self._check_wake_word(frame)):
                    in_utterance = True
                    silence_count = 0
                    utterance_frames = list(self._pre_roll)
                    utterance_frames.append(frame)
                    logger.debug("Utterance started")
                    if self._on_wake:
                        self._on_wake()
            else:
                utterance_frames.append(frame)
                if not is_speech:
                    silence_count += 1
                else:
                    silence_count = 0

                with self._lock:
                    force_end = self._force_end

                # End utterance on silence, max length, or forced end
                if force_end or silence_count >= self._silence_frames_needed or len(utterance_frames) >= self._max_frames:
                    reason = "forced" if force_end else ("silence" if silence_count >= self._silence_frames_needed else "max_length")
                    with self._lock:
                        self._force_end = False
                    logger.debug("Utterance ended (%s, %d frames)", reason, len(utterance_frames))
                    # Check minimum energy — discard noise-only captures
                    pcm = b"".join(utterance_frames)
                    samples = np.frombuffer(pcm, dtype=np.int16)
                    rms = np.sqrt(np.mean(samples.astype(np.float64) ** 2))
                    if rms < 100:
                        logger.debug("Utterance discarded (RMS=%.0f too low, likely noise)", rms)
                    else:
                        wav_bytes = self._frames_to_wav(utterance_frames)
                        self._utterance_queue.append(wav_bytes)
                        self._utterance_ready.set()
                    utterance_frames = []
                    silence_count = 0
                    in_utterance = False

    def _check_wake_word(self, frame: bytes) -> bool:
        if self._wake_word_detector is None:
            return False
        # Local wake word detection delegates to the detector
        try:
            result = self._wake_word_detector.detect(frame)  # type: ignore[union-attr]
            if result:
                with self._lock:
                    self._wake_gate_open = True
                if self._on_wake:
                    self._on_wake()
            return result
        except Exception:
            logger.exception("Wake word detection error")
            return False

    def _frames_to_wav(self, frames: list[bytes]) -> bytes:
        pcm_data = b"".join(frames)

        if self._noise_reduction:
            pcm_data = self._apply_noise_reduction(pcm_data)

        buf = io.BytesIO()
        with wave.open(buf, "wb") as wf:
            wf.setnchannels(self._channels)
            wf.setsampwidth(2)
            wf.setframerate(self._sample_rate)
            wf.writeframes(pcm_data)
        return buf.getvalue()

    def _apply_noise_reduction(self, pcm_data: bytes) -> bytes:
        try:
            import noisereduce as nr

            samples = np.frombuffer(pcm_data, dtype=np.int16).astype(np.float32)
            reduced = nr.reduce_noise(y=samples, sr=self._sample_rate, stationary=True)
            return reduced.astype(np.int16).tobytes()
        except Exception:
            logger.exception("Noise reduction failed, using original audio")
            return pcm_data
