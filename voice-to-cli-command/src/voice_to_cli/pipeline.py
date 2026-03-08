from __future__ import annotations

import logging
import re
import time
from enum import Enum, auto
from typing import Callable

from voice_to_cli.always_on_recorder import UtteranceSource
from voice_to_cli.output import OutputDelivery
from voice_to_cli.transcriber import Transcriber
from voice_to_cli.window import WindowManager

logger = logging.getLogger(__name__)


class PipelineState(Enum):
    LISTENING = auto()
    AWAITING_CONFIRMATION = auto()


def _normalize(text: str) -> str:
    return re.sub(r"[^a-z0-9\s]", "", text.lower()).strip()


def _extract_command_after_wake_word(transcript: str, wake_phrase: str) -> str | None:
    normalized = _normalize(transcript)
    wake_normalized = _normalize(wake_phrase)
    if not normalized.startswith(wake_normalized):
        return None
    command = normalized[len(wake_normalized) :].strip()
    # Preserve original casing by finding the offset in the original transcript
    original_lower = transcript.lower()
    wake_lower = wake_phrase.lower()
    idx = original_lower.find(wake_lower)
    if idx >= 0:
        start = idx + len(wake_lower)
        command = transcript[start:].strip()
    return command if command else None


_YES_PATTERNS = re.compile(r"^(yes|yeah|yep|yup|sure|confirm|do it|go ahead|ok|okay)$", re.IGNORECASE)
_NO_PATTERNS = re.compile(r"^(no|nope|nah|cancel|stop|never mind|nevermind)$", re.IGNORECASE)


class VoiceCommandPipeline:
    def __init__(
        self,
        recorder: UtteranceSource,
        transcriber: Transcriber,
        output: OutputDelivery,
        wake_phrase: str,
        window_manager: WindowManager | None = None,
        target_window_name: str = "",
        require_confirmation: bool = False,
        confirmation_timeout_s: int = 5,
        continue_recording: bool = False,
        continue_timeout_s: int = 10,
        use_local_wake_word: bool = False,
        on_utterance_captured: Callable[[], None] | None = None,
    ) -> None:
        self._recorder = recorder
        self._transcriber = transcriber
        self._output = output
        self._wake_phrase = wake_phrase
        self._window_manager = window_manager
        self._target_window_name = target_window_name
        self._require_confirmation = require_confirmation
        self._confirmation_timeout_s = confirmation_timeout_s
        self._continue_recording = continue_recording
        self._continue_timeout_s = continue_timeout_s
        self._use_local_wake_word = use_local_wake_word
        self._on_utterance_captured = on_utterance_captured

        self._state = PipelineState.LISTENING
        self._pending_command: str | None = None
        self._continue_deadline: float = 0.0

    def run(self) -> None:
        logger.info("Pipeline started (wake_phrase='%s')", self._wake_phrase)

        while True:
            if self._state == PipelineState.LISTENING:
                self._handle_listening()
            elif self._state == PipelineState.AWAITING_CONFIRMATION:
                self._handle_confirmation()

    def _handle_listening(self) -> None:
        # Check continue mode — skip wake word if within timeout
        in_continue = (
            self._continue_recording
            and self._continue_deadline > 0
            and time.monotonic() < self._continue_deadline
        )

        if in_continue:
            logger.debug("Continue mode active, listening without wake word")
            self._recorder.force_wake()

        utterance = self._recorder.get_utterance()
        if utterance is None:
            return

        if self._on_utterance_captured:
            self._on_utterance_captured()

        transcript = self._transcriber.transcribe(utterance)
        if not transcript:
            logger.debug("Empty transcription, continuing")
            return

        logger.info("Heard: '%s'", transcript)

        if in_continue:
            # In continue mode, treat entire transcript as command
            self._process_command(transcript.strip())
            return

        if self._use_local_wake_word:
            # Local wake word already handled by recorder; treat full transcript as command
            self._process_command(transcript.strip())
            self._recorder.reset_wake_gate()
            return

        if self._recorder.was_ptt_triggered:
            # PTT mode — treat full transcript as command, no wake phrase needed
            self._process_command(transcript.strip())
            self._recorder.reset_wake_gate()
            return

        # Cloud wake word detection
        command = _extract_command_after_wake_word(transcript, self._wake_phrase)
        if command:
            self._process_command(command)
        else:
            logger.debug("No wake phrase detected in transcript")

    def _process_command(self, command: str) -> None:
        logger.info("Command detected: '%s'", command)

        if self._require_confirmation:
            self._pending_command = command
            self._state = PipelineState.AWAITING_CONFIRMATION
            self._output.deliver(command)
            logger.info("Awaiting confirmation for: '%s'", command)
            self._recorder.listen_for_confirmation()
        else:
            self._execute_command(command)

    def _handle_confirmation(self) -> None:
        utterance = self._recorder.get_utterance()
        if utterance is None:
            # Check for timeout
            return

        transcript = self._transcriber.transcribe(utterance)
        if not transcript:
            return

        normalized = _normalize(transcript)
        logger.info("Confirmation response: '%s'", transcript)

        if _YES_PATTERNS.match(normalized):
            if self._pending_command:
                self._execute_command(self._pending_command)
        elif _NO_PATTERNS.match(normalized):
            logger.info("Command cancelled")
        else:
            logger.info("Unrecognized confirmation response: '%s'", transcript)

        self._pending_command = None
        self._state = PipelineState.LISTENING
        self._recorder.reset_wake_gate()

    def execute_late_result(self, command: str) -> None:
        """Execute a command from a late-arriving transcription (e.g., Agora background)."""
        logger.info("[late] Received late transcription result: '%s'", command)
        self._execute_command(command)

    def _execute_command(self, command: str) -> None:
        if self._target_window_name and self._window_manager:
            if self._window_manager.focus_type_restore(self._target_window_name, command):
                logger.info("Command typed into '%s': '%s'", self._target_window_name, command)
            else:
                logger.warning("Could not focus target window '%s', typing to current", self._target_window_name)
                self._output.execute(command)
        else:
            self._output.execute(command)
        logger.info("Command executed: '%s'", command)

        if self._continue_recording:
            self._continue_deadline = time.monotonic() + self._continue_timeout_s
            logger.debug(
                "Continue mode: listening for %ds without wake word",
                self._continue_timeout_s,
            )

        self._recorder.reset_wake_gate()
