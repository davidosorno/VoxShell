from __future__ import annotations

import logging
import sys

from voice_to_cli.agora_stt import AgoraChannelManager
from voice_to_cli.always_on_recorder import AlwaysOnRecorder
from voice_to_cli.config import load_config
from voice_to_cli.hotkey import PushToTalkTrigger
from voice_to_cli.logger import setup_logging
from voice_to_cli.output import OutputDelivery
from voice_to_cli.overlay import ListeningOverlay
from voice_to_cli.pipeline import VoiceCommandPipeline
from voice_to_cli.transcriber import AgoraTranscriber, DualTranscriber, MockTranscriber, SmallestAITranscriber
from voice_to_cli.window import create_window_manager

logger = logging.getLogger(__name__)


def main() -> None:
    config = load_config()
    setup_logging(config.log_level)

    logger.info("Voice-to-CLI starting")
    logger.info("Wake phrase: '%s'", config.wake_phrase)
    logger.info("Mock transcriber: %s", config.use_mock_transcriber)

    # Optional local wake word detector
    wake_word_detector = None
    if config.use_local_wake_word:
        try:
            from voice_to_cli.wake_word import WakeWordDetector

            wake_word_detector = WakeWordDetector(
                model_path=config.wake_word_model_path,
                threshold=config.wake_word_threshold,
            )
        except ImportError:
            logger.error("Local wake word dependencies not installed")
            sys.exit(1)

    # Overlay
    overlay = ListeningOverlay(enabled=config.show_overlay)

    # Audio recorder
    recorder = AlwaysOnRecorder(
        sample_rate=config.sample_rate,
        channels=config.channels,
        vad_aggressiveness=config.vad_aggressiveness,
        silence_duration_ms=config.silence_duration_ms,
        max_utterance_ms=config.max_utterance_ms,
        device=config.audio_device,
        wake_word_detector=wake_word_detector,
        noise_reduction=config.noise_reduction,
        on_wake=overlay.show,
    )

    # Transcriber (Agora or mock)
    channel_manager: AgoraChannelManager | None = None
    if config.use_mock_transcriber:
        transcriber: AgoraTranscriber | MockTranscriber | DualTranscriber | SmallestAITranscriber = MockTranscriber()
    else:
        channel_manager = AgoraChannelManager(
            app_id=config.agora_app_id,
            app_certificate=config.agora_app_certificate,
            customer_key=config.agora_customer_key,
            customer_secret=config.agora_customer_secret,
            channel_name=config.agora_channel_name,
            publisher_uid=config.agora_publisher_uid,
            stt_bot_uid=config.agora_stt_bot_uid,
            language=config.agora_stt_language,
            sample_rate=config.sample_rate,
            channels=config.channels,
        )
        channel_manager.start()
        agora_transcriber = AgoraTranscriber(channel_manager)

        if config.smallest_api_key:
            smallest_transcriber = SmallestAITranscriber(config.smallest_api_key)
            transcriber = DualTranscriber(agora_transcriber, smallest_transcriber)
            logger.info("Using DUAL transcriber (Agora + SmallestAI)")
        else:
            transcriber = agora_transcriber
            logger.info("Using Agora-only transcriber (set SMALLEST_API_KEY for dual mode)")

    # Window manager
    window_manager = create_window_manager() if config.target_window_name else None

    # Output
    output = OutputDelivery()

    # Pipeline
    pipeline = VoiceCommandPipeline(
        recorder=recorder,
        transcriber=transcriber,
        output=output,
        wake_phrase=config.wake_phrase,
        window_manager=window_manager,
        target_window_name=config.target_window_name,
        require_confirmation=config.require_confirmation,
        confirmation_timeout_s=config.confirmation_timeout_s,
        continue_recording=config.continue_recording,
        continue_timeout_s=config.continue_timeout_s,
        use_local_wake_word=config.use_local_wake_word,
        on_utterance_captured=overlay.hide,
    )

    # Wire Agora late-result callback for dual transcriber
    if isinstance(transcriber, DualTranscriber):
        transcriber.set_on_agora_result(pipeline.execute_late_result)
        logger.info("Dual transcriber: Agora late results will be delivered via pipeline callback")

    # Start recording
    recorder.start()

    # Optional push-to-talk
    ptt: PushToTalkTrigger | None = None
    if config.ptt_key:
        ptt = PushToTalkTrigger(
            key_combo=config.ptt_key,
            on_activate=recorder.force_wake,
            on_deactivate=recorder.force_end_utterance,
        )
        ptt.start()

    try:
        logger.info("Pipeline running. Speak '%s' followed by a command.", config.wake_phrase)
        pipeline.run()
    except KeyboardInterrupt:
        logger.info("Shutting down...")
    finally:
        recorder.stop()
        if ptt:
            ptt.stop()
        if channel_manager:
            channel_manager.stop()
        overlay.hide()
        logger.info("Voice-to-CLI stopped")


if __name__ == "__main__":
    main()
