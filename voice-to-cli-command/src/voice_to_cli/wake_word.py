from __future__ import annotations

import logging

import numpy as np

logger = logging.getLogger(__name__)


class WakeWordDetector:
    """Local wake word detection using openWakeWord (ONNX)."""

    def __init__(self, model_path: str, threshold: float = 0.5) -> None:
        try:
            from openwakeword.model import Model

            self._model = Model(
                wakeword_models=[model_path] if model_path else [],
                inference_framework="onnx",
            )
            self._threshold = threshold
            logger.info(
                "Local wake word model loaded (threshold=%.2f)", threshold
            )
        except ImportError:
            logger.error(
                "openwakeword not installed. Install with: pip install openwakeword"
            )
            raise

    def detect(self, frame: bytes) -> bool:
        audio = np.frombuffer(frame, dtype=np.int16)
        prediction = self._model.predict(audio)

        for model_name, score in prediction.items():
            if score >= self._threshold:
                logger.debug(
                    "Wake word detected: %s (score=%.3f)", model_name, score
                )
                return True
        return False
