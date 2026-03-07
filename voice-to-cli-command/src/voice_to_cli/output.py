from __future__ import annotations

import logging
import time

from pynput.keyboard import Controller, Key

logger = logging.getLogger(__name__)

_keyboard = Controller()


class OutputDelivery:
    def execute(self, command: str) -> None:
        logger.info("Typing command: '%s'", command)
        time.sleep(0.1)
        _keyboard.type(command)
        time.sleep(0.05)
        _keyboard.press(Key.enter)
        _keyboard.release(Key.enter)

    def deliver(self, command: str) -> None:
        try:
            from plyer import notification

            notification.notify(
                title="Voice CLI",
                message=f"Command: {command}",
                timeout=3,
            )
        except Exception:
            logger.debug("Desktop notification unavailable")
        self.execute(command)
