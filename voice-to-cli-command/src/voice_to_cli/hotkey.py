from __future__ import annotations

import logging
from typing import Callable

from pynput import keyboard

logger = logging.getLogger(__name__)


class PushToTalkTrigger:
    def __init__(self, key_combo: str, on_activate: Callable[[], None]) -> None:
        self._on_activate = on_activate
        self._hotkey = keyboard.HotKey(
            keyboard.HotKey.parse(key_combo), self._on_trigger
        )
        self._listener: keyboard.Listener | None = None
        logger.info("Push-to-talk configured: %s", key_combo)

    def start(self) -> None:
        self._listener = keyboard.Listener(
            on_press=self._for_canonical(self._hotkey.press),
            on_release=self._for_canonical(self._hotkey.release),
        )
        self._listener.daemon = True
        self._listener.start()
        logger.info("Push-to-talk listener started")

    def stop(self) -> None:
        if self._listener:
            self._listener.stop()

    def _on_trigger(self) -> None:
        logger.debug("Push-to-talk activated")
        self._on_activate()

    def _for_canonical(self, func: Callable[..., None]) -> Callable[..., None]:
        def wrapper(key: keyboard.Key | keyboard.KeyCode) -> None:
            if self._listener:
                func(self._listener.canonical(key))

        return wrapper
