from __future__ import annotations

import logging
from typing import Callable

from pynput import keyboard

logger = logging.getLogger(__name__)


def _normalize_combo(raw: str) -> str:
    """Convert 'alt+f12' to '<alt>+<f12>' for pynput HotKey.parse()."""
    parts = [f"<{p.strip()}>" if not p.strip().startswith("<") else p.strip() for p in raw.split("+")]
    return "+".join(parts)


class PushToTalkTrigger:
    """Toggle-mode push-to-talk: press once to open mic, press again to close."""

    def __init__(
        self,
        key_combo: str,
        on_activate: Callable[[], None],
        on_deactivate: Callable[[], None] | None = None,
    ) -> None:
        self._on_activate = on_activate
        self._on_deactivate = on_deactivate
        normalized = _normalize_combo(key_combo)
        self._hotkey = keyboard.HotKey(
            keyboard.HotKey.parse(normalized), self._on_trigger
        )
        self._is_active = False
        self._listener: keyboard.Listener | None = None
        logger.info("Push-to-talk configured: %s (toggle mode)", key_combo)

    def start(self) -> None:
        self._listener = keyboard.Listener(
            on_press=self._on_press,
            on_release=self._on_release,
        )
        self._listener.daemon = True
        self._listener.start()
        logger.info("Push-to-talk listener started")

    def stop(self) -> None:
        if self._listener:
            self._listener.stop()

    def _on_trigger(self) -> None:
        if self._is_active:
            self._is_active = False
            logger.info("PTT toggled OFF — mic closed")
            if self._on_deactivate:
                self._on_deactivate()
        else:
            self._is_active = True
            logger.info("PTT toggled ON — mic open")
            self._on_activate()

    def _on_press(self, key: keyboard.Key | keyboard.KeyCode) -> None:
        if self._listener:
            self._hotkey.press(self._listener.canonical(key))

    def _on_release(self, key: keyboard.Key | keyboard.KeyCode) -> None:
        if self._listener:
            self._hotkey.release(self._listener.canonical(key))
