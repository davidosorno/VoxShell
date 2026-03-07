from __future__ import annotations

import logging
import platform
import subprocess
from typing import Protocol

logger = logging.getLogger(__name__)


class WindowManager(Protocol):
    def focus(self, window_name: str) -> bool: ...


class LinuxWindowManager:
    def focus(self, window_name: str) -> bool:
        try:
            result = subprocess.run(
                ["xdotool", "search", "--name", window_name],
                capture_output=True,
                text=True,
                timeout=5,
            )
            window_ids = result.stdout.strip().split("\n")
            if window_ids and window_ids[0]:
                subprocess.run(
                    ["xdotool", "windowactivate", window_ids[0]],
                    capture_output=True,
                    timeout=5,
                )
                logger.debug("Focused window: %s (id=%s)", window_name, window_ids[0])
                return True
        except FileNotFoundError:
            logger.error("xdotool not installed. Install with: sudo apt install xdotool")
        except Exception:
            logger.exception("Failed to focus window")
        return False


class MacOSWindowManager:
    def focus(self, window_name: str) -> bool:
        try:
            from Quartz import (
                CGWindowListCopyWindowInfo,
                kCGNullWindowID,
                kCGWindowListOptionOnScreenOnly,
            )
            from Cocoa import NSRunningApplication, NSApplicationActivateIgnoringOtherApps

            windows = CGWindowListCopyWindowInfo(
                kCGWindowListOptionOnScreenOnly, kCGNullWindowID
            )
            for win in windows:
                name = win.get("kCGWindowOwnerName", "")
                if window_name.lower() in name.lower():
                    pid = win.get("kCGWindowOwnerPID", 0)
                    app = NSRunningApplication.runningApplicationWithProcessIdentifier_(pid)
                    if app:
                        app.activateWithOptions_(NSApplicationActivateIgnoringOtherApps)
                        logger.debug("Focused macOS window: %s", name)
                        return True
        except ImportError:
            logger.error("pyobjc not installed for macOS window management")
        except Exception:
            logger.exception("Failed to focus macOS window")
        return False


class WindowsWindowManager:
    def focus(self, window_name: str) -> bool:
        try:
            import ctypes

            user32 = ctypes.windll.user32  # type: ignore[attr-defined]
            hwnd = user32.FindWindowW(None, window_name)
            if hwnd:
                user32.SetForegroundWindow(hwnd)
                logger.debug("Focused Windows window: %s", window_name)
                return True
        except Exception:
            logger.exception("Failed to focus Windows window")
        return False


class NoOpWindowManager:
    def focus(self, window_name: str) -> bool:
        return True


def create_window_manager() -> WindowManager:
    system = platform.system()
    if system == "Linux":
        return LinuxWindowManager()
    if system == "Darwin":
        return MacOSWindowManager()
    if system == "Windows":
        return WindowsWindowManager()
    logger.warning("Unsupported platform '%s', window management disabled", system)
    return NoOpWindowManager()
