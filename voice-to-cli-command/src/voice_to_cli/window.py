from __future__ import annotations

import logging
import sys
import time
from typing import Protocol

from pynput.keyboard import Controller, Key

logger = logging.getLogger(__name__)

FOCUS_DELAY_S = 0.3
PRE_ENTER_DELAY_S = 0.05
POST_TYPE_DELAY_S = 0.1


class WindowManager(Protocol):
    def focus_type_restore(self, window_title: str, command: str) -> bool: ...


class LinuxWindowManager:
    """X11 window manager using python-xlib (installed as pynput dependency)."""

    def __init__(self) -> None:
        from Xlib import X, display
        from Xlib.protocol import event

        self._display = display.Display()
        self._root = self._display.screen().root
        self._X = X
        self._event_module = event
        self._NET_ACTIVE_WINDOW = self._display.intern_atom("_NET_ACTIVE_WINDOW")
        self._NET_WM_NAME = self._display.intern_atom("_NET_WM_NAME")
        self._WM_NAME = self._display.intern_atom("WM_NAME")
        self._UTF8_STRING = self._display.intern_atom("UTF8_STRING")
        self._keyboard = Controller()

    def _get_active_window(self) -> int | None:
        prop = self._root.get_full_property(self._NET_ACTIVE_WINDOW, self._X.AnyPropertyType)
        if prop is None:
            return None
        window_id = prop.value[0]
        return window_id if window_id else None

    def _get_window_name(self, window: object) -> str:
        try:
            prop = window.get_full_property(self._NET_WM_NAME, self._UTF8_STRING)  # type: ignore[union-attr]
            if prop:
                return prop.value.decode("utf-8", errors="replace")
        except Exception:
            pass
        try:
            prop = window.get_full_property(self._WM_NAME, self._X.AnyPropertyType)  # type: ignore[union-attr]
            if prop:
                raw = prop.value
                return raw.decode("utf-8", errors="replace") if isinstance(raw, bytes) else str(raw)
        except Exception:
            pass
        return ""

    def _find_window_by_title(self, substring: str) -> int | None:
        target = substring.lower()
        return self._walk_tree(self._root, target)

    def _walk_tree(self, parent: object, target: str) -> int | None:
        try:
            children = parent.query_tree().children  # type: ignore[union-attr]
        except Exception:
            return None
        for child in children:
            name = self._get_window_name(child)
            if name and target in name.lower():
                return child.id  # type: ignore[union-attr]
            found = self._walk_tree(child, target)
            if found is not None:
                return found
        return None

    def _activate_window(self, window_id: int) -> None:
        from Xlib import X

        window = self._display.create_resource_object("window", window_id)
        mask = X.SubstructureRedirectMask | X.SubstructureNotifyMask
        cm = self._event_module.ClientMessage(
            window=window,
            client_type=self._NET_ACTIVE_WINDOW,
            data=(32, [2, X.CurrentTime, 0, 0, 0]),
        )
        self._root.send_event(cm, event_mask=mask)
        self._display.flush()

    def focus_type_restore(self, window_title: str, command: str) -> bool:
        original_wid = self._get_active_window()
        target_wid = self._find_window_by_title(window_title)

        if target_wid is None:
            logger.warning("Target window %r not found, skipping execution", window_title)
            return False

        self._activate_window(target_wid)
        time.sleep(FOCUS_DELAY_S)

        self._keyboard.type(command)
        time.sleep(PRE_ENTER_DELAY_S)
        self._keyboard.press(Key.enter)
        self._keyboard.release(Key.enter)

        time.sleep(POST_TYPE_DELAY_S)

        if original_wid is not None:
            self._activate_window(original_wid)

        logger.info("Typed %r into window %r", command, window_title)
        return True


class DarwinWindowManager:
    """macOS window manager using pyobjc (Cocoa + Quartz)."""

    def __init__(self) -> None:
        from AppKit import NSRunningApplication, NSWorkspace
        from Quartz import (
            CGWindowListCopyWindowInfo,
            kCGNullWindowID,
            kCGWindowListOptionOnScreenOnly,
            kCGWindowName,
            kCGWindowOwnerPID,
        )

        self._NSRunningApplication = NSRunningApplication
        self._NSWorkspace = NSWorkspace
        self._CGWindowListCopyWindowInfo = CGWindowListCopyWindowInfo
        self._kCGNullWindowID = kCGNullWindowID
        self._kCGWindowListOptionOnScreenOnly = kCGWindowListOptionOnScreenOnly
        self._kCGWindowName = kCGWindowName
        self._kCGWindowOwnerPID = kCGWindowOwnerPID
        self._keyboard = Controller()

    def _find_app_by_window_title(self, substring: str) -> object | None:
        target = substring.lower()
        window_list = self._CGWindowListCopyWindowInfo(
            self._kCGWindowListOptionOnScreenOnly, self._kCGNullWindowID
        )
        for win in window_list:
            name = win.get(self._kCGWindowName, "")
            if name and target in name.lower():
                pid = win.get(self._kCGWindowOwnerPID)
                if pid is not None:
                    app = self._NSRunningApplication.runningApplicationWithProcessIdentifier_(pid)
                    if app is not None:
                        return app
        return None

    def focus_type_restore(self, window_title: str, command: str) -> bool:
        workspace = self._NSWorkspace.sharedWorkspace()
        original_app = workspace.frontmostApplication()

        target_app = self._find_app_by_window_title(window_title)
        if target_app is None:
            logger.warning("Target window %r not found, skipping execution", window_title)
            return False

        target_app.activateWithOptions_(0)  # type: ignore[union-attr]
        time.sleep(FOCUS_DELAY_S)

        self._keyboard.type(command)
        time.sleep(PRE_ENTER_DELAY_S)
        self._keyboard.press(Key.enter)
        self._keyboard.release(Key.enter)

        time.sleep(POST_TYPE_DELAY_S)

        if original_app is not None:
            original_app.activateWithOptions_(0)

        logger.info("Typed %r into window %r", command, window_title)
        return True


class WindowsWindowManager:
    """Windows window manager using pywin32."""

    def __init__(self) -> None:
        import ctypes

        import win32con
        import win32gui

        self._win32gui = win32gui
        self._win32con = win32con
        self._ctypes = ctypes
        self._keyboard = Controller()

    def _find_window_by_title(self, substring: str) -> int | None:
        target = substring.lower()
        result: list[int] = []

        def callback(hwnd: int, _: object) -> bool:
            if self._win32gui.IsWindowVisible(hwnd):
                title = self._win32gui.GetWindowText(hwnd)
                if title and target in title.lower():
                    result.append(hwnd)
                    return False
            return True

        try:
            self._win32gui.EnumWindows(callback, None)
        except Exception:
            pass

        return result[0] if result else None

    def _force_focus(self, hwnd: int) -> None:
        self._keyboard.press(Key.alt)
        self._win32gui.SetForegroundWindow(hwnd)
        self._keyboard.release(Key.alt)

    def focus_type_restore(self, window_title: str, command: str) -> bool:
        original_hwnd = self._win32gui.GetForegroundWindow()
        target_hwnd = self._find_window_by_title(window_title)

        if target_hwnd is None:
            logger.warning("Target window %r not found, skipping execution", window_title)
            return False

        self._force_focus(target_hwnd)
        time.sleep(FOCUS_DELAY_S)

        self._keyboard.type(command)
        time.sleep(PRE_ENTER_DELAY_S)
        self._keyboard.press(Key.enter)
        self._keyboard.release(Key.enter)

        time.sleep(POST_TYPE_DELAY_S)

        if original_hwnd:
            self._force_focus(original_hwnd)

        logger.info("Typed %r into window %r", command, window_title)
        return True


def create_window_manager() -> WindowManager:
    if sys.platform.startswith("linux"):
        return LinuxWindowManager()
    if sys.platform == "darwin":
        return DarwinWindowManager()
    if sys.platform == "win32":
        return WindowsWindowManager()
    raise RuntimeError(f"Unsupported platform for window management: {sys.platform}")
