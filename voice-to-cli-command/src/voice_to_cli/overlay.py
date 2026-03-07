from __future__ import annotations

import logging
import threading
import tkinter as tk

logger = logging.getLogger(__name__)

OVERLAY_SIZE = 120
MIC_ICON = "\U0001F3A4"


class ListeningOverlay:
    def __init__(self, enabled: bool = False) -> None:
        self._enabled = enabled
        self._root: tk.Tk | None = None
        self._visible = False
        self._thread: threading.Thread | None = None

    def show(self) -> None:
        if not self._enabled:
            return
        if self._thread is None:
            self._thread = threading.Thread(target=self._run_tk, daemon=True)
            self._thread.start()
        elif self._root:
            self._root.after(0, self._make_visible)

    def hide(self) -> None:
        if self._root:
            self._root.after(0, self._make_hidden)

    def _run_tk(self) -> None:
        try:
            self._root = tk.Tk()
            self._root.overrideredirect(True)
            self._root.attributes("-topmost", True)

            try:
                self._root.attributes("-alpha", 0.85)
            except tk.TclError:
                pass

            screen_w = self._root.winfo_screenwidth()
            x = screen_w - OVERLAY_SIZE - 20
            y = 20
            self._root.geometry(f"{OVERLAY_SIZE}x{OVERLAY_SIZE}+{x}+{y}")
            self._root.configure(bg="#1a1a2e")

            label = tk.Label(
                self._root,
                text=MIC_ICON,
                font=("Arial", 48),
                bg="#1a1a2e",
                fg="#e94560",
            )
            label.pack(expand=True)

            status = tk.Label(
                self._root,
                text="Listening...",
                font=("Arial", 10),
                bg="#1a1a2e",
                fg="#ffffff",
            )
            status.pack()

            self._visible = True
            self._root.mainloop()
        except Exception:
            logger.exception("Overlay failed to start")

    def _make_visible(self) -> None:
        if self._root:
            self._root.deiconify()
            self._visible = True

    def _make_hidden(self) -> None:
        if self._root:
            self._root.withdraw()
            self._visible = False
