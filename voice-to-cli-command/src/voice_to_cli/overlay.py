from __future__ import annotations

import logging
import math
import threading
import tkinter as tk

logger = logging.getLogger(__name__)

OVERLAY_W = 200
OVERLAY_H = 160
BG = "#1a1a2e"
ACCENT = "#e94560"
RING_COLOR = "#e94560"
NUM_BARS = 5
BAR_W = 6
BAR_GAP = 8
ANIM_INTERVAL_MS = 60


class ListeningOverlay:
    def __init__(self, enabled: bool = False) -> None:
        self._enabled = enabled
        self._root: tk.Tk | None = None
        self._canvas: tk.Canvas | None = None
        self._bars: list[int] = []
        self._visible = False
        self._thread: threading.Thread | None = None
        self._anim_tick = 0
        self._anim_id: str | None = None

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
                self._root.attributes("-alpha", 0.9)
            except tk.TclError:
                pass

            screen_w = self._root.winfo_screenwidth()
            screen_h = self._root.winfo_screenheight()
            x = (screen_w - OVERLAY_W) // 2
            y = (screen_h - OVERLAY_H) // 2
            self._root.geometry(f"{OVERLAY_W}x{OVERLAY_H}+{x}+{y}")
            self._root.configure(bg=BG)

            # Mic icon
            mic_label = tk.Label(
                self._root, text="\U0001F3A4", font=("Arial", 40), bg=BG, fg=ACCENT,
            )
            mic_label.pack(pady=(16, 4))

            # Canvas for animated bars
            bar_area_w = NUM_BARS * BAR_W + (NUM_BARS - 1) * BAR_GAP
            self._canvas = tk.Canvas(
                self._root, width=bar_area_w, height=40, bg=BG, highlightthickness=0,
            )
            self._canvas.pack(pady=(0, 4))
            self._create_bars()

            # Status label
            tk.Label(
                self._root, text="Listening…", font=("Arial", 10), bg=BG, fg="#ffffff",
            ).pack()

            self._visible = True
            self._start_animation()
            self._root.mainloop()
        except Exception:
            logger.exception("Overlay failed to start")

    def _create_bars(self) -> None:
        if not self._canvas:
            return
        canvas_w = self._canvas.winfo_reqwidth()
        total_w = NUM_BARS * BAR_W + (NUM_BARS - 1) * BAR_GAP
        start_x = (canvas_w - total_w) / 2
        self._bars = []
        for i in range(NUM_BARS):
            x = start_x + i * (BAR_W + BAR_GAP)
            bar = self._canvas.create_rectangle(
                x, 16, x + BAR_W, 24, fill=ACCENT, outline="",
            )
            self._bars.append(bar)

    def _start_animation(self) -> None:
        self._animate()

    def _stop_animation(self) -> None:
        if self._anim_id and self._root:
            self._root.after_cancel(self._anim_id)
            self._anim_id = None

    def _animate(self) -> None:
        if not self._canvas or not self._visible:
            return
        canvas_h = 40
        mid_y = canvas_h / 2
        self._anim_tick += 1
        for i, bar in enumerate(self._bars):
            phase = self._anim_tick * 0.15 + i * 0.9
            height = 6 + 14 * abs(math.sin(phase))
            canvas_w = self._canvas.winfo_reqwidth()
            total_w = NUM_BARS * BAR_W + (NUM_BARS - 1) * BAR_GAP
            start_x = (canvas_w - total_w) / 2
            x = start_x + i * (BAR_W + BAR_GAP)
            self._canvas.coords(bar, x, mid_y - height, x + BAR_W, mid_y + height)
        self._anim_id = self._root.after(ANIM_INTERVAL_MS, self._animate) if self._root else None

    def _make_visible(self) -> None:
        if self._root:
            self._root.deiconify()
            self._visible = True
            self._start_animation()

    def _make_hidden(self) -> None:
        if self._root:
            self._stop_animation()
            self._root.withdraw()
            self._visible = False
