from __future__ import annotations

import logging
import math
import threading
import tkinter as tk

logger = logging.getLogger(__name__)

OVERLAY_W = 180
OVERLAY_H = 180
BG = "#0f0f0f"
ACCENT = "#4fc3f7"
ACCENT_DIM = "#1a6e8a"
RING_COLOR = "#4fc3f7"
NUM_BARS = 5
BAR_W = 5
BAR_GAP = 6
BAR_RADIUS = 2
ANIM_INTERVAL_MS = 50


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

            # Main canvas for mic icon + ring + bars
            self._canvas = tk.Canvas(
                self._root,
                width=OVERLAY_W,
                height=140,
                bg=BG,
                highlightthickness=0,
            )
            self._canvas.pack(pady=(10, 0))
            self._draw_mic_icon()
            self._create_bars()

            # Status label
            tk.Label(
                self._root,
                text="Listening...",
                font=("Helvetica", 10),
                bg=BG,
                fg="#90caf9",
            ).pack(pady=(2, 8))

            self._visible = True
            self._start_animation()
            self._root.mainloop()
        except Exception:
            logger.exception("Overlay failed to start")

    def _draw_mic_icon(self) -> None:
        if not self._canvas:
            return
        cx = OVERLAY_W / 2
        cy = 46

        # Outer glow ring
        r_outer = 36
        self._canvas.create_oval(
            cx - r_outer, cy - r_outer, cx + r_outer, cy + r_outer,
            outline=ACCENT_DIM, width=3,
        )

        # Mic body (rounded rectangle via oval + rect)
        mw, mh = 14, 22
        self._canvas.create_oval(
            cx - mw, cy - mh, cx + mw, cy - mh + mw * 2,
            fill=ACCENT, outline="",
        )
        self._canvas.create_rectangle(
            cx - mw, cy - mh + mw, cx + mw, cy + 4,
            fill=ACCENT, outline="",
        )
        self._canvas.create_oval(
            cx - mw, cy - 6, cx + mw, cy + 10,
            fill=ACCENT, outline="",
        )

        # Mic cradle arc
        arc_r = 22
        self._canvas.create_arc(
            cx - arc_r, cy - 8, cx + arc_r, cy + arc_r + 14,
            start=200, extent=140,
            style="arc", outline=ACCENT, width=3,
        )

        # Mic stand
        self._canvas.create_line(
            cx, cy + arc_r + 6, cx, cy + arc_r + 16,
            fill=ACCENT, width=3,
        )
        self._canvas.create_line(
            cx - 10, cy + arc_r + 16, cx + 10, cy + arc_r + 16,
            fill=ACCENT, width=3, capstyle="round",
        )

    def _create_bars(self) -> None:
        if not self._canvas:
            return
        canvas_w = OVERLAY_W
        bar_y = 110
        total_w = NUM_BARS * BAR_W + (NUM_BARS - 1) * BAR_GAP
        start_x = (canvas_w - total_w) / 2
        self._bars = []
        for i in range(NUM_BARS):
            x = start_x + i * (BAR_W + BAR_GAP)
            bar = self._canvas.create_oval(
                x, bar_y - 3, x + BAR_W, bar_y + 3,
                fill=ACCENT, outline="",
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
        bar_y = 110
        self._anim_tick += 1
        canvas_w = OVERLAY_W
        total_w = NUM_BARS * BAR_W + (NUM_BARS - 1) * BAR_GAP
        start_x = (canvas_w - total_w) / 2
        for i, bar in enumerate(self._bars):
            phase = self._anim_tick * 0.18 + i * 1.1
            height = 3 + 12 * abs(math.sin(phase))
            x = start_x + i * (BAR_W + BAR_GAP)
            self._canvas.coords(
                bar, x, bar_y - height, x + BAR_W, bar_y + height,
            )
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
