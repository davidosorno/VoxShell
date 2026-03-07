# Voice-to-CLI Command — Implementation Plan

A step-by-step guide for building a voice-controlled CLI assistant from scratch. The app listens continuously for a wake word (or push-to-talk hotkey), transcribes spoken commands via a cloud API, and types them into a terminal window — then presses Enter.

This document is designed so that any AI agent can follow it independently to produce a working implementation, without needing additional context.

---

## Table of Contents

1. [Project Scaffolding](#step-1-project-scaffolding)
2. [Configuration Module](#step-2-configuration-module)
3. [Logging Setup](#step-3-logging-setup)
4. [Audio Capture and Voice Activity Detection](#step-4-audio-capture-and-voice-activity-detection)
5. [Cloud Transcription](#step-5-cloud-transcription)
6. [Wake Word Detection — Cloud Mode](#step-6-wake-word-detection--cloud-mode)
7. [Command Output and Keyboard Typing](#step-7-command-output-and-keyboard-typing)
8. [Cross-Platform Window Management](#step-8-cross-platform-window-management)
9. [Core Pipeline — State Machine](#step-9-core-pipeline--state-machine)
10. [Application Entry Point](#step-10-application-entry-point)
11. [Local Wake Word Detection via openWakeWord](#step-11-local-wake-word-detection-via-openwakeword)
12. [Continue Recording Mode](#step-12-continue-recording-mode)
13. [Push-to-Talk Hotkey](#step-13-push-to-talk-hotkey)
14. [Noise Reduction on Wake Detection Path](#step-14-noise-reduction-on-wake-detection-path)
15. [Listening Overlay — Visual Feedback](#step-15-listening-overlay--visual-feedback)
16. [Desktop Notifications](#step-16-desktop-notifications)
17. [Max Utterance Safety Net](#step-17-max-utterance-safety-net)

---

## Step 1: Project Scaffolding

Create a Python project using Poetry with the following structure:

```
voice-to-cli-command/
  pyproject.toml
  .env.example
  src/
    voice_to_cli/
      __init__.py
      __main__.py
      config.py
      logger.py
      always_on_recorder.py
      transcriber.py
      wake_word.py
      pipeline.py
      output.py
      window.py
      hotkey.py
      overlay.py
```

Set the Python version requirement to 3.12 or higher. Define the CLI entry point as `voice-to-cli = "voice_to_cli.__main__:main"` in pyproject.toml under `[project.scripts]`.

Install the following core dependencies:
- `sounddevice` — real-time audio input
- `numpy` — PCM array manipulation
- `webrtcvad-wheels` — voice activity detection (use the `-wheels` variant for pre-built binaries)
- `httpx` — HTTP client for the transcription API
- `pynput` — global keyboard control (typing commands) and listener (hotkeys)
- `plyer` — cross-platform desktop notifications
- `python-dotenv` — loading `.env` files
- `noisereduce` — spectral gating noise reduction

Define optional dependency groups:
- `local-wake`: `onnxruntime`, `scikit-learn` (for openWakeWord inference; note that `openwakeword` itself must be installed manually with `--no-deps` due to `tflite-runtime` lacking wheels for Python 3.13)
- `noise-reduction`: `noisereduce` (also listed as a core dep, but available as an optional extra for documentation clarity)
- `macos`: `pyobjc-framework-Cocoa`, `pyobjc-framework-Quartz` (for macOS window management)

Create a `.env.example` file documenting every environment variable with sensible defaults and inline comments.

---

## Step 2: Configuration Module

Create `config.py` with a frozen (immutable) dataclass named `Config` that holds every runtime setting.

Implement a `load_config()` function that:
1. Calls `load_dotenv()` to load the `.env` file.
2. Reads each environment variable with appropriate defaults.
3. Validates constraints: API key is required unless mock mode is enabled, VAD aggressiveness must be 0-3, wake word model path is required when local wake word is enabled.
4. Returns a fully populated `Config` instance.

Settings to support (with env var names and defaults):
- `SMALLEST_API_KEY` (str, required unless `USE_MOCK_TRANSCRIBER=true`)
- `LOG_LEVEL` (str, default `"INFO"`)
- `USE_MOCK_TRANSCRIBER` (bool, default `false`)
- `WAKE_PHRASE` (str, default `"hey cli"`)
- `VAD_AGGRESSIVENESS` (int, default `2`, range 0-3)
- `SILENCE_DURATION_MS` (int, default `700`)
- `MAX_UTTERANCE_MS` (int, default `15000`)
- `CONFIRMATION_TIMEOUT_S` (float, default `5.0`)
- `TARGET_WINDOW_NAME` (str, default `""`)
- `AUDIO_DEVICE` (int or None, default `None`)
- `USE_LOCAL_WAKE_WORD` (bool, default `false`)
- `WAKE_WORD_MODEL_PATH` (str, default `""`)
- `WAKE_WORD_THRESHOLD` (float, default `0.5`)
- `REQUIRE_CONFIRMATION` (bool, default `false`)
- `CONTINUE_RECORDING` (bool, default `false`)
- `CONTINUE_TIMEOUT_S` (float, default `10.0`)
- `PTT_KEY` (str, default `""`, e.g. `"alt+f12"`)
- `NOISE_REDUCTION` (bool, default `false`)
- `SHOW_OVERLAY` (bool, default `true`)

Hardcode `sample_rate=16000` and `channels=1` — webrtcvad requires 16kHz mono PCM.

---

## Step 3: Logging Setup

Create `logger.py` with a `setup_logging(level)` function that calls `logging.basicConfig` with format `%(asctime)s [%(levelname)s] %(name)s: %(message)s`. This is called once at startup from the entry point.

---

## Step 4: Audio Capture and Voice Activity Detection

Create `always_on_recorder.py`. This is the most complex module. It runs a continuous audio stream, applies voice activity detection frame by frame, and emits complete spoken utterances as WAV byte buffers.

### Protocol

Define a `UtteranceSource` protocol that any recorder must implement:
- `start()` — begin capturing audio
- `stop()` — stop capturing
- `get_utterance(timeout: float) -> bytes | None` — blocking fetch of the next complete utterance as WAV bytes, or None on timeout
- `reset_wake_gate()` — reset the wake word gate so the recorder waits for the next wake word
- `listen_for_confirmation(timeout: float) -> DetectionResult` — block and listen for a yes/no confirmation
- `force_wake()` — programmatically trigger wake detection (used by push-to-talk)

### Constants

- Frame duration: 30ms (required by webrtcvad)
- Frame size: 480 samples at 16kHz
- Frame bytes: 960 (int16 mono)
- Pre-roll ring buffer: 10 frames (300ms) — prevents clipping the start of speech
- openWakeWord chunk: 1280 samples (80ms), 2560 bytes

### Class: AlwaysOnRecorder

Constructor accepts: sample_rate, channels, vad_aggressiveness (0-3), silence_duration_ms, max_utterance_ms, wake_word_detector (optional), wake_threshold, audio_device (optional int index), noise_reduction (bool), on_wake callback (optional).

Internal state:
- `_frame_queue` (thread-safe queue, maxsize ~300) — raw 30ms PCM frames from the audio callback
- `_utterance_queue` (thread-safe queue, maxsize ~10) — completed WAV files
- `_ring_buffer` (deque, maxlen=10) — pre-roll buffer of recent non-speech frames
- `_wake_detected` (bool) — whether the wake word gate is open
- `_oww_buffer` (bytearray) — accumulator for 1280-sample openWakeWord chunks

Threading model:
1. **Audio callback** (`_audio_callback`) — called by sounddevice on every audio chunk. Convert indata to int16 bytes, split into 30ms frames, push each frame onto `_frame_queue`. If the queue is full, drop the frame (never block the audio thread).
2. **VAD processor thread** (`_vad_processor`) — runs in a daemon thread. Reads frames from `_frame_queue`, runs VAD classification (speech vs. non-speech), manages wake word gating, assembles speech segments, and emits complete utterances.

### VAD Processor Logic

For each frame from the queue:
1. Run `webrtcvad.Vad.is_speech(frame, sample_rate)` to classify as speech or silence.
2. If not currently recording and frame is non-speech: push it into the pre-roll ring buffer (for capturing the onset of speech without clipping).
3. If not currently recording and frame is speech: flush the pre-roll ring buffer into a `speech_frames` list, then add the current frame. Mark recording as started.
4. If currently recording and frame is speech: add to `speech_frames`, reset the silence counter.
5. If currently recording and frame is silence: increment silence counter. When cumulative silence exceeds `silence_duration_ms`, emit the utterance.
6. Safety net: if total recording duration exceeds `max_utterance_ms`, force-emit regardless of silence.

### Wake Word Gating

When a `WakeWordDetector` is provided:
- Start with `_wake_detected = False`.
- Before the gate opens, feed every incoming frame into the wake word detector's buffer (`_oww_buffer`). When enough data has accumulated (1280 samples = 2560 bytes), extract a chunk and call `detector.detect_wake_word(chunk)`.
- If the score meets the threshold: set `_wake_detected = True`, clear the pre-roll ring buffer (to discard audio before the wake word), and log the detection.
- Once the gate is open, normal VAD speech capture proceeds. After an utterance is emitted, `reset_wake_gate()` sets `_wake_detected` back to False.
- When no detector is provided, the gate is always open — every speech segment produces an utterance.

### Emitting Utterances

When a speech segment is complete (silence threshold met or max duration exceeded):
- If the wake word gate is not open, discard the segment silently.
- If the gate is open, convert the collected `speech_frames` into a WAV byte buffer (using the `wave` module with 1 channel, 2 bytes/sample, 16kHz) and push it into `_utterance_queue`.

### WAV Construction

Use Python's `wave` module to write a complete in-memory WAV file:
1. Create a `BytesIO` buffer.
2. Open a `wave.Wave_write` on it with nchannels=1, sampwidth=2, framerate=16000.
3. Write all speech frame bytes.
4. Return the buffer's contents as bytes.

---

## Step 5: Cloud Transcription

Create `transcriber.py`.

### Protocol

Define a `Transcriber` protocol with a single method: `transcribe(audio_wav_bytes: bytes) -> str`.

### Class: SmallestAITranscriber

- Takes an API key in the constructor.
- POST the raw WAV bytes to `https://waves-api.smallest.ai/api/v1/pulse/get_text?language=en`.
- Set headers: `Authorization: Bearer <key>`, `Content-Type: audio/wav`.
- Timeout: 30 seconds.
- On success, parse the JSON response and return `result["transcription"]` stripped of whitespace.
- On any error (HTTP, network, JSON parse), log the error and return an empty string. Never raise — the pipeline should continue listening.

---

## Step 6: Wake Word Detection — Cloud Mode

In the pipeline (Step 9), implement cloud-based wake word detection as the default mode.

When the recorder does not have a local wake word detector, every utterance is delivered to the pipeline. The pipeline transcribes it, then checks whether the transcript begins with the configured wake phrase (case-insensitive, punctuation-stripped).

Implement a helper function `_extract_command_after_wake_word(transcript, wake_phrase)` that:
1. Normalizes both strings: lowercase, strip all non-alphanumeric characters except spaces.
2. Checks if the normalized transcript starts with the normalized wake phrase.
3. If yes, returns the remainder (the actual command) stripped of leading/trailing whitespace.
4. If no, returns None (the utterance is discarded).

This approach allows the user to say "hey CLI list all files" in one breath and have "list all files" extracted as the command.

---

## Step 7: Command Output and Keyboard Typing

Create `output.py`.

### Class: OutputDelivery

Constructor accepts: `target_window_name` (str), `window_manager` (optional WindowManager).

Two delivery methods:

**`execute(command)`** — types the command and presses Enter:
- If a target window name is configured and a window manager is available: call `window_manager.focus_type_restore(target_window_name, command)` to focus the target, type, press Enter, and restore the original window.
- Otherwise: use `pynput.keyboard.Controller` to type the command into the currently focused window. Add a 50ms delay between typing the text and pressing Enter (prevents race conditions with slow terminal emulators).

**`deliver(command)`** — shows a desktop notification displaying the recognized command. Used in confirmation mode so the user can read what was heard before confirming. Use `plyer.notification.notify()` with a 5-second timeout.

---

## Step 8: Cross-Platform Window Management

Create `window.py`.

### Protocol

Define a `WindowManager` protocol with a single method: `focus_type_restore(window_title: str, command: str) -> bool`. This focuses the target window, types the command with Enter, then restores focus to the original window.

### Timing Constants

- Focus delay: 300ms (wait after activating the target window before typing)
- Pre-Enter delay: 50ms (wait between typing and pressing Enter)
- Post-type delay: 100ms (wait before restoring original focus)

### Linux Implementation (X11)

Use `python-xlib` (available transitively via pynput):
- Save the current focused window by reading `_NET_ACTIVE_WINDOW` from the root window.
- Walk the X11 window tree recursively to find a window whose `_NET_WM_NAME` (or fallback `WM_NAME`) contains the target substring (case-insensitive).
- Activate the target window by sending a `_NET_ACTIVE_WINDOW` ClientMessage event to the root window.
- After typing, restore the original window using the same activation mechanism.

### macOS Implementation

Use `pyobjc-framework-Quartz` and `pyobjc-framework-Cocoa`:
- Save the current frontmost app via `NSWorkspace.sharedWorkspace().frontmostApplication()`.
- Enumerate windows via `CGWindowListCopyWindowInfo(kCGWindowListOptionOnScreenOnly, kCGNullWindowID)`.
- Match window title substring, look up `NSRunningApplication` by the owning PID.
- Activate via `activateWithOptions_(NSApplicationActivateIgnoringOtherApps)`.
- Restore by re-activating the saved application.

### Windows Implementation

Use `pywin32`:
- Save the current foreground window via `GetForegroundWindow()`.
- Enumerate windows via `EnumWindows`, filtering for visible windows with matching title substrings.
- Use `SetForegroundWindow()` with an ALT-key press trick to bypass Windows' foreground restrictions (send a synthetic ALT keypress before calling SetForegroundWindow).
- Restore by calling `SetForegroundWindow` on the saved handle.

### Factory Function

`create_window_manager()` inspects `sys.platform` and returns the appropriate implementation, or None if the required platform libraries are unavailable.

---

## Step 9: Core Pipeline — State Machine

Create `pipeline.py`. This is the main orchestrator that ties all components together.

### State Machine

Define a `PipelineState` enum with two states: `LISTENING` and `AWAITING_CONFIRMATION`.

### Class: VoiceCommandPipeline

Constructor accepts all component instances (recorder, transcriber, output) and behavioral flags (wake_phrase, use_local_detection, require_confirmation, continue_recording, continue_timeout_s, overlay).

### Main Loop (`run()`)

An infinite `while True` loop that dispatches to the appropriate handler based on current state. Catch `KeyboardInterrupt` for clean shutdown.

### Listening State (`_handle_listening`)

Three operating sub-modes based on configuration:

1. **Continue mode** (when `self._continuing` is True): The recorder's wake gate is already open. Call `get_utterance(timeout=continue_timeout_s)`. If it times out, exit continue mode and reset the wake gate. The full transcript is the command — no wake phrase extraction needed.

2. **Local detection mode** (`use_local_detection=True`): The recorder itself gates utterance delivery — utterances only arrive after the wake word is detected by the local model. Try to strip the wake phrase from the beginning of the transcript (in case the user said the wake word and command in one breath). If stripping fails, use the full transcript as the command.

3. **Cloud detection mode** (default): Every utterance arrives. Transcribe it, then call `_extract_command_after_wake_word()`. If the wake phrase is not found at the start, discard silently and continue listening.

### After Command Extraction

- If `require_confirmation` is False: call `output.execute(command)` immediately. If continue mode is enabled, keep the wake gate open and set `self._continuing = True`. Otherwise, reset the wake gate.
- If `require_confirmation` is True: call `output.deliver(command)` to show a notification, store the command as `_pending_command`, and transition to `AWAITING_CONFIRMATION` state.

### Confirmation State

Wait for the user to say "yes" or "no":
- Drain any stale utterances from the queue first (to avoid acting on old audio).
- Fetch the next utterance with `confirmation_timeout_s` as the timeout.
- Transcribe the confirmation utterance.
- Match against confirm patterns (yes, yeah, yep, run, execute, do it, go, ok) or cancel patterns (no, nope, cancel, stop, nevermind).
- On confirm: execute the pending command. On cancel or timeout: discard and return to listening.

Use regex patterns for robust matching: `r"\b(yes|yeah|yep|yup|run|execute|do\s*it|go|ok)\b"` and `r"\b(no|nope|cancel|stop|never\s*mind)\b"`.

---

## Step 10: Application Entry Point

Create `__main__.py` with a `main()` function that serves as the composition root.

Assembly sequence:
1. Call `load_config()`.
2. Call `setup_logging(config.log_level)`.
3. Conditionally create a `WakeWordDetector` if local wake word is enabled — either the real `OpenWakeWordDetector` or the mock, based on config.
4. Create `ListeningOverlay(enabled=config.show_overlay)`.
5. Create `AlwaysOnRecorder` with all audio parameters, wiring `overlay.show` as the `on_wake` callback.
6. Create the `Transcriber` (mock or real).
7. If `target_window_name` is set, create a `WindowManager` via the factory function.
8. Create `OutputDelivery` with the window manager.
9. Determine `use_local_confirmation` by checking if the detector has confirmation models.
10. Create `VoiceCommandPipeline` with all components and flags.
11. Call `recorder.start()`.
12. If `ptt_key` is configured, create and start a `PushToTalkTrigger` (daemon thread).
13. Call `pipeline.run()` — this blocks forever.
14. In a `finally` block, call `recorder.stop()`.

---

## Step 11: Local Wake Word Detection via openWakeWord

Create `wake_word.py`.

### Enum: DetectionResult

`NONE`, `WAKE_WORD`, `CONFIRM_YES`, `CONFIRM_NO`.

### Protocol: WakeWordDetector

- `has_confirmation_models: bool` (property)
- `detect_wake_word(pcm_chunk: np.ndarray) -> float` — returns a confidence score
- `detect_confirmation(pcm_chunk: np.ndarray) -> DetectionResult`
- `reset()` — clears internal model state

### Class: OpenWakeWordDetector

Constructor accepts: `wake_model_path`, `confirm_yes_model_paths` (tuple of paths), `confirm_no_model_paths` (tuple), `threshold` (float).

Implementation details:
- Defer the `import openwakeword` to the constructor body so the module loads cleanly even when the optional dependency is not installed.
- If the wake model path is not a local file, call `openwakeword.utils.download_models()` to fetch pretrained models.
- Load all models (wake + yes + no) into a single `openwakeword.model.Model` instance with `inference_framework="onnx"`.
- Implement a `_resolve_model_name()` helper that maps file paths to the model key names that openWakeWord uses internally (it uses the filename stem for `.onnx` files, or the literal string for pretrained model names).
- `detect_wake_word`: call `model.predict(pcm_chunk)`, look up the score for the wake model name.
- `detect_confirmation`: iterate yes-model names then no-model names, return the first `DetectionResult` whose score exceeds the threshold.
- `reset`: call `model.reset()` to clear internal activation state.

### Recorder Integration

In `AlwaysOnRecorder._vad_processor`, when a wake word detector is present:
- Accumulate incoming frames into `_oww_buffer` (a bytearray).
- When `_oww_buffer` has at least 2560 bytes (1280 samples at int16): extract a chunk, convert to numpy int16 array, call `detector.detect_wake_word(chunk)`.
- If the returned score meets the threshold, open the wake gate.
- Clear the pre-roll ring buffer on wake detection to discard audio that preceded the wake word.

---

## Step 12: Continue Recording Mode

When enabled (`CONTINUE_RECORDING=true`), the app skips the wake word requirement between consecutive commands. After executing a command, the pipeline keeps the wake gate open and enters continue mode.

In continue mode:
- Call `get_utterance(timeout=continue_timeout_s)`.
- If an utterance arrives, treat the full transcript as the command (no wake phrase extraction).
- If the timeout expires, exit continue mode and reset the wake gate — the user must say the wake word again.

This creates a conversational flow: say the wake word once, then rapid-fire multiple commands without repeating the wake word each time.

---

## Step 13: Push-to-Talk Hotkey

In `hotkey.py`, implement two classes:

### Key Map

Define a dictionary mapping human-readable key names to pynput `Key` objects:
- Function keys: `f1` through `f12` (generate dynamically with `getattr(Key, f"f{n}")`)
- Modifier keys: `alt`, `alt_l`, `alt_r`, `ctrl`, `ctrl_l`, `ctrl_r`, `shift`, `shift_l`, `shift_r`
- Navigation/special keys: `scroll_lock`, `pause`, `insert`, `home`, `end`, `page_up`, `page_down`, `space`

### Combo Parser

`_resolve_ptt_combo(combo_str)` splits the string on `+`, strips whitespace, resolves each part through the key map, and returns a frozenset of pynput keys. Raises `ValueError` with a helpful message listing valid keys if any part is unrecognized.

### Class: PushToTalkTrigger

- Constructor accepts `key_name` (the combo string like `"alt+f12"`) and `on_press` callback.
- Tracks currently pressed keys in a `set`.
- On press: add key to the set. If the full combo is a subset of pressed keys and hasn't already fired, call `on_press()` and mark as fired.
- On release: remove key from set. If the combo is no longer fully pressed, reset the fired flag.
- `start()` creates a pynput `Listener` as a daemon thread (non-blocking). Logs the resolved combo.

### Recorder Integration

Wire `on_press=recorder.force_wake` in the entry point. The `force_wake()` method on `AlwaysOnRecorder`:
1. Sets `_wake_detected = True`.
2. Clears the openWakeWord buffer.
3. Calls the `on_wake` callback (which shows the overlay).
4. Logs the event.

This bypasses the wake word entirely — the user presses a key combo and starts speaking immediately.

---

## Step 14: Noise Reduction on Wake Detection Path

When `NOISE_REDUCTION=true` and a local wake word detector is present, apply spectral-gating noise reduction to the audio chunks before feeding them to the wake word model.

### Noise Profile Collection

- Maintain a rolling deque of non-speech frames (frames where VAD says "not speech" and wake word has not yet been detected).
- Size the buffer for approximately 2 seconds of audio (~66 frames at 30ms each).
- Require a minimum of ~0.5 seconds of noise profile (~16 frames) before activating noise reduction.

### Application

In `_feed_wake_detector`, after extracting a 1280-sample chunk from the OWW buffer:
1. If noise reduction is active and the noise profile has enough frames, call `_apply_noise_reduction(pcm_chunk)`.
2. `_apply_noise_reduction` uses `noisereduce.reduce_noise()` with the accumulated noise profile as `y_noise` and the sample rate as `sr`.
3. Convert the cleaned signal back to int16 before passing it to the wake word model.

This helps the wake word model perform better in noisy environments by cleaning up background noise on the detection path. It does not affect the recorded utterance itself (only the wake detection scoring).

---

## Step 15: Listening Overlay — Visual Feedback

Create `overlay.py`.

### Class: ListeningOverlay

A semi-transparent always-on-top window that appears on screen when the app is actively listening for a command (after wake word detection or PTT press).

Implementation:
- Run tkinter in a daemon thread (the main thread is busy with the pipeline loop).
- Thread safety: `show()` and `hide()` use `root.after(0, callback)` to marshal calls onto the tkinter event loop thread.
- Constructor: if `enabled=False`, both methods are silent no-ops. Otherwise, start the tkinter thread and wait up to 5 seconds for it to be ready (using a `threading.Event`).
- Window properties: borderless (`overrideredirect(True)`), always-on-top (`-topmost`), 85% opacity (`-alpha 0.85`), centered on the primary screen, 120x120 pixels.
- Content: a dark circle background with a microphone Unicode character (U+1F399) rendered at 40px.
- The window starts hidden (`root.withdraw()` immediately after creation).

### Integration

- `show()` is called when the wake word is detected or PTT is pressed (wired as the `on_wake` callback on `AlwaysOnRecorder`).
- `hide()` is called by the pipeline after the utterance has been received and transcription is about to begin.

---

## Step 16: Desktop Notifications

When `REQUIRE_CONFIRMATION=true`, the pipeline calls `output.deliver(command)` before asking for confirmation. This shows a desktop notification via `plyer.notification.notify()` displaying the recognized command text, giving the user a chance to read what was heard.

The notification has a title like "Voice Command" and the command text as the body, with a 5-second timeout.

---

## Step 17: Max Utterance Safety Net

As a safety mechanism, if a speech segment exceeds `MAX_UTTERANCE_MS` in duration, force-emit the utterance regardless of whether silence has been detected. This prevents runaway recordings in noisy environments where VAD might never detect a sufficient silence gap.

Implementation: track the total number of speech frames collected. Multiply by the frame duration (30ms) to get elapsed time. When this exceeds the configured max, emit the utterance and reset the recording state.

---

## Configuration Reference

| Environment Variable | Type | Default | Description |
|---|---|---|---|
| `SMALLEST_API_KEY` | string | (required) | API key for Smallest AI transcription service |
| `LOG_LEVEL` | string | `INFO` | Python logging level |
| `USE_MOCK_TRANSCRIBER` | bool | `false` | Use a mock transcriber that cycles predefined responses |
| `WAKE_PHRASE` | string | `hey cli` | The wake phrase that activates command listening |
| `VAD_AGGRESSIVENESS` | int (0-3) | `2` | webrtcvad aggressiveness — higher values filter more non-speech |
| `SILENCE_DURATION_MS` | int | `700` | Milliseconds of silence before an utterance is considered complete |
| `MAX_UTTERANCE_MS` | int | `15000` | Maximum recording duration before force-emitting |
| `CONFIRMATION_TIMEOUT_S` | float | `5.0` | Seconds to wait for yes/no confirmation |
| `TARGET_WINDOW_NAME` | string | (empty) | Window title substring to focus before typing; empty = type in focused window |
| `AUDIO_DEVICE` | int | (none) | sounddevice input device index; omit for system default |
| `USE_LOCAL_WAKE_WORD` | bool | `false` | Use openWakeWord for offline wake word detection |
| `WAKE_WORD_MODEL_PATH` | string | (empty) | Path or name of the openWakeWord model |
| `WAKE_WORD_THRESHOLD` | float | `0.5` | Confidence threshold for wake word detection |
| `REQUIRE_CONFIRMATION` | bool | `false` | Ask for yes/no before executing commands |
| `CONTINUE_RECORDING` | bool | `false` | Skip wake word between consecutive commands |
| `CONTINUE_TIMEOUT_S` | float | `10.0` | Idle timeout before exiting continue mode |
| `PTT_KEY` | string | (empty) | Push-to-talk key combo, e.g. `alt+f12`; empty = disabled |
| `NOISE_REDUCTION` | bool | `false` | Apply spectral gating on the wake detection path |
| `SHOW_OVERLAY` | bool | `true` | Show a visual indicator when listening for a command |

---

## Dependency Summary

| Package | Purpose |
|---|---|
| `sounddevice` | Real-time audio input stream |
| `numpy` | PCM int16 array manipulation |
| `webrtcvad-wheels` | Voice Activity Detection (30ms frame classification) |
| `httpx` | HTTP client for Smallest AI transcription API |
| `pynput` | Keyboard typing (Controller) and global hotkey listening (Listener) |
| `plyer` | Cross-platform desktop notifications |
| `python-dotenv` | Load `.env` files into environment |
| `noisereduce` | Spectral gating noise reduction |
| `openwakeword` (manual) | Offline wake word and confirmation detection via ONNX models |
| `onnxruntime` (optional) | ONNX inference backend for openWakeWord |
| `scikit-learn` (optional) | Required internally by openWakeWord |
| `pyobjc-framework-Cocoa` (macOS) | macOS window management via AppKit |
| `pyobjc-framework-Quartz` (macOS) | macOS window enumeration via Quartz |
| `tkinter` (stdlib) | Listening overlay UI |
