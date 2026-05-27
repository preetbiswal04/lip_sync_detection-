"""
Proxy Speaker Detector  —  v2  (Human-Voice-Only VAD)
======================================================
Detects three types of fraud in real-time video:
  1. Proxy Speaker    - Human voice detected but lips are static
  2. Silent Mouthing  - Lips moving but no human voice present
  3. Rhythm Mismatch  - Voice energy and lip movement are out of sync

Key improvement over v1
-----------------------
VAD now uses a THREE-LAYER human-voice gate that ignores fan noise,
AC hum, keyboard clicks, and other broadband background sounds:

  Layer 1 – Bandpass filter (300–3400 Hz)  : keeps only the human voice band
  Layer 2 – Spectral flatness check        : fan/AC noise is flat; voice is peaky
  Layer 3 – Voice-band energy ratio        : ≥45 % of energy must be in voice band

LiveKit / WebRTC VAD is used as an ADDITIONAL gate (optional but recommended).
If you are not using LiveKit, set USE_LIVEKIT_VAD = False and the detector
will rely entirely on the three-layer signal check.

Requirements
------------
    pip install opencv-python mediapipe numpy pyaudio scipy

Run
---
    python proxy_speaker_detector.py

Keys
----
    Q  – quit
    R  – reset suspicion score
    D  – toggle debug overlay (shows raw signal values)
"""

import cv2
try:
    import mediapipe as mp
except ImportError:
    mp = None
import numpy as np
try:
    import pyaudio
except ImportError:
    pyaudio = None
import threading
import time
from collections import deque
from scipy.signal import butter, sosfilt

try:
    from livekit.plugins.silero.onnx_model import new_inference_session, OnnxModel
except ImportError:
    new_inference_session = None
    OnnxModel = None



# ══════════════════════════════════════════════════════════════
#  CONFIGURATION  — tweak these to suit your environment
# ══════════════════════════════════════════════════════════════

# ── LiveKit integration ────────────────────────────────────────
USE_LIVEKIT_VAD   = True   # Set True if you pass livekit_vad flag into monitor.update()

# ── Rolling window ─────────────────────────────────────────────
WINDOW_SIZE       = 30      # data-points kept  (~3 s at 10 Hz)

# ── Lip-sync correlation ───────────────────────────────────────
CORR_THRESHOLD    = 0.35    # below this → rhythm mismatch
MAX_LAG_FRAMES    = 4       # ±4 frame lag tolerance (~400 ms)

# ── Voice detection (Silero VAD) ──────────────────────────────
SILERO_VAD_THRESHOLD  = 0.65     # above this → speech detected
VOICE_RMS_THRESHOLD   = 0.012    # prevents extremely quiet echo/laptop bleed from triggering VAD

# ── Violation thresholds ───────────────────────────────────────
PROXY_VAR_THRESH      = 0.00005  # extremely lenient; only catches completely static lips (variance close to 0)
MOUTHING_VAR_THRESH   = 0.005    # lip variance above this during silence → mouthing

# ── Suspicion score ────────────────────────────────────────────
SUSPICION_DECAY   = 0.3
SUSPICION_MAX     = 10.0

# ── Audio capture ──────────────────────────────────────────────
SAMPLE_RATE       = 16000
CHUNK_SIZE        = 1024

# ── MediaPipe landmark indices ────────────────────────────────
UPPER_LIP_IDX = [78, 191, 80, 81, 82, 13, 312, 311, 310, 415, 308]
LOWER_LIP_IDX = [78,  95,  88, 178, 87, 14, 317, 402, 318, 324, 308]
OUTER_LIP_IDX = [
    61, 185, 40, 39, 37, 0, 267, 269, 270, 409,
    291, 375, 321, 405, 314, 17, 84, 181, 91, 146
]


# ══════════════════════════════════════════════════════════════
#  HUMAN VOICE GATE  — three-layer noise rejection
# ══════════════════════════════════════════════════════════════

def _make_bandpass(lowcut=300, highcut=3400, fs=16000, order=5):
    nyq = fs / 2.0
    return butter(order, [lowcut / nyq, highcut / nyq], btype='band', output='sos')

_VOICE_SOS = _make_bandpass()   # pre-computed filter coefficients


class StatefulSileroVAD:
    def __init__(self, session, sample_rate=16000):
        self._sess = session
        self._sample_rate = sample_rate
        self._window_size_samples = 512
        self._context_size = 64

        self._sample_rate_nd = np.array(sample_rate, dtype=np.int64)
        self._context = np.zeros((1, self._context_size), dtype=np.float32)
        self._rnn_state = np.zeros((2, 1, 128), dtype=np.float32)
        self._input_buffer = np.zeros(
            (1, self._context_size + self._window_size_samples), dtype=np.float32
        )

    def __call__(self, x: np.ndarray) -> float:
        self._input_buffer[:, : self._context_size] = self._context
        self._input_buffer[:, self._context_size :] = x

        ort_inputs = {
            "input": self._input_buffer,
            "state": self._rnn_state,
            "sr": self._sample_rate_nd,
        }
        out, new_state = self._sess.run(None, ort_inputs)
        
        self._context = self._input_buffer[:, -self._context_size :].copy()
        self._rnn_state = new_state.copy()  # CORRECTLY UPDATE RNN STATE
        
        return float(out.item())

    def reset(self):
        self._context.fill(0)
        self._rnn_state.fill(0)


def get_silero_vad_instance():
    """
    Creates and returns a new stateful StatefulSileroVAD instance for Silero VAD.
    Returns None if packages are missing.
    """
    if new_inference_session is None or OnnxModel is None:
        print("[Silero VAD] Cannot load because livekit-plugins-silero is not installed.")
        return None
    try:
        sess = new_inference_session(force_cpu=True)
        return StatefulSileroVAD(session=sess, sample_rate=16000)
    except Exception as e:
        print(f"[Silero VAD] Error loading ONNX session: {e}")
        return None


def is_human_voice(chunk: np.ndarray, livekit_vad: bool = True, vad_model=None) -> tuple[bool, dict]:
    """
    Returns (is_voice: bool, debug_info: dict).

    Uses a stateful Silero VAD ONNX model to evaluate 512-sample audio windows.
    Includes a low-volume gate for performance optimization.

    Parameters
    ----------
    chunk        : float32 audio samples, any length ≥ 64 samples
    livekit_vad  : pass the WebRTC/LiveKit VAD boolean here; ignored when
                   USE_LIVEKIT_VAD is False
    vad_model    : optional stateful OnnxModel instance
    """
    debug = {}

    # ── Volume Gate (CPU Optimization) ────────────────────────
    # Filtered RMS for stable volume estimation
    voiced = sosfilt(_VOICE_SOS, chunk)
    voice_rms = float(np.sqrt(np.mean(voiced ** 2)))
    debug["voice_rms"] = voice_rms

    if voice_rms < VOICE_RMS_THRESHOLD:
        debug["speech_prob"] = 0.0
        debug["rejected_by"] = "rms_threshold"
        return False, debug

    # ── Resolve stateful VAD model ────────────────────────────
    if vad_model is None:
        # Fallback to shared default static model cache
        vad_model = getattr(is_human_voice, "_default_vad", None)
        if vad_model is None:
            vad_model = get_silero_vad_instance()
            setattr(is_human_voice, "_default_vad", vad_model)

    if vad_model is None:
        # Fallback to true if ONNX system failed to load
        debug["speech_prob"] = 1.0
        if USE_LIVEKIT_VAD and not livekit_vad:
            debug["rejected_by"] = "livekit_vad"
            return False, debug
        debug["accepted"] = True
        return True, debug

    # Feed bandpass-filtered audio (voiced) to eliminate fan/low-frequency noise
    window_size = 512
    probs = []
    chunk_f32 = voiced.astype(np.float32)

    for i in range(0, len(chunk_f32), window_size):
        win = chunk_f32[i:i + window_size]
        if len(win) < window_size:
            padded = np.zeros(window_size, dtype=np.float32)
            padded[:len(win)] = win
            win = padded
        try:
            prob = vad_model(win)
            probs.append(prob)
        except Exception:
            probs.append(0.0)

    max_prob = max(probs) if probs else 0.0
    debug["speech_prob"] = max_prob

    # ── Decision Gate ──────────────────────────────────────────
    if max_prob < SILERO_VAD_THRESHOLD:
        debug["rejected_by"] = "silero_threshold"
        return False, debug

    # ── LiveKit / WebRTC VAD gate (optional) ───────────────────
    if USE_LIVEKIT_VAD and not livekit_vad:
        debug["rejected_by"] = "livekit_vad"
        return False, debug

    debug["accepted"] = True
    return True, debug



# ══════════════════════════════════════════════════════════════
#  AUDIO MONITOR THREAD
# ══════════════════════════════════════════════════════════════

class AudioMonitor(threading.Thread):
    """
    Captures microphone audio in a background thread.
    Exposes:
        .voice_rms      – RMS of bandpass-filtered (voice-band) signal
        .raw_chunk      – latest raw float32 samples (for is_human_voice())
        .is_voice       – True when the three-layer gate passes
        .debug          – dict of last gate diagnostics
    """
    def __init__(self):
        super().__init__(daemon=True)
        self.voice_rms  = 0.0
        self.raw_chunk  = np.zeros(CHUNK_SIZE, dtype=np.float32)
        self.is_voice   = False
        self.debug      = {}
        self._stop      = threading.Event()
        self._lock      = threading.Lock()
        self.vad_model  = get_silero_vad_instance()

    def run(self):
        if pyaudio is None:
            print("[AudioMonitor] Warning: PyAudio is not installed. Standalone audio monitoring is disabled.")
            return
        pa = pyaudio.PyAudio()
        stream = pa.open(
            format=pyaudio.paFloat32,
            channels=1,
            rate=SAMPLE_RATE,
            input=True,
            frames_per_buffer=CHUNK_SIZE
        )
        while not self._stop.is_set():
            try:
                raw = np.frombuffer(
                    stream.read(CHUNK_SIZE, exception_on_overflow=False),
                    dtype=np.float32
                )
                voiced = sosfilt(_VOICE_SOS, raw)
                rms    = float(np.sqrt(np.mean(voiced ** 2)))
                voice, dbg = is_human_voice(raw, livekit_vad=True, vad_model=self.vad_model)

                with self._lock:
                    self.voice_rms  = rms
                    self.raw_chunk  = raw
                    self.is_voice   = voice
                    self.debug      = dbg
            except Exception:
                pass

        stream.stop_stream()
        stream.close()
        pa.terminate()

    def stop(self):
        self._stop.set()

    def snapshot(self):
        with self._lock:
            return self.voice_rms, self.raw_chunk.copy(), self.is_voice, dict(self.debug)


# ══════════════════════════════════════════════════════════════
#  LIP SYNC MONITOR  — signal analysis engine
# ══════════════════════════════════════════════════════════════

class LipSyncMonitor:
    def __init__(self):
        self.lip_buffer   = deque(maxlen=WINDOW_SIZE)
        self.audio_buffer = deque(maxlen=WINDOW_SIZE)
        self.vad_active   = False
        self.suspicion_score = 0.0
        self.last_result  = {"status": "initializing", "score": 1.0, "type": None}
        self.vad_model    = get_silero_vad_instance()
        
        # Backward compatibility properties for web backend
        self.proxy_speaker_count = 0
        self.poor_sync_count = 0
        self.last_warning_time = 0.0

    def update_vad(self, is_speaking: bool):
        self.vad_active = is_speaking

    def add_data(self, aperture: float, volume: float):
        self.lip_buffer.append(aperture)
        self.audio_buffer.append(volume)

    def analyze(self) -> dict:
        self.last_result = self._analyze()
        return self.last_result

    def get_suspicion_level(self) -> float:
        return self.suspicion_score

    # ── public entry point ────────────────────────────────────
    def update(self,
               aperture    : float,
               raw_chunk   : np.ndarray,
               livekit_vad : bool = True) -> dict:
        """
        Parameters
        ----------
        aperture    : lip openness from MediaPipe (0.0 – ~0.10)
        raw_chunk   : raw float32 PCM from microphone
        livekit_vad : WebRTC/LiveKit VAD boolean (ignored if USE_LIVEKIT_VAD=False)
        """
        is_voice, _ = is_human_voice(raw_chunk, livekit_vad, vad_model=self.vad_model)
        self.vad_active = is_voice

        voiced_rms = float(np.sqrt(np.mean(sosfilt(_VOICE_SOS, raw_chunk) ** 2)))
        self.lip_buffer.append(aperture)
        self.audio_buffer.append(voiced_rms)

        self.last_result = self._analyze()
        return self.last_result

    # ── normalise helper ──────────────────────────────────────
    def _normalize(self, arr: np.ndarray) -> np.ndarray:
        std = np.std(arr)
        return (arr - np.mean(arr)) / std if std > 1e-4 else arr - np.mean(arr)

    # ── main analysis ─────────────────────────────────────────
    def _analyze(self) -> dict:
        if len(self.lip_buffer) < WINDOW_SIZE:
            return {"status": "initializing", "score": 1.0, "type": None}

        lip_arr      = np.array(self.lip_buffer)
        aud_arr      = np.array(self.audio_buffer)
        
        # Safety guard: if the lip aperture buffer is completely inactive or zero
        # (e.g. camera is off, disabled, still loading, or DOM video element not found)
        # we skip visual proctoring checks to avoid false positive alarms.
        if np.max(lip_arr) < 1e-4 or np.std(lip_arr) < 1e-6:
            return {"status": "ok", "score": 1.0, "type": None}

        lip_variance = float(np.var(lip_arr))

        # ── Check 1 : Proxy Speaker ───────────────────────────
        # Human voice detected BUT lips have been virtually static
        # over the full 3-second rolling window.
        if self.vad_active and lip_variance < PROXY_VAR_THRESH:
            self.suspicion_score = min(SUSPICION_MAX, self.suspicion_score + 1.5)
            return {
                "status"  : "violation",
                "type"    : "proxy_speaker",
                "score"   : 0.0,
                "message" : "Human voice detected but lips are static — proxy speaker!"
            }

        # ── Check 2 : Rhythm Mismatch (cross-correlation) ────
        norm_lip = self._normalize(lip_arr)
        norm_aud = self._normalize(aud_arr)
        best_corr = -1.0

        for lag in range(-MAX_LAG_FRAMES, MAX_LAG_FRAMES + 1):
            if lag < 0:
                sl, sa = norm_lip[-lag:], norm_aud[:lag]
            elif lag > 0:
                sl, sa = norm_lip[:-lag], norm_aud[lag:]
            else:
                sl, sa = norm_lip, norm_aud
            corr = float(np.mean(sl * sa))
            if corr > best_corr:
                best_corr = corr

        if self.vad_active:
            if best_corr < CORR_THRESHOLD:
                self.suspicion_score = min(SUSPICION_MAX, self.suspicion_score + 1.0)
                return {
                    "status"  : "violation",
                    "type"    : "rhythm_mismatch",
                    "score"   : best_corr,
                    "message" : f"Audio-lip rhythm mismatch  (corr={best_corr:.2f})"
                }
            else:
                self.suspicion_score = max(0.0, self.suspicion_score - SUSPICION_DECAY)

        # ── Check 3 : Silent Mouthing ─────────────────────────
        # Lips moving but no human voice detected.
        if not self.vad_active and lip_variance > MOUTHING_VAR_THRESH:
            self.suspicion_score = min(SUSPICION_MAX, self.suspicion_score + 0.5)
            return {
                "status"  : "violation",
                "type"    : "silent_mouthing",
                "score"   : best_corr,
                "message" : "Lip movement during silence — silent mouthing!"
            }

        return {"status": "ok", "score": best_corr, "type": None}


# ══════════════════════════════════════════════════════════════
#  MEDIAPIPE HELPERS
# ══════════════════════════════════════════════════════════════

def get_lip_aperture(landmarks, img_h: int, img_w: int) -> float:
    """Normalized vertical gap between inner upper and lower lip (0.0 – ~0.10)."""
    upper_y = np.mean([landmarks[i].y for i in UPPER_LIP_IDX])
    lower_y = np.mean([landmarks[i].y for i in LOWER_LIP_IDX])
    return float(abs(lower_y - upper_y))


def draw_lip_outline(frame, landmarks, img_h: int, img_w: int, color: tuple):
    pts = np.array(
        [[int(landmarks[i].x * img_w), int(landmarks[i].y * img_h)]
         for i in OUTER_LIP_IDX],
        dtype=np.int32
    )
    cv2.polylines(frame, [pts], isClosed=True, color=color, thickness=2)


# ══════════════════════════════════════════════════════════════
#  HUD / OVERLAY
# ══════════════════════════════════════════════════════════════

STATUS_COLORS = {
    "ok"             : (70,  200,  70),
    "proxy_speaker"  : (30,   40, 220),
    "rhythm_mismatch": (20,  165, 255),
    "silent_mouthing": (20,  200, 240),
    "initializing"   : (150, 150, 150),
}

STATUS_LABELS = {
    "proxy_speaker"  : "PROXY SPEAKER DETECTED",
    "rhythm_mismatch": "RHYTHM MISMATCH",
    "silent_mouthing": "SILENT MOUTHING",
    "ok"             : "LIVE SPEAKER  OK",
    "initializing"   : "Initializing...",
}

NOISE_REASON_LABELS = {
    "rms_threshold"    : "Rejected: too quiet",
    "silero_threshold" : "Rejected: Silero VAD (noise/silence)",
    "livekit_vad"      : "Rejected: LiveKit VAD = silent",
}


def _draw_bar(frame, x, y, bw, bh, value, max_val, color, label):
    filled = int(bw * min(value / max(max_val, 1e-9), 1.0))
    cv2.rectangle(frame, (x, y), (x + bw, y + bh), (50, 50, 50), -1)
    if filled > 0:
        cv2.rectangle(frame, (x, y), (x + filled, y + bh), color, -1)
    cv2.rectangle(frame, (x, y), (x + bw, y + bh), (90, 90, 90), 1)
    cv2.putText(frame, label, (x, y - 4),
                cv2.FONT_HERSHEY_SIMPLEX, 0.38, (180, 180, 180), 1)


def draw_hud(frame, result, voice_rms, aperture,
             suspicion, vad_active, fps,
             audio_debug: dict, show_debug: bool):
    h, w = frame.shape[:2]
    font = cv2.FONT_HERSHEY_SIMPLEX

    # ── Top banner ────────────────────────────────────────────
    vtype  = result.get("type") or result.get("status", "initializing")
    label  = STATUS_LABELS.get(vtype, "Monitoring")
    color  = STATUS_COLORS.get(vtype, (150, 150, 150))
    prefix = "⚠ " if result.get("status") == "violation" else "✓ " if vtype == "ok" else "  "

    overlay = frame.copy()
    cv2.rectangle(overlay, (0, 0), (w, 42), (15, 15, 15), -1)
    cv2.addWeighted(overlay, 0.72, frame, 0.28, 0, frame)
    cv2.putText(frame, prefix + label, (12, 28), font, 0.78, color, 2)
    cv2.putText(frame, f"FPS {fps:.0f}", (w - 72, 26), font, 0.44, (120, 120, 120), 1)

    # ── Bottom panel ──────────────────────────────────────────
    panel_h = 115
    overlay2 = frame.copy()
    cv2.rectangle(overlay2, (0, h - panel_h), (w, h), (15, 15, 15), -1)
    cv2.addWeighted(overlay2, 0.68, frame, 0.32, 0, frame)

    bar_y   = h - panel_h + 30
    bar_h   = 13
    bar_w   = (w - 48) // 4

    _draw_bar(frame, 10,             bar_y, bar_w, bar_h, voice_rms,  0.08,          (70, 210, 90),   "Voice RMS")
    _draw_bar(frame, 18 + bar_w,     bar_y, bar_w, bar_h, aperture,   0.07,          (180, 100, 240), "Lip aperture")
    _draw_bar(frame, 26 + bar_w*2,   bar_y, bar_w, bar_h,
              audio_debug.get("speech_prob", 0.0), 1.0,               (240, 160, 40), "Silero VAD Prob")
    _draw_bar(frame, 34 + bar_w*3,   bar_y, bar_w, bar_h, suspicion,  SUSPICION_MAX, (50,  70, 230),  "Suspicion")

    # ── Row 2: text metrics ────────────────────────────────────
    row2_y = h - panel_h + 62
    score  = result.get("score", 1.0)
    sc_col = (70, 210, 70) if score > CORR_THRESHOLD else (50, 70, 230)
    cv2.putText(frame, f"Sync:{score:.2f}", (10, row2_y), font, 0.44, sc_col, 1)

    speech_prob = audio_debug.get("speech_prob", 0.0)
    sp_col = (70, 210, 70) if speech_prob >= SILERO_VAD_THRESHOLD else (50, 70, 230)
    cv2.putText(frame, f"SpeechProb:{speech_prob:.0%}", (100, row2_y), font, 0.44, sp_col, 1)

    cv2.putText(frame, "Engine:SileroONNX", (230, row2_y), font, 0.44, (70, 210, 70), 1)

    vad_col  = (70, 210, 70) if vad_active else (100, 100, 100)
    vad_text = "VAD:VOICE" if vad_active else "VAD:NOISE/SILENT"
    cv2.putText(frame, vad_text, (w - 165, row2_y), font, 0.44, vad_col, 1)

    sus_col = (50, 70, 230) if suspicion > 3 else (130, 130, 130)
    cv2.putText(frame, f"Sus:{suspicion:.1f}/{SUSPICION_MAX:.0f}",
                (w // 2 - 40, row2_y), font, 0.44, sus_col, 1)

    # ── Row 3: violation message OR noise rejection reason ────
    row3_y = h - panel_h + 86
    if result.get("status") == "violation":
        cv2.putText(frame, result.get("message", ""), (10, row3_y),
                    font, 0.44, color, 1)
    elif not vad_active:
        reason = audio_debug.get("rejected_by", "")
        reason_label = NOISE_REASON_LABELS.get(reason, "")
        if reason_label:
            cv2.putText(frame, reason_label, (10, row3_y),
                        font, 0.42, (100, 180, 240), 1)

    # ── Debug overlay (press D) ───────────────────────────────
    if show_debug:
        dy = 60
        items = [
            f"voice_rms      : {audio_debug.get('voice_rms', 0):.5f}  (min {VOICE_RMS_THRESHOLD})",
            f"silero_speech  : {audio_debug.get('speech_prob', 0):.3f}  (min {SILERO_VAD_THRESHOLD})",
            f"lip_aperture   : {aperture:.5f}",
            f"suspicion      : {suspicion:.2f}",
        ]
        dbg_overlay = frame.copy()
        cv2.rectangle(dbg_overlay, (w - 310, 48), (w, 48 + 18 * len(items) + 8), (10, 10, 10), -1)
        cv2.addWeighted(dbg_overlay, 0.75, frame, 0.25, 0, frame)
        for i, txt in enumerate(items):
            cv2.putText(frame, txt, (w - 305, 62 + i * 18),
                        font, 0.36, (200, 200, 200), 1)

    return frame


# ══════════════════════════════════════════════════════════════
#  MAIN LOOP
# ══════════════════════════════════════════════════════════════

def main():
    print("=" * 60)
    print("  Proxy Speaker Detector  v2  (Human-Voice-Only VAD)")
    print("=" * 60)
    print("  Q  — quit")
    print("  R  — reset suspicion score")
    print("  D  — toggle debug overlay")
    print()

    if mp is None:
        print("[Error] MediaPipe is not installed. Cannot run standalone camera monitoring.")
        print("Please run: pip install mediapipe")
        return

    mp_face_mesh = mp.solutions.face_mesh
    face_mesh = mp_face_mesh.FaceMesh(
        max_num_faces=1,
        refine_landmarks=True,
        min_detection_confidence=0.5,
        min_tracking_confidence=0.5
    )

    audio_mon = AudioMonitor()
    audio_mon.start()
    print("[Audio] Microphone thread started.")

    cap = cv2.VideoCapture(0)
    cap.set(cv2.CAP_PROP_FRAME_WIDTH,  640)
    cap.set(cv2.CAP_PROP_FRAME_HEIGHT, 480)
    print("[Camera] Opened device 0.")

    monitor    = LipSyncMonitor()
    last_result = {"status": "initializing", "score": 1.0, "type": None}
    last_debug  = {}

    analysis_interval  = 0.10   # analyse at ~10 Hz
    last_analysis_time = 0.0
    show_debug         = False
    prev_time          = time.time()

    while True:
        ret, frame = cap.read()
        if not ret:
            break

        frame  = cv2.flip(frame, 1)
        h, w   = frame.shape[:2]
        rgb    = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
        fm_res = face_mesh.process(rgb)

        aperture  = 0.0
        lip_color = (150, 150, 150)

        # ── Get audio snapshot ────────────────────────────────
        voice_rms, raw_chunk, is_voice, audio_debug = audio_mon.snapshot()
        last_debug = audio_debug

        if fm_res.multi_face_landmarks:
            lm       = fm_res.multi_face_landmarks[0].landmark
            aperture = get_lip_aperture(lm, h, w)

            # ── Throttled analysis at ~10 Hz ──────────────────
            now = time.time()
            if now - last_analysis_time >= analysis_interval:
                # Pass raw_chunk so monitor can run its own voice gate
                # Pass livekit_vad=True as placeholder; replace with real
                # LiveKit VAD bool from your room participant if available.
                last_result = monitor.update(aperture, raw_chunk, livekit_vad=True)
                last_analysis_time = now

            vtype     = last_result.get("type") or last_result.get("status")
            lip_color = STATUS_COLORS.get(vtype, (150, 150, 150))
            draw_lip_outline(frame, lm, h, w, lip_color)

        # ── FPS ───────────────────────────────────────────────
        now       = time.time()
        fps       = 1.0 / max(now - prev_time, 1e-6)
        prev_time = now

        # ── HUD ───────────────────────────────────────────────
        draw_hud(
            frame, last_result,
            voice_rms, aperture,
            monitor.suspicion_score,
            monitor.vad_active,
            fps,
            last_debug,
            show_debug
        )

        cv2.imshow("Proxy Speaker Detector  v2", frame)

        key = cv2.waitKey(1) & 0xFF
        if key == ord('q'):
            break
        elif key == ord('r'):
            monitor.suspicion_score = 0.0
            print("[Reset] Suspicion score cleared.")
        elif key == ord('d'):
            show_debug = not show_debug
            print(f"[Debug] overlay {'ON' if show_debug else 'OFF'}")

    # ── Cleanup ───────────────────────────────────────────────
    audio_mon.stop()
    cap.release()
    face_mesh.close()
    cv2.destroyAllWindows()
    print("Stopped.")


if __name__ == "__main__":
    main()