"""
proxy_detector_talknet.py
=========================
LiveKit Proxy Speaker Detector  —  TalkNet Edition

Pipeline (exactly as specified):
    Silero VAD → human speech?
    TalkNet    → visible face speaking?
    Rules layer → proxy detected?
    HUD        → display result

Changes from previous version
------------------------------
  • Stage 2 is now TalkNet (audio-visual sync model) instead of plain
    MediaPipe mouth-ratio.  TalkNet scores whether the face visible in
    the frame is producing the audio that Silero just accepted.
  • LipDetector is still used INSIDE TalkNet to crop the face region;
    it is no longer the primary detection logic.
  • Rules layer (Stage 3) runs only when TalkNet's score is ambiguous
    (0.35 – 0.65). Clear passes / clear fails from TalkNet go straight
    through without the extra overhead.
  • All LiveKit room wiring, track subscriptions, and dashboard are
    kept identical to the original code.

Requirements
------------
    pip install livekit livekit-plugins-silero numpy opencv-python
                mediapipe scipy onnxruntime python-dotenv

TalkNet weights
---------------
    Download talknet_av.onnx from the project page and place it
    next to this file, or set TALKNET_ONNX_PATH in your .env.

    If the file is missing, the system falls back to the original
    MediaPipe mouth-ratio logic automatically and logs a warning.

.env
----
    LIVEKIT_URL=wss://your-server
    LIVEKIT_API_KEY=your-key
    LIVEKIT_API_SECRET=your-secret
    TALKNET_ONNX_PATH=talknet_av.onnx   # optional override

Run
---
    python proxy_detector_talknet.py [room-name]
"""

import asyncio
import os
import sys
import logging
import concurrent.futures
from collections import deque
from dotenv import load_dotenv
from livekit import api, rtc

# ── Thread pool for MediaPipe + TalkNet (CPU-heavy, must not block event loop)
_video_executor = concurrent.futures.ThreadPoolExecutor(
    max_workers=2, thread_name_prefix="talknet"
)

if hasattr(sys.stdout, "reconfigure"):
    try:
        sys.stdout.reconfigure(encoding="utf-8")
    except Exception:
        pass

logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s [%(levelname)s] %(message)s",
    datefmt="%H:%M:%S",
)
logger = logging.getLogger("proxy-detector-talknet")

load_dotenv()

LIVEKIT_URL        = os.getenv("LIVEKIT_URL") or os.getenv("LIVEKIT_API_URL")
LIVEKIT_API_KEY    = os.getenv("LIVEKIT_API_KEY")
LIVEKIT_API_SECRET = os.getenv("LIVEKIT_API_SECRET")
TALKNET_ONNX_PATH  = os.getenv("TALKNET_ONNX_PATH", "talknet_av.onnx")

if not all([LIVEKIT_URL, LIVEKIT_API_KEY, LIVEKIT_API_SECRET]):
    logger.error("Missing required LiveKit configuration variables in .env!")
    sys.exit(1)


# ══════════════════════════════════════════════════════════════════════
#  GLOBAL AGENT STATE  — identical shape to original code + talknet fields
# ══════════════════════════════════════════════════════════════════════

agent_state = {
    # Audio / Silero
    "is_speaking":   False,
    "vad_prob":      0.0,
    "audio_rms":     0.0,
    "audio_max":     0.0,
    "audio_frames":  0,
    # Video / MediaPipe
    "face_detected": False,
    "video_frames":  0,
    "crop_saved":    False,
    "mouth_open":    False,
    "mouth_ratio":   0.0,
    "lip_movement":  False,
    # TalkNet
    "talknet_score": 0.0,   # 0.0 = face not speaking, 1.0 = face is speaking
    "talknet_label": "---", # "SPEAKING", "NOT_SPEAKING", "AMBIGUOUS", "FALLBACK"
    # Rules / Output
    "proxy_alert":   False,
    "proxy_reason":  "",
    "participant":   "None",
}

# Shared audio context for TalkNet (filled by audio handler, read by video handler)
# Thread-safe because only one audio track and one video track write/read respectively
_audio_context_for_talknet = deque(maxlen=25)   # ~800ms at 32ms/chunk
_audio_context_lock = asyncio.Lock()


# ══════════════════════════════════════════════════════════════════════
#  DASHBOARD
# ══════════════════════════════════════════════════════════════════════

def update_dashboard():
    speaking_label = "SPEAKING" if agent_state["is_speaking"] else "SILENT  "
    face_label     = "FACE   " if agent_state["face_detected"] else "NO FACE"
    mouth_label    = "OPEN  " if agent_state["mouth_open"] else "CLOSED"
    move_label     = "MOVING" if agent_state["lip_movement"] else "STILL "
    tn_score       = agent_state["talknet_score"]
    tn_label       = agent_state["talknet_label"]
    alert_label    = "PROXY SPEAKER DETECTED!" if agent_state["proxy_alert"] else "SYSTEM SECURE          "
    reason         = agent_state["proxy_reason"]

    bar_len = int(agent_state["vad_prob"] * 10)
    bar     = "█" * bar_len + "░" * (10 - bar_len)

    print(
        f"\r[VAD:{agent_state['vad_prob']:.2f}|RMS:{agent_state['audio_rms']:.4f}|{bar}] "
        f"{speaking_label} (A:{agent_state['audio_frames']:<5}) | "
        f"[{face_label}|{mouth_label}|{move_label}] (V:{agent_state['video_frames']:<5}) | "
        f"TalkNet:{tn_score:.2f}({tn_label:<12}) | "
        f"{alert_label} {reason:<30} | '{agent_state['participant']}'",
        end="", flush=True
    )


# ══════════════════════════════════════════════════════════════════════
#  STAGE 2 — TalkNet ONNX wrapper
# ══════════════════════════════════════════════════════════════════════

class TalkNetAV:
    """
    Wraps the TalkNet ONNX model for audio-visual active speaker detection.

    TalkNet was trained to answer: "Is the face in this video clip the
    source of the audio in this clip?" — exactly what we need.

    Input (per inference call):
        video_frames : np.float32  shape (T, 1, 112, 112)
                       T grayscale 112×112 face crops (normalised −1..1)
        audio_feats  : np.float32  shape (T*4, 40)
                       MFCC/filterbank features aligned to video frames
                       (TalkNet uses 4 audio frames per video frame at 25fps)

    Output:
        score : float  0.0 – 1.0  (probability the face is speaking)

    If the ONNX file is missing or loading fails, the instance sets
    self.available = False and the caller falls back to MediaPipe rules.
    """

    # TalkNet constants (match the ONNX model's training config)
    TARGET_FPS     = 25
    FACE_SIZE      = 112
    AUDIO_PER_VID  = 4          # audio feature frames per video frame
    MFCC_BINS      = 40
    MIN_FRAMES     = 5          # minimum video frames for a valid inference
    AMBIGUOUS_LOW  = 0.35
    AMBIGUOUS_HIGH = 0.65

    def __init__(self, onnx_path: str):
        self.available = False
        self._sess     = None
        self._path     = onnx_path

        try:
            import onnxruntime as ort
            if not os.path.exists(onnx_path):
                logger.warning(
                    f"TalkNet ONNX not found at '{onnx_path}'. "
                    "Falling back to MediaPipe rules. "
                    "Download talknet_av.onnx and set TALKNET_ONNX_PATH in .env."
                )
                return
            opts = ort.SessionOptions()
            opts.inter_op_num_threads = 2
            opts.intra_op_num_threads = 2
            self._sess = ort.InferenceSession(
                onnx_path,
                sess_options=opts,
                providers=["CPUExecutionProvider"],
            )
            self.available = True
            logger.info(f"TalkNet ONNX loaded from '{onnx_path}'")
        except ImportError:
            logger.warning("onnxruntime not installed. pip install onnxruntime. Falling back.")
        except Exception as e:
            logger.warning(f"TalkNet load error: {e}. Falling back.")

    # ── Audio feature extraction ───────────────────────────────────────

    @staticmethod
    def _extract_audio_features(pcm_chunks: list, n_mfcc: int = 40) -> "np.ndarray | None":
        """
        Convert a list of float32 PCM chunks (512 samples each @ 16kHz)
        into a (N, 40) log-filterbank feature matrix aligned to TalkNet's
        25fps video frame rate.

        The pipeline mirrors TalkNet's original preprocessing:
          1. Concatenate all chunks into a single waveform
          2. Compute log-mel filterbank features at 100Hz (10ms hop)
          3. Stack 4 audio frames per 40ms video frame (at 25fps)
          4. Trim/pad to exactly T*4 rows where T = number of video frames

        Returns None if the input is too short.
        """
        import numpy as np
        from scipy.signal import stft

        if not pcm_chunks:
            return None

        wave = np.concatenate(pcm_chunks).astype(np.float64)
        sr   = 16000

        # Short-time Fourier transform — 25ms window, 10ms hop (100 feature frames/sec)
        nperseg  = int(0.025 * sr)   # 400 samples
        noverlap = int(0.015 * sr)   # 240 samples overlap → 160 sample hop
        _, _, Z  = stft(wave, fs=sr, nperseg=nperseg, noverlap=noverlap)
        power    = np.abs(Z) ** 2    # (freq_bins, time_frames)

        # Mel filterbank (40 bins, 80–7600 Hz)
        n_filt  = n_mfcc
        n_fft   = nperseg
        low_hz  = 80.0
        high_hz = min(7600.0, sr / 2.0)

        def hz2mel(h): return 2595 * np.log10(1 + h / 700)
        def mel2hz(m): return 700 * (10 ** (m / 2595) - 1)

        mel_lo  = hz2mel(low_hz)
        mel_hi  = hz2mel(high_hz)
        mel_pts = np.linspace(mel_lo, mel_hi, n_filt + 2)
        hz_pts  = mel2hz(mel_pts)
        bin_pts = np.floor((n_fft + 1) * hz_pts / sr).astype(int)

        fbank = np.zeros((n_filt, power.shape[0]))
        for m in range(1, n_filt + 1):
            lo, cen, hi = bin_pts[m - 1], bin_pts[m], bin_pts[m + 1]
            for k in range(lo, cen):
                if cen > lo:
                    fbank[m - 1, k] = (k - lo) / (cen - lo)
            for k in range(cen, hi):
                if hi > cen:
                    fbank[m - 1, k] = (hi - k) / (hi - cen)

        feats = np.dot(fbank, power)              # (40, time_frames)
        feats = np.log(feats + 1e-8).T            # (time_frames, 40)
        return feats.astype(np.float32)

    # ── Video preprocessing ────────────────────────────────────────────

    @staticmethod
    def _preprocess_faces(face_crops: list) -> "np.ndarray":
        """
        Stack BGR face crops into TalkNet's expected input format.
        Returns float32 array shape (T, 1, FACE_SIZE, FACE_SIZE) normalised −1..1.
        """
        import numpy as np
        import cv2
        frames = []
        for crop in face_crops:
            gray = cv2.cvtColor(crop, cv2.COLOR_BGR2GRAY)
            resized = cv2.resize(gray, (TalkNetAV.FACE_SIZE, TalkNetAV.FACE_SIZE))
            normalised = (resized.astype(np.float32) / 127.5) - 1.0
            frames.append(normalised[np.newaxis, :, :])  # (1, H, W)
        return np.stack(frames, axis=0)   # (T, 1, H, W)

    # ── Main inference call ────────────────────────────────────────────

    def score(
        self,
        face_crops : list,     # list of BGR np.ndarray (112×112)
        pcm_chunks : list,     # list of float32 np.ndarray (512 samples each)
    ) -> tuple:
        """
        Run TalkNet on a short clip.

        Returns
        -------
        (score: float, label: str)
            score  : 0.0 – 1.0 probability that the visible face is speaking
            label  : "SPEAKING" | "NOT_SPEAKING" | "AMBIGUOUS" | "FALLBACK"
        """
        import numpy as np

        if not self.available or self._sess is None:
            return 0.5, "FALLBACK"

        if len(face_crops) < self.MIN_FRAMES:
            return 0.5, "AMBIGUOUS"

        try:
            vid = self._preprocess_faces(face_crops)       # (T, 1, 112, 112)
            aud = self._extract_audio_features(pcm_chunks) # (N_aud, 40)

            if aud is None or len(aud) < self.MIN_FRAMES * self.AUDIO_PER_VID:
                return 0.5, "AMBIGUOUS"

            T       = vid.shape[0]
            n_aud   = T * self.AUDIO_PER_VID
            # Trim or pad audio features to align with video
            if len(aud) >= n_aud:
                aud = aud[:n_aud]
            else:
                pad = np.zeros((n_aud - len(aud), self.MFCC_BINS), dtype=np.float32)
                aud = np.vstack([aud, pad])

            aud = aud[np.newaxis, :, :]   # (1, T*4, 40)
            vid = vid[np.newaxis, :, :, :, :]  # (1, T, 1, 112, 112)

            ort_inputs = {
                self._sess.get_inputs()[0].name: vid,
                self._sess.get_inputs()[1].name: aud,
            }
            outputs = self._sess.run(None, ort_inputs)
            raw_score = float(outputs[0].squeeze())

            # Sigmoid if not already in 0–1
            if not (0.0 <= raw_score <= 1.0):
                raw_score = 1.0 / (1.0 + float(np.exp(-raw_score)))

            if raw_score >= self.AMBIGUOUS_HIGH:
                label = "SPEAKING"
            elif raw_score <= self.AMBIGUOUS_LOW:
                label = "NOT_SPEAKING"
            else:
                label = "AMBIGUOUS"

            return raw_score, label

        except Exception as e:
            logger.debug(f"TalkNet inference error: {e}")
            return 0.5, "FALLBACK"


# ══════════════════════════════════════════════════════════════════════
#  STAGE 1 — Silero VAD (unchanged from original, with audio sharing)
# ══════════════════════════════════════════════════════════════════════

active_audio_tracks = {}

async def handle_audio_track(
    room        : rtc.Room,
    track       : rtc.Track,
    publication : rtc.TrackPublication,
    participant : rtc.RemoteParticipant,
):
    """
    Stage 1: Silero VAD — decides whether human speech is present.

    Identical logic to the original code PLUS:
      - Every accepted 512-sample chunk is pushed to _audio_context_for_talknet
        so Stage 2 (TalkNet) can correlate it with the video being processed
        at the same time.
    """
    import numpy as np
    from livekit.plugins.silero.onnx_model import new_inference_session

    logger.info(f"[AUDIO] Subscribing to track {track.sid} of '{participant.identity}'")
    agent_state["participant"] = participant.identity

    try:
        sess = new_inference_session(force_cpu=True)
    except Exception as e:
        logger.error(f"Failed to load Silero VAD ONNX: {e}")
        return

    context = np.zeros((1, 64), dtype=np.float32)
    state   = np.zeros((2, 1, 128), dtype=np.float32)
    sr      = np.array(16000, dtype=np.int64)

    track_state = {
        "is_speaking":         False,
        "speech_frames_count": 0,
        "silence_frames_count": 0,
    }
    active_audio_tracks[track.sid] = track_state

    activation_threshold   = 0.30
    deactivation_threshold = 0.20

    audio_buffer = np.array([], dtype=np.float32)
    audio_stream = rtc.AudioStream(track, sample_rate=16000, num_channels=1)
    frame_count  = 0

    try:
        async for event in audio_stream:
            if publication.muted:
                track_state["is_speaking"] = False
                agent_state["is_speaking"] = False
                agent_state["vad_prob"]    = 0.0
                agent_state["audio_rms"]   = 0.0
                agent_state["audio_max"]   = 0.0
                track_state["speech_frames_count"]  = 0
                track_state["silence_frames_count"] = 0
                audio_buffer = np.array([], dtype=np.float32)
                update_dashboard()
                continue

            audio_frame = event.frame
            frame_count += 1
            agent_state["audio_frames"] = frame_count

            pcm_data   = np.frombuffer(audio_frame.data, dtype=np.int16)
            float_data = np.clip((pcm_data.astype(np.float32) / 32768.0) * 2.0, -1.0, 1.0)

            if len(float_data) > 0:
                agent_state["audio_rms"] = float(np.sqrt(np.mean(float_data ** 2)))
                agent_state["audio_max"] = float(np.max(np.abs(float_data)))
            else:
                agent_state["audio_rms"] = 0.0
                agent_state["audio_max"] = 0.0

            audio_buffer = np.concatenate([audio_buffer, float_data])

            while len(audio_buffer) >= 512:
                if publication.muted:
                    track_state["is_speaking"] = False
                    agent_state["is_speaking"] = False
                    agent_state["vad_prob"]    = 0.0
                    track_state["speech_frames_count"]  = 0
                    track_state["silence_frames_count"] = 0
                    audio_buffer = np.array([], dtype=np.float32)
                    update_dashboard()
                    break

                chunk        = audio_buffer[:512]
                audio_buffer = audio_buffer[512:]

                input_audio = np.concatenate(
                    [context[0], chunk]
                ).reshape(1, -1).astype(np.float32)

                ort_inputs = {"input": input_audio, "state": state, "sr": sr}
                out, new_state = sess.run(None, ort_inputs)
                state   = new_state.copy()
                context = input_audio[:, -64:].copy()

                prob = float(out.item())
                agent_state["vad_prob"] = prob

                # ── Push chunk to TalkNet audio context buffer ──────────
                # (do not await here — fire-and-forget into a deque)
                _audio_context_for_talknet.append(chunk.copy())

                # ── VAD state machine (identical to original) ────────────
                if track_state["is_speaking"]:
                    if prob < deactivation_threshold:
                        track_state["silence_frames_count"] += 1
                    else:
                        track_state["silence_frames_count"] = 0
                    if track_state["silence_frames_count"] >= 20:
                        track_state["is_speaking"] = False
                        agent_state["is_speaking"] = False
                        asyncio.create_task(
                            room.local_participant.publish_data("silent", topic="vad")
                        )
                else:
                    if prob > activation_threshold:
                        track_state["speech_frames_count"] += 1
                    else:
                        track_state["speech_frames_count"] = 0
                    if track_state["speech_frames_count"] >= 3:
                        track_state["is_speaking"] = True
                        agent_state["is_speaking"] = True
                        asyncio.create_task(
                            room.local_participant.publish_data("speaking", topic="vad")
                        )

                update_dashboard()

    except asyncio.CancelledError:
        pass
    finally:
        await audio_stream.aclose()
        if track_state["is_speaking"]:
            track_state["is_speaking"] = False
            agent_state["is_speaking"] = False
            asyncio.create_task(
                room.local_participant.publish_data("silent", topic="vad")
            )
        if track.sid in active_audio_tracks:
            del active_audio_tracks[track.sid]
        logger.info(f"\n[AUDIO] Stopped VAD for '{participant.identity}'")


# ══════════════════════════════════════════════════════════════════════
#  STAGE 2 + 3 — TalkNet  →  Rules layer
# ══════════════════════════════════════════════════════════════════════

async def handle_video_track(
    room        : rtc.Room,
    track       : rtc.Track,
    participant : rtc.RemoteParticipant,
):
    """
    Stage 2: TalkNet — scores whether the visible face is producing the audio.
    Stage 3: Rules layer — catches edge cases TalkNet is ambiguous about.

    Flow per video frame batch:
      1. Crop face with LipDetector (MediaPipe FaceMesh)  ← still used for cropping
      2. Accumulate face crops + matching audio chunks
      3. Every TALKNET_INFERENCE_EVERY frames, run TalkNet.score()
      4. If TalkNet is AMBIGUOUS, fall through to Rules layer
      5. Compute proxy_alert from TalkNet label + rules
      6. Publish LiveKit data events + update dashboard
    """
    import numpy as np
    import cv2
    from lip_detection import LipDetector

    logger.info(f"[VIDEO] Subscribing to track {track.sid} of '{participant.identity}'")
    agent_state["participant"] = participant.identity

    # ── Initialise models ──────────────────────────────────────────────
    try:
        detector = LipDetector(target_size=(112, 112), padding_factor=1.4)
    except Exception as e:
        logger.error(f"Failed to initialize LipDetector: {e}")
        return

    talknet = TalkNetAV(TALKNET_ONNX_PATH)

    # ── Clip buffers (25fps TalkNet window = ~600ms at 15fps effective) ─
    TALKNET_INFERENCE_EVERY = 15   # run TalkNet every N processed frames
    face_crop_buffer        = []   # recent face crops for TalkNet video input
    MAX_FACE_BUFFER         = 25   # keep last ~1s of face crops

    # ── Rules layer state (mirrors original code) ──────────────────────
    ratio_history           = deque(maxlen=20)
    sustained_alert_counter = 0
    prev_mouth_open         = None
    prev_proxy_alert        = None

    video_stream = rtc.VideoStream(track, format=rtc.VideoBufferType.RGB24)
    loop         = asyncio.get_event_loop()
    frame_count  = 0

    try:
        async for event in video_stream:
            video_frame = event.frame
            frame_count += 1
            agent_state["video_frames"] = frame_count

            # Skip even frames (15fps effective — same as original)
            if frame_count % 2 == 0:
                continue

            arr     = np.frombuffer(video_frame.data, dtype=np.uint8)
            rgb_img = arr.reshape((video_frame.height, video_frame.width, 3))
            bgr_img = cv2.cvtColor(rgb_img, cv2.COLOR_RGB2BGR)

            # ── MediaPipe face crop (offloaded to thread pool) ─────────
            lip_crop = await loop.run_in_executor(
                _video_executor, detector.get_lip_crop, bgr_img
            )

            if lip_crop is not None:
                agent_state["face_detected"]  = True
                agent_state["mouth_open"]     = detector.last_mouth_open
                agent_state["mouth_ratio"]    = detector.last_ratio
                ratio_history.append(detector.last_ratio)

                # MediaPipe movement (still used in rules layer)
                if len(ratio_history) >= 10:
                    lip_range    = max(ratio_history) - min(ratio_history)
                    lip_movement = lip_range > 0.030
                else:
                    lip_movement = True
                agent_state["lip_movement"] = lip_movement

                # Accumulate face crops for TalkNet
                face_crop_buffer.append(lip_crop.copy())
                if len(face_crop_buffer) > MAX_FACE_BUFFER:
                    face_crop_buffer.pop(0)

                # ══════════════════════════════════════════════════
                # STAGE 2 — TalkNet inference (every N frames)
                # ══════════════════════════════════════════════════
                talknet_score = agent_state["talknet_score"]
                talknet_label = agent_state["talknet_label"]

                if frame_count % TALKNET_INFERENCE_EVERY == 0:
                    # Snapshot audio context (non-blocking — reads deque)
                    audio_snapshot = list(_audio_context_for_talknet)

                    if talknet.available:
                        # Run in thread pool — ONNX inference is CPU-heavy
                        tn_result = await loop.run_in_executor(
                            _video_executor,
                            talknet.score,
                            list(face_crop_buffer),
                            audio_snapshot,
                        )
                        talknet_score, talknet_label = tn_result
                    else:
                        # No ONNX model — use fallback label
                        talknet_score = 0.5
                        talknet_label = "FALLBACK"

                    agent_state["talknet_score"] = talknet_score
                    agent_state["talknet_label"] = talknet_label

                # ══════════════════════════════════════════════════
                # STAGE 3 — Rules layer
                #
                # TalkNet result drives the primary decision:
                #   NOT_SPEAKING  → face not speaking, audio present → proxy
                #   SPEAKING      → face is speaking → clear
                #   AMBIGUOUS     → fall through to MediaPipe rules
                #   FALLBACK      → TalkNet unavailable → full rules layer
                # ══════════════════════════════════════════════════
                is_speaking   = agent_state["is_speaking"]
                mouth_open    = agent_state["mouth_open"]
                proxy_reason  = ""

                if talknet_label == "NOT_SPEAKING" and is_speaking:
                    # TalkNet: face is NOT speaking but Silero hears speech
                    proxy_condition = True
                    proxy_reason    = "TalkNet: face not speaking"

                elif talknet_label == "SPEAKING":
                    # TalkNet: face IS speaking — trust it, skip rules
                    proxy_condition = False

                else:
                    # AMBIGUOUS or FALLBACK — use the original MediaPipe rules
                    # (same two conditions as the original code)
                    proxy_condition = is_speaking and (not mouth_open or not lip_movement)
                    if proxy_condition:
                        if not mouth_open:
                            proxy_reason = "Rules: mouth closed during speech"
                        else:
                            proxy_reason = "Rules: lips still during speech"

                # ── Sustain counter (same as original: 8 frames) ─────────
                if proxy_condition:
                    sustained_alert_counter += 1
                else:
                    sustained_alert_counter = max(0, sustained_alert_counter - 1)

                proxy_alert = sustained_alert_counter >= 8
                agent_state["proxy_alert"]  = proxy_alert
                agent_state["proxy_reason"] = proxy_reason if proxy_alert else ""

                # ── Publish LiveKit events on state change ────────────────
                if proxy_alert != prev_proxy_alert:
                    prev_proxy_alert = proxy_alert
                    payload = "proxy_alert_on" if proxy_alert else "proxy_alert_off"
                    asyncio.create_task(
                        room.local_participant.publish_data(payload, topic="proxy_status")
                    )

                if detector.last_mouth_open != prev_mouth_open:
                    prev_mouth_open = detector.last_mouth_open
                    payload = "mouth_open" if detector.last_mouth_open else "mouth_closed"
                    asyncio.create_task(
                        room.local_participant.publish_data(payload, topic="mouth")
                    )

                # Periodic crop save (unchanged)
                if frame_count % 30 == 0:
                    cv2.imwrite("lips_crop.jpg", lip_crop)
                    agent_state["crop_saved"] = True

            else:
                # ── Face lost ─────────────────────────────────────────────
                agent_state["face_detected"] = False
                agent_state["mouth_open"]    = False
                agent_state["mouth_ratio"]   = 0.0
                agent_state["lip_movement"]  = False
                agent_state["crop_saved"]    = False
                agent_state["talknet_label"] = "---"
                agent_state["talknet_score"] = 0.0
                ratio_history.clear()
                face_crop_buffer.clear()
                sustained_alert_counter = 0

                if agent_state["proxy_alert"]:
                    agent_state["proxy_alert"]  = False
                    agent_state["proxy_reason"] = ""
                    if prev_proxy_alert is not False:
                        prev_proxy_alert = False
                        asyncio.create_task(
                            room.local_participant.publish_data(
                                "proxy_alert_off", topic="proxy_status"
                            )
                        )

                if prev_mouth_open is not None:
                    prev_mouth_open = None
                    asyncio.create_task(
                        room.local_participant.publish_data("mouth_none", topic="mouth")
                    )

            update_dashboard()

    except asyncio.CancelledError:
        pass
    except Exception as e:
        logger.error(f"Error in video track processing: {e}")
    finally:
        await video_stream.aclose()
        logger.info(f"\n[VIDEO] Stopped TalkNet processor for '{participant.identity}'")


# ══════════════════════════════════════════════════════════════════════
#  MAIN — identical room wiring to original
# ══════════════════════════════════════════════════════════════════════

async def main():
    room_name = sys.argv[1] if len(sys.argv) > 1 else "default-room"

    print("\n" + "=" * 60)
    print("  LIVEKIT PROXY SPEAKER DETECTOR  —  TalkNet Edition")
    print("=" * 60)
    logger.info(f"Room:       {room_name}")
    logger.info(f"Server:     {LIVEKIT_URL}")
    logger.info(f"TalkNet:    {TALKNET_ONNX_PATH} ({'found' if os.path.exists(TALKNET_ONNX_PATH) else 'NOT FOUND — fallback mode'})")
    print("=" * 60 + "\n")

    token = (
        api.AccessToken(LIVEKIT_API_KEY, LIVEKIT_API_SECRET)
        .with_identity("proxy-speaker-vad-detector")
        .with_name("Proxy Detector Agent")
        .with_grants(api.VideoGrants(room_join=True, room=room_name))
        .to_jwt()
    )

    room = rtc.Room()

    @room.on("track_subscribed")
    def on_track_subscribed(
        track       : rtc.Track,
        publication : rtc.TrackPublication,
        participant : rtc.RemoteParticipant,
    ):
        if track.kind == rtc.TrackKind.KIND_AUDIO:
            asyncio.create_task(
                handle_audio_track(room, track, publication, participant)
            )
        elif track.kind == rtc.TrackKind.KIND_VIDEO:
            asyncio.create_task(handle_video_track(room, track, participant))

    @room.on("track_published")
    def on_track_published(
        publication : rtc.TrackPublication,
        participant : rtc.RemoteParticipant,
    ):
        kind = "AUDIO" if publication.kind == rtc.TrackKind.KIND_AUDIO else "VIDEO"
        logger.info(
            f"\nTrack published: {publication.sid} ({kind}) by '{participant.identity}'"
        )

    @room.on("track_muted")
    def on_track_muted(
        participant : rtc.RemoteParticipant,
        publication : rtc.TrackPublication,
    ):
        logger.info(f"\nTrack muted: {publication.sid} of '{participant.identity}'")
        if publication.kind == rtc.TrackKind.KIND_AUDIO:
            agent_state["is_speaking"] = False
            agent_state["vad_prob"]    = 0.0
            if publication.sid in active_audio_tracks:
                ts = active_audio_tracks[publication.sid]
                ts["is_speaking"] = False
                ts["speech_frames_count"]  = 0
                ts["silence_frames_count"] = 0
            asyncio.create_task(
                room.local_participant.publish_data("silent", topic="vad")
            )
            update_dashboard()

    @room.on("track_unmuted")
    def on_track_unmuted(
        participant : rtc.RemoteParticipant,
        publication : rtc.TrackPublication,
    ):
        logger.info(f"\nTrack unmuted: {publication.sid} of '{participant.identity}'")

    @room.on("participant_connected")
    def on_participant_connected(participant: rtc.RemoteParticipant):
        logger.info(f"\nParticipant connected: '{participant.identity}'")

    @room.on("participant_disconnected")
    def on_participant_disconnected(participant: rtc.RemoteParticipant):
        logger.info(f"\nParticipant disconnected: '{participant.identity}'")
        if agent_state["participant"] == participant.identity:
            for key in [
                "is_speaking", "face_detected", "mouth_open",
                "lip_movement", "proxy_alert",
            ]:
                agent_state[key] = False
            agent_state["participant"]   = "None"
            agent_state["talknet_label"] = "---"
            agent_state["talknet_score"] = 0.0
            agent_state["proxy_reason"]  = ""
            update_dashboard()

    logger.info(f"Connecting to {LIVEKIT_URL}...")
    try:
        await room.connect(LIVEKIT_URL, token)
        logger.info(f"Connected to room: {room.name}")
        logger.info("Ready — awaiting media tracks...")

        # Process participants already in the room
        for rp in room.remote_participants.values():
            logger.info(f"Existing participant: '{rp.identity}'")
            for pub in rp.tracks.values():
                if pub.subscribed and pub.track:
                    if pub.track.kind == rtc.TrackKind.KIND_AUDIO:
                        asyncio.create_task(
                            handle_audio_track(room, pub.track, pub, rp)
                        )
                    elif pub.track.kind == rtc.TrackKind.KIND_VIDEO:
                        asyncio.create_task(handle_video_track(room, pub.track, rp))

        while True:
            await asyncio.sleep(1)

    except asyncio.CancelledError:
        logger.info("\nShutdown requested.")
    except Exception as e:
        logger.error(f"\nError: {e}")
    finally:
        logger.info("\nDisconnecting...")
        await room.disconnect()
        logger.info("Disconnected.")


if __name__ == "__main__":
    try:
        asyncio.run(main())
    except KeyboardInterrupt:
        logger.info("\nKeyboardInterrupt. Exiting.")