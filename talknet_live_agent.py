
import asyncio
import os
import sys
import logging
from collections import deque

from dotenv import load_dotenv
from livekit import api, rtc
import numpy as np
import cv2

# ── TalkNet path injection ────────────────────────────────────────────────────
CURRENT_DIR = os.path.dirname(os.path.abspath(__file__))
TALKNET_DIR = os.path.join(CURRENT_DIR, "TalkNet-ASD")
if TALKNET_DIR not in sys.path:
    sys.path.insert(0, TALKNET_DIR)

from talknet_rhythm_detector import TalkNetDetector
from lip_detection import FaceDetector

# ── Logging ───────────────────────────────────────────────────────────────────
logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s [%(levelname)s] %(message)s",
    datefmt="%H:%M:%S",
)
logger = logging.getLogger("livekit-talknet-agent")

# ── Environment ───────────────────────────────────────────────────────────────
load_dotenv()
LIVEKIT_URL        = os.getenv("LIVEKIT_URL") or os.getenv("LIVEKIT_API_URL")
LIVEKIT_API_KEY    = os.getenv("LIVEKIT_API_KEY")
LIVEKIT_API_SECRET = os.getenv("LIVEKIT_API_SECRET")

if not all([LIVEKIT_URL, LIVEKIT_API_KEY, LIVEKIT_API_SECRET]):
    logger.error("Missing LiveKit environment variables in .env!")
    sys.exit(1)

# ── Tuneable hyper-parameters ─────────────────────────────────────────────────
TALKNET_EVAL_EVERY_N_FRAMES = 5   
SYNC_WINDOW_SECONDS = 0.5
FPS_ESTIMATE = 25       # evaluate TalkNet every N video frames
MISMATCH_WINDOW_SIZE        = 10         # rolling window for weighted mismatch avg
MISMATCH_LOW_THRESH         = 0.50       # avg mismatch → LOW alert
MISMATCH_MED_THRESH         = 0.65       # avg mismatch → MEDIUM alert
MISMATCH_HIGH_THRESH        = 0.78       # avg mismatch → HIGH alert
LIP_MOTION_SILENCE_THRESH   = 0.012     # optical-flow score below this = lips still
LIP_MOTION_WINDOW           = 15         # frames to average lip motion over
WARMUP_FRAMES               = 50         # ignore alerts for first N video frames
VAD_ACTIVATE_THRESH         = 0.45       # Silero VAD prob to start speech
VAD_DEACTIVATE_THRESH       = 0.30       # Silero VAD prob to end speech
VAD_ACTIVATE_COUNT          = 3          # consecutive chunks above thresh → speaking
VAD_DEACTIVATE_COUNT        = 25         # consecutive chunks below thresh → silent
AUDIO_BUFFER_SAMPLES        = 24_000     # 1.5 s at 16 kHz for richer TalkNet window
VIDEO_BUFFER_FRAMES         = 25         # 1.0 s at 25 fps
SHOW_UI                     = True      # set True only on headed desktop

# ── Shared state & sliding buffers ────────────────────────────────────────────
agent_state = {
    "vad_prob":          0.0,
    "is_speaking_vad":   False,
    "audio_frames":      0,
    "face_detected":     False,
    "video_frames":      0,
    "talknet_score":     -99.0,
    "talknet_prob":      0.0,
    "talknet_speaking":  False,
    "proxy_alert":       False,
    "proxy_level":       "NONE",   # NONE / LOW / MEDIUM / HIGH
    "status":            "CALIBRATING",
    "participant":       "None",
    "proxy_alert_pulse": False,
    "lip_motion_score":  0.0,
}

video_frames_buffer  = deque(maxlen=VIDEO_BUFFER_FRAMES)
audio_samples_buffer = deque(maxlen=AUDIO_BUFFER_SAMPLES)

talknet_detector: TalkNetDetector = None
face_detector:    FaceDetector    = None


# ── Dashboard ─────────────────────────────────────────────────────────────────
def update_dashboard() -> None:
    speaking_label = "🎙️ VOICE"  if agent_state["is_speaking_vad"] else "🔇 SILENT"
    face_label     = "🟢 FACE"   if agent_state["face_detected"]   else "🔴 NO FACE"

    if agent_state["face_detected"]:
        talknet_label = (
            f"🎯 TN:{agent_state['talknet_prob']*100:5.1f}% "
            f"(logit:{agent_state['talknet_score']:+4.1f}) "
            f"LIP-Δ:{agent_state['lip_motion_score']:.4f}"
        )
    else:
        talknet_label = "🎯 TN:--- % (logit:---) LIP-Δ:---"

    level = agent_state["proxy_level"]
    if agent_state.get("proxy_alert_pulse"):
        alert_label = f"⚠️⚠️⚠️  PROXY {level}!  ⚠️⚠️⚠️"
    elif level == "HIGH":
        alert_label = "🔴 PROXY HIGH CONFIDENCE"
    elif level == "MEDIUM":
        alert_label = "🟠 PROXY MEDIUM CONFIDENCE"
    elif level == "LOW":
        alert_label = "🟡 PROXY SUSPECT (LOW)"
    elif agent_state["face_detected"] and agent_state["talknet_speaking"] and agent_state["is_speaking_vad"]:
        alert_label = "✅ REAL SPEAKER"
    else:
        alert_label = "ℹ️  STANDBY"

    bar_len = int(agent_state["vad_prob"] * 10)
    bar = "█" * bar_len + "░" * (10 - bar_len)

    print(
        f"📊 VAD:{agent_state['vad_prob']:.2f} [{bar}] {speaking_label} (A:{agent_state['audio_frames']}) | "
        f"{face_label} (V:{agent_state['video_frames']}) | "
        f"{talknet_label} | {alert_label} | {agent_state['participant']}",
        end="\r", flush=True,
    )


# ── Proxy-level classifier ─────────────────────────────────────────────────────
def classify_proxy_level(
    mismatch_avg:    float,
    lip_still:       bool,
    is_speaking_vad: bool,
    talknet_speaking: bool,
) -> str:
    """
    Returns NONE / LOW / MEDIUM / HIGH based on fused signal strength.
    Only fires when VAD confirms speech is present.
    """
    if not is_speaking_vad:
        return "NONE"

    # Both deep-learning and optical-flow agree → strongest signal
    if mismatch_avg >= MISMATCH_HIGH_THRESH and lip_still:
        return "HIGH"

    # TalkNet strongly disagrees alone
    if mismatch_avg >= MISMATCH_HIGH_THRESH:
        return "MEDIUM"

    # TalkNet moderately disagrees + lips still
    if mismatch_avg >= MISMATCH_MED_THRESH and lip_still:
        return "MEDIUM"

    # Either signal alone at medium confidence
    if mismatch_avg >= MISMATCH_MED_THRESH:
        return "LOW"

    # Only optical-flow suspect (TalkNet still deciding)
    if lip_still and not talknet_speaking and mismatch_avg >= MISMATCH_LOW_THRESH:
        return "LOW"

    return "NONE"


# ── Audio track handler ───────────────────────────────────────────────────────
async def handle_audio_track(
    room:        rtc.Room,
    track:       rtc.Track,
    participant: rtc.RemoteParticipant,
) -> None:
    """
    Decodes PCM, feeds Silero VAD with tightened hysteresis,
    and loads raw float samples into the shared sliding buffer.
    """
    from livekit.plugins.silero.onnx_model import new_inference_session

    logger.info(f"🎙️ [AUDIO] Subscribing → '{participant.identity}'")
    agent_state["participant"] = participant.identity

    try:
        sess = new_inference_session(force_cpu=True)
    except Exception as exc:
        logger.error(f"Silero VAD load failed: {exc}")
        return

    # Silero V4 state
    context = np.zeros((1, 64),    dtype=np.float32)
    state   = np.zeros((2, 1, 128), dtype=np.float32)
    sr      = np.array(16_000,     dtype=np.int64)

    is_speaking       = False
    speech_chunks     = 0
    silence_chunks    = 0
    audio_accumulator = np.array([], dtype=np.float32)

    audio_stream = rtc.AudioStream(track, sample_rate=16_000, num_channels=1)
    frame_count  = 0

    try:
        async for event in audio_stream:
            frame        = event.frame
            frame_count += 1
            agent_state["audio_frames"] = frame_count

            # PCM int16 → float32, light gain boost
            pcm       = np.frombuffer(frame.data, dtype=np.int16)
            float_pcm = np.clip((pcm.astype(np.float32) / 32_768.0) * 1.8, -1.0, 1.0)

            # Push to shared sliding buffer
            audio_samples_buffer.extend(float_pcm.tolist())

            # Accumulate for 512-sample VAD chunks
            audio_accumulator = np.concatenate([audio_accumulator, float_pcm])

            while len(audio_accumulator) >= 512:
                chunk             = audio_accumulator[:512]
                audio_accumulator = audio_accumulator[512:]

                inp = np.concatenate([context[0], chunk]).reshape(1, -1).astype(np.float32)
                out, new_state = sess.run(None, {"input": inp, "state": state, "sr": sr})
                state   = new_state.copy()
                context = inp[:, -64:].copy()

                prob = float(out.item())
                agent_state["vad_prob"] = prob

                # ── Hysteresis VAD logic ──────────────────────────────────────
                if prob > VAD_ACTIVATE_THRESH:
                    speech_chunks  += 1
                    silence_chunks  = 0
                    if not is_speaking and speech_chunks >= VAD_ACTIVATE_COUNT:
                        is_speaking                  = True
                        agent_state["is_speaking_vad"] = True
                        asyncio.create_task(
                            room.local_participant.publish_data("speaking", topic="vad")
                        )
                elif prob < VAD_DEACTIVATE_THRESH:
                    silence_chunks += 1
                    speech_chunks   = 0
                    if is_speaking and silence_chunks >= VAD_DEACTIVATE_COUNT:
                        is_speaking                  = False
                        agent_state["is_speaking_vad"] = False
                        asyncio.create_task(
                            room.local_participant.publish_data("silent", topic="vad")
                        )

                update_dashboard()

    except asyncio.CancelledError:
        pass
    finally:
        await audio_stream.aclose()
        logger.info(f"🎙️ [AUDIO] Stopped for '{participant.identity}'")


# ── Proxy pulse reset ─────────────────────────────────────────────────────────
async def reset_proxy_pulse() -> None:
    await asyncio.sleep(0.4)          # 400 ms visible pulse
    agent_state["proxy_alert_pulse"] = False


# ── Video track handler ───────────────────────────────────────────────────────
async def handle_video_track(
    room:        rtc.Room,
    track:       rtc.Track,
    participant: rtc.RemoteParticipant,
) -> None:
    """
    RGB24 video → face crop → TalkNet + optical-flow fusion → proxy alert.
    """
    logger.info(f"📹 [VIDEO] Subscribing → '{participant.identity}'")
    agent_state["participant"] = participant.identity

    global face_detector, talknet_detector
    try:
        face_detector = FaceDetector(target_size=(112, 112), padding_factor=1.2)
    except Exception as exc:
        logger.error(f"FaceDetector init failed: {exc}")
        return

    video_stream = rtc.VideoStream(track, format=rtc.VideoBufferType.RGB24)

    # ── Per-track state ───────────────────────────────────────────────────────
    frame_count         = 0
    missed_face_frames  = 0
    last_known_crop     = None
    prev_mouth_open     = None
    prev_proxy_level    = "NONE"

    # Rolling mismatch window
    mismatch_scores: deque = deque(maxlen=MISMATCH_WINDOW_SIZE)

    # Optical-flow lip motion
    prev_mouth_roi:    np.ndarray | None = None
    lip_motion_window: deque = deque(maxlen=LIP_MOTION_WINDOW)

    try:
        async for event in video_stream:
            vf           = event.frame
            frame_count += 1
            agent_state["video_frames"] = frame_count

            # ── Decode RGB → BGR ──────────────────────────────────────────────
            arr     = np.frombuffer(vf.data, dtype=np.uint8)
            rgb_img = arr.reshape((vf.height, vf.width, 3))
            bgr_img = cv2.cvtColor(rgb_img, cv2.COLOR_RGB2BGR)

            # ── Face crop ─────────────────────────────────────────────────────
            face_crop = face_detector.get_face_crop(bgr_img)

            if SHOW_UI:
                display_frame = bgr_img.copy()

                status = agent_state["proxy_level"]

                if status == "HIGH":
                    color = (0, 0, 255)
                elif status == "MEDIUM":
                    color = (0, 165, 255)
                elif status == "LOW":
                    color = (0, 255, 255)
                else:
                    color = (0, 255, 0)

                cv2.putText(
                    display_frame,
                    f"VAD: {agent_state['vad_prob']:.2f}",
                    (20, 30),
                    cv2.FONT_HERSHEY_SIMPLEX,
                    0.7,
                    color,
                    2,
                )

                cv2.putText(
                    display_frame,
                    f"TalkNet: {agent_state['talknet_prob']:.2f}",
                    (20, 60),
                    cv2.FONT_HERSHEY_SIMPLEX,
                    0.7,
                    color,
                    2,
                )

                cv2.putText(
                    display_frame,
                    f"LipMotion: {agent_state['lip_motion_score']:.4f}",
                    (20, 90),
                    cv2.FONT_HERSHEY_SIMPLEX,
                    0.7,
                    color,
                    2,
                )

                cv2.putText(
                    display_frame,
                    f"Proxy: {status}",
                    (20, 120),
                    cv2.FONT_HERSHEY_SIMPLEX,
                    0.8,
                    color,
                    2,
                )

                speaker_text = (
                    "REAL SPEAKER"
                    if agent_state["talknet_speaking"]
                    else "MISMATCH"
                )

                cv2.putText(
                    display_frame,
                    speaker_text,
                    (20, 160),
                    cv2.FONT_HERSHEY_SIMPLEX,
                    1.0,
                    color,
                    3,
                )
            logger.info(f"Video frame received: {frame_count}")


            cv2.imshow("TalkNet Sync Monitor", display_frame)
            cv2.waitKey(1)

            if face_crop is not None:
                agent_state["face_detected"] = True
                missed_face_frames           = 0

                gray_crop = cv2.cvtColor(face_crop, cv2.COLOR_BGR2GRAY)
                video_frames_buffer.append(gray_crop)
                last_known_crop = gray_crop

                # ── Mouth open/closed publish ─────────────────────────────────
                mouth_open = face_detector.last_mouth_open
                if mouth_open != prev_mouth_open:
                    prev_mouth_open = mouth_open
                    asyncio.create_task(
                        room.local_participant.publish_data(
                            "mouth_open" if mouth_open else "mouth_closed",
                            topic="mouth",
                        )
                    )

                # ── Optical-flow lip motion ───────────────────────────────────
                h, w      = gray_crop.shape
                mouth_roi = gray_crop[int(h * 0.58): h, int(w * 0.18): int(w * 0.82)]

                if prev_mouth_roi is not None and mouth_roi.shape == prev_mouth_roi.shape:
                    diff         = cv2.absdiff(mouth_roi, prev_mouth_roi)
                    motion_score = float(np.mean(diff)) / 255.0
                    lip_motion_window.append(motion_score)
                prev_mouth_roi = mouth_roi.copy()

                avg_lip_motion = (
                    sum(lip_motion_window) / len(lip_motion_window)
                    if lip_motion_window else 0.0
                )
                agent_state["lip_motion_score"] = avg_lip_motion
                lip_still = (
                    len(lip_motion_window) >= LIP_MOTION_WINDOW
                    and avg_lip_motion < LIP_MOTION_SILENCE_THRESH
                )

                # ── TalkNet inference every N frames ──────────────────────────
                if (
                    frame_count % TALKNET_EVAL_EVERY_N_FRAMES == 0
                    and len(video_frames_buffer)  >= VIDEO_BUFFER_FRAMES
                    and len(audio_samples_buffer) >= AUDIO_BUFFER_SAMPLES
                ):
                    face_slice  = list(video_frames_buffer)[-VIDEO_BUFFER_FRAMES:]
                    audio_slice = np.array(
                        list(audio_samples_buffer)[-AUDIO_BUFFER_SAMPLES:],
                        dtype=np.float32,
                    )

                    talknet_results = await asyncio.to_thread(
                        talknet_detector.predict, face_slice, audio_slice
                    )

                    if talknet_results and talknet_results.get("scores"):
                        curr_score    = talknet_results["scores"][-1]
                        curr_prob     = talknet_results["probs"][-1]
                        curr_speaking = talknet_results["speaking"][-1]

                        agent_state["talknet_score"]    = curr_score
                        agent_state["talknet_prob"]     = curr_prob
                        agent_state["talknet_speaking"] = curr_speaking

                        is_speaking_vad = agent_state["is_speaking_vad"]

                        # ── Build weighted mismatch score ─────────────────────
                        # Weight = how confident TalkNet is about NOT speaking
                        if is_speaking_vad and not curr_speaking:
                            mismatch_scores.append(1.0 - curr_prob)
                        elif is_speaking_vad and curr_speaking:
                            mismatch_scores.append(0.0)   # clear real-speaker evidence
                        else:
                            # VAD silent — decay existing suspicion slowly
                            mismatch_scores.append(0.0)

                        mismatch_avg = (
                            sum(mismatch_scores) / len(mismatch_scores)
                            if mismatch_scores else 0.0
                        )

                        # ── Skip alerts during warmup ─────────────────────────
                        if frame_count < WARMUP_FRAMES:
                            agent_state["status"] = "CALIBRATING"
                            update_dashboard()
                            continue

                        agent_state["status"] = "ACTIVE"

                        # ── Tri-signal fusion ─────────────────────────────────
                        new_level = classify_proxy_level(
                            mismatch_avg, lip_still, is_speaking_vad, curr_speaking
                        )

                        # ── Publish only on level change ──────────────────────
                        if new_level != prev_proxy_level:
                            prev_proxy_level         = new_level
                            agent_state["proxy_level"]  = new_level
                            agent_state["proxy_alert"]  = new_level != "NONE"

                            if new_level != "NONE":
                                agent_state["proxy_alert_pulse"] = True
                                asyncio.create_task(reset_proxy_pulse())

                                asyncio.create_task(
                                    room.local_participant.publish_data(
                                        f"proxy_alert_on:{new_level}",
                                        topic="proxy_status",
                                    )
                                )
                                asyncio.create_task(
                                    room.local_participant.publish_data(
                                        f"rhythm_alert_on:RHYTHM_MISMATCH:{curr_prob:.2f}:{new_level}",
                                        topic="rhythm_status",
                                    )
                                )
                            else:
                                asyncio.create_task(
                                    room.local_participant.publish_data(
                                        "proxy_alert_off",
                                        topic="proxy_status",
                                    )
                                )
                                asyncio.create_task(
                                    room.local_participant.publish_data(
                                        "rhythm_alert_off",
                                        topic="rhythm_status",
                                    )
                                )

                        # ── Periodic stats broadcast ──────────────────────────
                        if frame_count % 15 == 0:
                            status_str = f"RHYTHM_MISMATCH_{new_level}" if new_level != "NONE" else "OK"
                            asyncio.create_task(
                                room.local_participant.publish_data(
                                    f"rhythm_stats:{status_str}:{curr_prob:.2f}:{avg_lip_motion:.4f}",
                                    topic="rhythm_status",
                                )
                            )

            else:
                # ── No face detected ──────────────────────────────────────────
                missed_face_frames += 1

                if missed_face_frames <= 15 and last_known_crop is not None:
                    # Bridge short tracking drops with last known crop
                    video_frames_buffer.append(last_known_crop)
                elif missed_face_frames > 15:
                    # Full face-loss reset
                    agent_state.update({
                        "face_detected":    False,
                        "talknet_score":    -99.0,
                        "talknet_prob":     0.0,
                        "talknet_speaking": False,
                        "proxy_alert":      False,
                        "proxy_level":      "NONE",
                        "lip_motion_score": 0.0,
                    })
                    video_frames_buffer.clear()
                    mismatch_scores.clear()
                    lip_motion_window.clear()
                    prev_mouth_roi = None

                    if prev_proxy_level != "NONE":
                        prev_proxy_level = "NONE"
                        asyncio.create_task(
                            room.local_participant.publish_data(
                                "proxy_alert_off", topic="proxy_status"
                            )
                        )
                        asyncio.create_task(
                            room.local_participant.publish_data(
                                "rhythm_alert_off", topic="rhythm_status"
                            )
                        )

                    if prev_mouth_open is not None:
                        prev_mouth_open = None
                        asyncio.create_task(
                            room.local_participant.publish_data(
                                "mouth_none", topic="mouth"
                            )
                        )

            update_dashboard()

    except asyncio.CancelledError:
        pass
    except Exception as exc:
        logger.error(f"Video track error: {exc}", exc_info=True)
    finally:
        await video_stream.aclose()
        logger.info(f"📹 [VIDEO] Stopped for '{participant.identity}'")


# ── Entry point ───────────────────────────────────────────────────────────────
async def main() -> None:
    room_name = sys.argv[1] if len(sys.argv) > 1 else "preet6907"

    logger.info("=" * 52)
    logger.info("  TalkNet-ASD LiveKit Agent — High-Accuracy Build  ")
    logger.info("=" * 52)
    logger.info(f"Room:       {room_name}")
    logger.info(f"Server:     {LIVEKIT_URL}")
    logger.info(f"API Key:    ...{LIVEKIT_API_KEY[-4:]  if LIVEKIT_API_KEY    else 'None'}")
    logger.info(f"API Secret: ...{LIVEKIT_API_SECRET[-4:] if LIVEKIT_API_SECRET else 'None'}")
    logger.info("=" * 52)

    global talknet_detector
    try:
        talknet_detector = TalkNetDetector()
        logger.info("TalkNetDetector initialised ✓")
    except Exception as exc:
        logger.error(f"TalkNetDetector init FAILED: {exc}")
        return

    token = (
        api.AccessToken(LIVEKIT_API_KEY, LIVEKIT_API_SECRET)
        .with_identity("proxy-speaker-vad-detector")
        .with_name("TalkNet Agent")
        .with_grants(api.VideoGrants(room_join=True, room=room_name))
        .to_jwt()
    )

    room = rtc.Room()

    @room.on("track_subscribed")
    def on_track_subscribed(
        track:       rtc.Track,
        publication: rtc.TrackPublication,
        participant: rtc.RemoteParticipant,
    ) -> None:
        logger.info(
            f"TRACK SUBSCRIBED | Participant={participant.identity} | Kind={track.kind}"
            " (audio)" if track.kind == rtc.TrackKind.KIND_AUDIO else " (video)"
        )
        if track.kind == rtc.TrackKind.KIND_AUDIO:
            logger.info("AUDIO TRACK DETECTED")
            asyncio.create_task(handle_audio_track(room, track, participant))
        elif track.kind == rtc.TrackKind.KIND_VIDEO:
            logger.info("VIDEO TRACK DETECTED")
            asyncio.create_task(handle_video_track(room, track, participant))

    @room.on("track_published")
    def on_track_published(
        publication: rtc.TrackPublication,
        participant: rtc.RemoteParticipant,
    ) -> None:
        logger.info(
            f"📡 Track published: {publication.sid} by '{participant.identity}' "
            f"(subscribed:{publication.subscribed})"
        )

    @room.on("participant_connected")
    def on_participant_connected(participant: rtc.RemoteParticipant) -> None:
        logger.info(f"👥 Joined: '{participant.identity}'")

    @room.on("participant_disconnected")
    def on_participant_disconnected(participant: rtc.RemoteParticipant) -> None:
        logger.info(f"👥 Left:   '{participant.identity}'")

    logger.info(f"Connecting to {LIVEKIT_URL} …")
    try:
        await room.connect(LIVEKIT_URL, token)
        logger.info(f"Connected to room: '{room.name}'")

        # Handle participants already in the room
        for rp in room.remote_participants.values():
            logger.info(f"🔍 Existing participant: '{rp.identity}'")
            for pub in rp.track_publications.values():
                if pub.subscribed and pub.track:
                    if pub.track.kind == rtc.TrackKind.KIND_AUDIO:
                        asyncio.create_task(handle_audio_track(room, pub.track, rp))
                    elif pub.track.kind == rtc.TrackKind.KIND_VIDEO:
                        asyncio.create_task(handle_video_track(room, pub.track, rp))

        while True:
            await asyncio.sleep(1)

    except asyncio.CancelledError:
        logger.info("Shutdown requested.")
    except Exception as exc:
        logger.error(f"Agent error: {exc}", exc_info=True)
    finally:
        logger.info("Disconnecting …")
        await room.disconnect()
        logger.info("Disconnected.")


if __name__ == "__main__":
    try:
        asyncio.run(main())
    except KeyboardInterrupt:
        logger.info("KeyboardInterrupt — exiting.")
        print()