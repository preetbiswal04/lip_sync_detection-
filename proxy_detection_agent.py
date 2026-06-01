import asyncio
import os
import sys
import logging
import concurrent.futures
from collections import deque
from dotenv import load_dotenv
from livekit import api, rtc

# Thread pool for offloading heavy MediaPipe FaceMesh work off the async event loop
# Prevents video processing from starving audio VAD and causing perceived lag
_video_executor = concurrent.futures.ThreadPoolExecutor(max_workers=2, thread_name_prefix="mediapipe")

# Force stdout to UTF-8 to prevent UnicodeEncodeError in Windows console
if hasattr(sys.stdout, "reconfigure"):
    try:
        sys.stdout.reconfigure(encoding="utf-8")
    except Exception:
        pass

# Configure clean, high-visibility dashboard logging
logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s [%(levelname)s] %(message)s",
    datefmt="%H:%M:%S",
)
logger = logging.getLogger("proxy-detector")

# Load environment variables from .env
load_dotenv()

LIVEKIT_URL = os.getenv("LIVEKIT_URL") or os.getenv("LIVEKIT_API_URL")
LIVEKIT_API_KEY = os.getenv("LIVEKIT_API_KEY")
LIVEKIT_API_SECRET = os.getenv("LIVEKIT_API_SECRET")

if not all([LIVEKIT_URL, LIVEKIT_API_KEY, LIVEKIT_API_SECRET]):
    logger.error("❌ Missing required LiveKit configuration variables in .env!")
    sys.exit(1)

# Global Real-time Agent Dashboard State
agent_state = {
    "is_speaking": False,
    "vad_prob": 0.0,
    "audio_rms": 0.0,
    "audio_max": 0.0,
    "audio_frames": 0,
    "face_detected": False,
    "video_frames": 0,
    "crop_saved": False,
    "participant": "None",
    "mouth_open": False,
    "mouth_ratio": 0.0,
    "lip_movement": False,
    "proxy_alert": False,
}

def update_dashboard():
    """
    Renders a unified, real-time dashboard line in the console to avoid 
    scrolling text and collision between asynchronous audio/video logs.
    """
    speaking_label = "🎙️  SPEAKING" if agent_state["is_speaking"] else "🔇  SILENT  "
    face_label = "🟢 FACE   " if agent_state["face_detected"] else "🔴 NO FACE "
    mouth_label = "👄 OPEN  " if (agent_state["face_detected"] and agent_state["mouth_open"]) else "👄 CLOSED" if agent_state["face_detected"] else "👄 ---   "
    movement_label = "🔄 MOVING" if agent_state["lip_movement"] else "⏸️  STILL "
    alert_label = "🚨 PROXY SPEAKER DETECTED!" if agent_state["proxy_alert"] else "✅ SYSTEM SECURE          "
    crop_label = "💾 SAVED" if agent_state["crop_saved"] else "        "
    
    bar_length = int(agent_state["vad_prob"] * 10)
    bar = "█" * bar_length + "░" * (10 - bar_length)
    
    print(
        f"\r📊 [VAD: {agent_state['vad_prob']:.2f}] [RMS: {agent_state['audio_rms']:.4f} | MAX: {agent_state['audio_max']:.4f}] [{bar}] {speaking_label} (A-F: {agent_state['audio_frames']:<5}) | "
        f"[{face_label} | {mouth_label} ({movement_label})] (V-F: {agent_state['video_frames']:<5}) | "
        f"{alert_label} | {crop_label} | Participant: '{agent_state['participant']}'",
        end="",
        flush=True
    )


# Global dictionary to track active audio track states by track.sid for thread-safe state resetting
active_audio_tracks = {}

async def handle_audio_track(room: rtc.Room, track: rtc.Track, publication: rtc.TrackPublication, participant: rtc.RemoteParticipant):
    """
    Handles incoming remote audio track.
    Downsamples to 16kHz mono, applies pre-amplifier software boost,
    and performs ONNX Silero VAD classification in real-time.
    """
    import numpy as np
    from livekit.plugins.silero.onnx_model import new_inference_session

    logger.info(f"🎙️ [AUDIO] Subscribing to audio track {track.sid} of participant '{participant.identity}'")
    agent_state["participant"] = participant.identity
    
    try:
        # Load the direct Silero VAD session (optimized/CPU)
        sess = new_inference_session(force_cpu=True)
    except Exception as e:
        logger.error(f"❌ Failed to load Silero VAD ONNX session: {e}")
        return

    context = np.zeros((1, 64), dtype=np.float32)
    state = np.zeros((2, 1, 128), dtype=np.float32)
    sr = np.array(16000, dtype=np.int64)

    # Initialize track state in the global registry
    track_state = {
        "is_speaking": False,
        "speech_frames_count": 0,
        "silence_frames_count": 0
    }
    active_audio_tracks[track.sid] = track_state
    
    # 0.30/0.20 thresholds optimized for whispering/mumbled proxy detection
    activation_threshold = 0.3
    deactivation_threshold = 0.2
    
    audio_buffer = np.array([], dtype=np.float32)

    # Automatically handle WebRTC downsampling to 16kHz mono
    audio_stream = rtc.AudioStream(track, sample_rate=16000, num_channels=1)
    
    frame_count = 0
    try:
        async for event in audio_stream:
            # If the publication is muted, reset state and skip processing
            if publication.muted:
                track_state["is_speaking"] = False
                agent_state["is_speaking"] = False
                agent_state["vad_prob"] = 0.0
                agent_state["audio_rms"] = 0.0
                agent_state["audio_max"] = 0.0
                track_state["speech_frames_count"] = 0
                track_state["silence_frames_count"] = 0
                audio_buffer = np.array([], dtype=np.float32)
                update_dashboard()
                continue

            audio_frame = event.frame
            frame_count += 1
            agent_state["audio_frames"] = frame_count
            
            # Convert WebRTC buffer to signed 16-bit integers
            pcm_data = np.frombuffer(audio_frame.data, dtype=np.int16)
            
            # Apply 2.0x software pre-amplifier gain boost to amplify weak/whispered audio
            float_data = (pcm_data.astype(np.float32) / 32768.0) * 2.0
            float_data = np.clip(float_data, -1.0, 1.0)
            
            # Compute amplitude statistics for real-time visual diagnostics
            if len(float_data) > 0:
                agent_state["audio_rms"] = float(np.sqrt(np.mean(float_data**2)))
                agent_state["audio_max"] = float(np.max(np.abs(float_data)))
            else:
                agent_state["audio_rms"] = 0.0
                agent_state["audio_max"] = 0.0
            
            audio_buffer = np.concatenate([audio_buffer, float_data])
            
            # Process exactly 512-sample (32ms) audio chunks
            while len(audio_buffer) >= 512:
                # Double-check publication mute status inside inner loop
                if publication.muted:
                    track_state["is_speaking"] = False
                    agent_state["is_speaking"] = False
                    agent_state["vad_prob"] = 0.0
                    track_state["speech_frames_count"] = 0
                    track_state["silence_frames_count"] = 0
                    audio_buffer = np.array([], dtype=np.float32)
                    update_dashboard()
                    break

                chunk = audio_buffer[:512]
                audio_buffer = audio_buffer[512:]
                
                # Format ONNX input (prepend 64-sample context overlap)
                input_audio = np.concatenate([context[0], chunk]).reshape(1, -1).astype(np.float32)
                
                ort_inputs = {
                    "input": input_audio,
                    "state": state,
                    "sr": sr
                }
                
                out, new_state = sess.run(None, ort_inputs)
                state = new_state.copy()
                context = input_audio[:, -64:].copy()
                
                prob = float(out.item())
                agent_state["vad_prob"] = prob
                
                # VAD state machine logic with hysteresis using shared track_state
                if track_state["is_speaking"]:
                    if prob < deactivation_threshold:
                        track_state["silence_frames_count"] += 1
                    else:
                        track_state["silence_frames_count"] = 0
                    
                    if track_state["silence_frames_count"] >= 20:  # 20 frames silence hold-over (~640ms)
                        track_state["is_speaking"] = False
                        agent_state["is_speaking"] = False
                        asyncio.create_task(room.local_participant.publish_data("silent", topic="vad"))
                else:
                    if prob > activation_threshold:
                        track_state["speech_frames_count"] += 1
                    else:
                        track_state["speech_frames_count"] = 0
                    
                    if track_state["speech_frames_count"] >= 3:  # Fast voice activation (3 frames)
                        track_state["is_speaking"] = True
                        agent_state["is_speaking"] = True
                        asyncio.create_task(room.local_participant.publish_data("speaking", topic="vad"))
                
                update_dashboard()
                
    except asyncio.CancelledError:
        pass
    finally:
        await audio_stream.aclose()
        if track_state["is_speaking"]:
            track_state["is_speaking"] = False
            agent_state["is_speaking"] = False
            asyncio.create_task(room.local_participant.publish_data("silent", topic="vad"))
        # Clean up global registry
        if track.sid in active_audio_tracks:
            del active_audio_tracks[track.sid]
        logger.info(f"\n🎙️ [AUDIO] Stopped VAD processor for {participant.identity}")


async def handle_video_track(room: rtc.Room, track: rtc.Track, participant: rtc.RemoteParticipant):
    """
    Handles incoming remote video track.
    Crops the active mouth landmarks, computes scale-invariant opening ratios,
    evaluates mouth opening & sliding window movement, and triggers proxy alerts.
    """
    import numpy as np
    import cv2
    from lip_detection import LipDetector

    logger.info(f"📹 [VIDEO] Subscribing to video track {track.sid} of participant '{participant.identity}'")
    agent_state["participant"] = participant.identity

    try:
        detector = LipDetector(target_size=(112, 112), padding_factor=1.4)
    except Exception as e:
        logger.error(f"❌ Failed to initialize LipDetector: {e}")
        return

    # Subscribe to raw WebRTC RGB24 video stream
    video_stream = rtc.VideoStream(track, format=rtc.VideoBufferType.RGB24)

    # 20-frame ratio history sliding window for movement variance detection
    ratio_history = deque(maxlen=20)
    prev_mouth_open = None
    prev_proxy_alert = None
    sustained_alert_counter = 0
    frame_count = 0
    
    try:
        loop = asyncio.get_event_loop()
        async for event in video_stream:
            video_frame = event.frame
            frame_count += 1
            agent_state["video_frames"] = frame_count

            # Skip every other frame to halve CPU load.
            # At 30fps this gives ~15fps effective processing — enough for
            # real-time lip/mouth detection without a growing queue backlog.
            if frame_count % 2 == 0:
                continue
            
            # Reshape raw data to 3-channel RGB image
            arr = np.frombuffer(video_frame.data, dtype=np.uint8)
            rgb_img = arr.reshape((video_frame.height, video_frame.width, 3))
            
            # Convert to BGR for MediaPipe + OpenCV processing
            bgr_img = cv2.cvtColor(rgb_img, cv2.COLOR_RGB2BGR)
            
            # Run MediaPipe FaceMesh in thread pool — face_mesh.process() takes ~20-40ms
            # on CPU and was blocking the async event loop, causing the detection lag.
            lip_crop = await loop.run_in_executor(
                _video_executor, detector.get_lip_crop, bgr_img
            )
            
            if lip_crop is not None:
                agent_state["face_detected"] = True
                agent_state["mouth_open"] = detector.last_mouth_open
                agent_state["mouth_ratio"] = detector.last_ratio
                
                ratio_history.append(detector.last_ratio)
                
                # Check for lip movement using the range over the sliding window
                if len(ratio_history) >= 10:
                    lip_range = max(ratio_history) - min(ratio_history)
                    # Raised from 0.015 to 0.030 — MediaPipe jitter/noise on a still face
                    # routinely causes the ratio to fluctuate > 0.015, producing false MOVING readings
                    lip_movement = (lip_range > 0.030)
                else:
                    lip_movement = True  # Default to moving during initial buffering
                
                agent_state["lip_movement"] = lip_movement
                
                # ----------------------------------------------------------------------
                # RULES-BASED PROXY DETECTOR ENGINE (SPEAKING WITHOUT MOVING LIPS)
                # ----------------------------------------------------------------------
                is_speaking = agent_state["is_speaking"]
                mouth_open = agent_state["mouth_open"]  # ratio > 0.08 threshold
                
                # Two reliable proxy signals (either one can trigger):
                # 1. VAD hears voice but mouth never opens (primary — most reliable)
                # 2. VAD hears voice but lip range is too small (secondary — backup)
                proxy_condition = is_speaking and (not mouth_open or not lip_movement)
                
                if proxy_condition:
                    sustained_alert_counter += 1
                else:
                    sustained_alert_counter = 0  # Reset instantly — alert clears as soon as lips move
                
                # Trigger alert if speaking while lips are still for 5 consecutive video frames (~0.3s)
                proxy_alert = (sustained_alert_counter >= 5)
                agent_state["proxy_alert"] = proxy_alert
                
                # Publish proxy status change event
                if proxy_alert != prev_proxy_alert:
                    prev_proxy_alert = proxy_alert
                    payload = "proxy_alert_on" if proxy_alert else "proxy_alert_off"
                    asyncio.create_task(room.local_participant.publish_data(payload, topic="proxy_status"))
                
                # Publish mouth state change event
                if detector.last_mouth_open != prev_mouth_open:
                    prev_mouth_open = detector.last_mouth_open
                    payload = "mouth_open" if detector.last_mouth_open else "mouth_closed"
                    asyncio.create_task(room.local_participant.publish_data(payload, topic="mouth"))
                
                # Periodically (every 30 frames) save the lip crop to disk for testing verification
                if frame_count % 30 == 0:
                    cv2.imwrite("lips_crop.jpg", lip_crop)
                    agent_state["crop_saved"] = True
            else:
                # Face tracking lost
                agent_state["face_detected"] = False
                agent_state["mouth_open"] = False
                agent_state["mouth_ratio"] = 0.0
                agent_state["lip_movement"] = False
                agent_state["crop_saved"] = False
                ratio_history.clear()
                sustained_alert_counter = 0
                
                if agent_state["proxy_alert"]:
                    agent_state["proxy_alert"] = False
                    if prev_proxy_alert != False:
                        prev_proxy_alert = False
                        asyncio.create_task(room.local_participant.publish_data("proxy_alert_off", topic="proxy_status"))
                
                if prev_mouth_open is not None:
                    prev_mouth_open = None
                    asyncio.create_task(room.local_participant.publish_data("mouth_none", topic="mouth"))
            
            update_dashboard()

    except asyncio.CancelledError:
        pass
    except Exception as e:
        logger.error(f"❌ Error in video track processing: {e}")
    finally:
        await video_stream.aclose()
        logger.info(f"\n📹 [VIDEO] Stopped Lip cropper for {participant.identity}")


async def main():
    room_name = sys.argv[1] if len(sys.argv) > 1 else "default-room"

    print("\n======================================================")
    print(" 🛡️  LIVEKIT STANDALONE PROXY SPEAKER DETECTOR STARTED  ")
    print("========================================================")
    logger.info(f"Target Room: {room_name}")
    logger.info(f"Server URL:  {LIVEKIT_URL}")
    logger.info(f"API Key:     ...{LIVEKIT_API_KEY[-4:] if LIVEKIT_API_KEY else 'None'}")
    logger.info(f"API Secret:  ...{LIVEKIT_API_SECRET[-4:] if LIVEKIT_API_SECRET else 'None'}")
    print("========================================================\n")

    logger.info(f"Generating room token for room '{room_name}'...")
    token = (
        api.AccessToken(LIVEKIT_API_KEY, LIVEKIT_API_SECRET)
        .with_identity("proxy-speaker-vad-detector")
        .with_name("Proxy Detector Agent")
        .with_grants(
            api.VideoGrants(
                room_join=True,
                room=room_name,
            )
        )
        .to_jwt()
    )

    room = rtc.Room()

    @room.on("track_subscribed")
    def on_track_subscribed(
        track: rtc.Track,
        publication: rtc.TrackPublication,
        participant: rtc.RemoteParticipant,
    ):
        if track.kind == rtc.TrackKind.KIND_AUDIO:
            asyncio.create_task(handle_audio_track(room, track, publication, participant))
        elif track.kind == rtc.TrackKind.KIND_VIDEO:
            asyncio.create_task(handle_video_track(room, track, participant))

    @room.on("track_published")
    def on_track_published(
        publication: rtc.TrackPublication,
        participant: rtc.RemoteParticipant,
    ):
        kind_str = "AUDIO" if publication.kind == rtc.TrackKind.KIND_AUDIO else "VIDEO" if publication.kind == rtc.TrackKind.KIND_VIDEO else str(publication.kind)
        logger.info(f"\n📡 Event: Track {publication.sid} ({kind_str}) published by '{participant.identity}' (Subscribed: {publication.subscribed})")

    @room.on("track_muted")
    def on_track_muted(
        participant: rtc.RemoteParticipant,
        publication: rtc.TrackPublication,
    ):
        logger.info(f"\n🔇 Event: Track {publication.sid} of '{participant.identity}' was muted!")
        if publication.kind == rtc.TrackKind.KIND_AUDIO:
            agent_state["is_speaking"] = False
            agent_state["vad_prob"] = 0.0
            if publication.sid in active_audio_tracks:
                ts = active_audio_tracks[publication.sid]
                ts["is_speaking"] = False
                ts["speech_frames_count"] = 0
                ts["silence_frames_count"] = 0
            asyncio.create_task(room.local_participant.publish_data("silent", topic="vad"))
            update_dashboard()

    @room.on("track_unmuted")
    def on_track_unmuted(
        participant: rtc.RemoteParticipant,
        publication: rtc.TrackPublication,
    ):
        logger.info(f"\n🔊 Event: Track {publication.sid} of '{participant.identity}' was unmuted!")

    @room.on("participant_connected")
    def on_participant_connected(participant: rtc.RemoteParticipant):
        logger.info(f"\n👥 Event: Participant connected: '{participant.identity}'")

    @room.on("participant_disconnected")
    def on_participant_disconnected(participant: rtc.RemoteParticipant):
        logger.info(f"\n👥 Event: Participant disconnected: '{participant.identity}'")
        if agent_state["participant"] == participant.identity:
            agent_state["participant"] = "None"
            agent_state["is_speaking"] = False
            agent_state["face_detected"] = False
            agent_state["mouth_open"] = False
            agent_state["lip_movement"] = False
            agent_state["proxy_alert"] = False
            update_dashboard()

    logger.info(f"Connecting to room at {LIVEKIT_URL}...")
    try:
        await room.connect(LIVEKIT_URL, token)
        logger.info(f"Successfully connected to room: {room.name}")
        logger.info("Ready! Awaiting media tracks...")

        # Process any already active participants in the room
        for remote_participant in room.remote_participants.values():
            logger.info(f"🔍 Existing participant found: '{remote_participant.identity}'")
            for publication in remote_participant.tracks.values():
                if publication.subscribed and publication.track:
                    if publication.track.kind == rtc.TrackKind.KIND_AUDIO:
                        asyncio.create_task(handle_audio_track(room, publication.track, publication, remote_participant))
                    elif publication.track.kind == rtc.TrackKind.KIND_VIDEO:
                        asyncio.create_task(handle_video_track(room, publication.track, remote_participant))

        # Maintain infinite async connection loop
        while True:
            await asyncio.sleep(1)

    except asyncio.CancelledError:
        logger.info("\nShutdown requested...")
    except Exception as e:
        logger.error(f"\n❌ Error in LiveKit Client: {e}")
    finally:
        logger.info("\nDisconnecting from LiveKit room...")
        await room.disconnect()
        logger.info("Disconnected successfully.")


if __name__ == "__main__":
    try:
        asyncio.run(main())
    except KeyboardInterrupt:
        logger.info("\nKeyboardInterrupt received. Exiting.")
