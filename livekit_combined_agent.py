import asyncio
import os
import sys
import logging
import concurrent.futures
from collections import deque
from dotenv import load_dotenv
from livekit import api, rtc

# Thread pool for offloading heavy CPU work (MediaPipe FaceMesh) off the async event loop
# This prevents video processing from blocking audio VAD and causing perceived lag
_video_executor = concurrent.futures.ThreadPoolExecutor(max_workers=2, thread_name_prefix="mediapipe")

# Configure elegant logging
logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s [%(levelname)s] %(message)s",
    datefmt="%H:%M:%S",
)
logger = logging.getLogger("livekit-combined")

# Load environment variables
load_dotenv()

LIVEKIT_URL = os.getenv("LIVEKIT_URL") or os.getenv("LIVEKIT_API_URL")
LIVEKIT_API_KEY = os.getenv("LIVEKIT_API_KEY")
LIVEKIT_API_SECRET = os.getenv("LIVEKIT_API_SECRET")

if not all([LIVEKIT_URL, LIVEKIT_API_KEY, LIVEKIT_API_SECRET]):
    logger.error("Missing LiveKit environment variables in .env!")
    sys.exit(1)

# Real-time unified agent dashboard state
agent_state = {
    "is_speaking": False,
    "vad_prob": 0.0,
    "audio_frames": 0,
    "face_detected": False,
    "video_frames": 0,
    "crop_saved": False,
    "participant": "None",
    "mouth_open": False,
    "mouth_ratio": 0.0,
    "lip_movement": False,
    "proxy_alert": False,
    "rhythm_corr": 0.0,
    "rhythm_lag_ms": 0.0,
    "rhythm_status": "INSUFFICIENT_DATA",
    "rhythm_alert": False
}

# Shared participant detectors for cross-correlation rhythm mismatch analysis
detectors = {}

def get_detector_for_participant(identity):
    if identity not in detectors:
        from rhythm_detector import RhythmDetector
        detectors[identity] = RhythmDetector()
    return detectors[identity]

def update_dashboard():
    """
    Renders a unified, real-time dashboard line in the console to avoid 
    scrolling text and collision between asynchronous audio/video logs.
    """
    speaking_label = "🎙️ SPEAKING" if agent_state["is_speaking"] else "🔇 SILENT"
    face_label = "🟢 FACE" if agent_state["face_detected"] else "🔴 NO FACE"
    mouth_label = "👄 OPEN" if (agent_state["face_detected"] and agent_state["mouth_open"]) else "👄 CLOSED" if agent_state["face_detected"] else "👄 ---"
    
    # Alert state visualization
    alert_label = "⚠️  PROXY!" if agent_state["proxy_alert"] else "         "
    rhythm_label = "⚡ RHYTHM!" if agent_state["rhythm_alert"] else f"R: {agent_state['rhythm_corr']:.2f} L: {agent_state['rhythm_lag_ms']:+4.0f}ms ({agent_state['rhythm_status'][:4]})"
    movement_label = "🔄 MOVING" if agent_state["lip_movement"] else "⏸️  STILL"
    crop_label = "💾 CROP" if agent_state["crop_saved"] else "      "
    
    bar_length = int(agent_state["vad_prob"] * 10)
    bar = "█" * bar_length + "░" * (10 - bar_length)
    
    print(
        f"📊 [VAD: {agent_state['vad_prob']:.2f}] [{bar}] {speaking_label} (A-F: {agent_state['audio_frames']}) | "
        f"[{face_label} | {mouth_label} ({movement_label})] (V-F: {agent_state['video_frames']}) | "
        f"{rhythm_label} | {alert_label} | {crop_label} | Participant: '{agent_state['participant']}'",
        end="\r",
        flush=True
    )



# Global dictionary to track active audio track states by track.sid for thread-safe state resetting
active_audio_tracks = {}

async def handle_audio_track(room: rtc.Room, track: rtc.Track, publication: rtc.TrackPublication, participant: rtc.RemoteParticipant):
    """
    Handles an incoming remote audio track.
    Decodes raw WebRTC PCM frames, downsamples to 16kHz mono, buffers to exactly 512-sample chunks,
    and runs direct Silero VAD ONNX inference. Broadcasts speaking state to browser clients.
    """
    import numpy as np
    from livekit.plugins.silero.onnx_model import new_inference_session

    logger.info(f"🎙️ [AUDIO] Starting VAD subscriber for track {track.sid} of participant '{participant.identity}'")
    agent_state["participant"] = participant.identity
    
    try:
        # Load Silero VAD ONNX session directly
        sess = new_inference_session(force_cpu=True)
    except Exception as e:
        logger.error(f"Failed to load Silero VAD ONNX session: {e}")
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
    
    activation_threshold = 0.3
    deactivation_threshold = 0.2
    
    audio_buffer = np.array([], dtype=np.float32)

    # Read audio stream and automatically downsample to 16kHz mono in C++ layer
    audio_stream = rtc.AudioStream(track, sample_rate=16000, num_channels=1)
    
    frame_count = 0
    try:
        async for event in audio_stream:
            # If the publication is muted, reset state and skip processing
            if publication.muted:
                track_state["is_speaking"] = False
                agent_state["is_speaking"] = False
                agent_state["vad_prob"] = 0.0
                track_state["speech_frames_count"] = 0
                track_state["silence_frames_count"] = 0
                audio_buffer = np.array([], dtype=np.float32)
                update_dashboard()
                continue

            audio_frame = event.frame
            frame_count += 1
            agent_state["audio_frames"] = frame_count
            
            # Convert memoryview to 16-bit PCM numpy array
            pcm_data = np.frombuffer(audio_frame.data, dtype=np.int16)
            
            # Convert to float32 and multiply by 2.0x software pre-amplifier gain boost
            float_data = (pcm_data.astype(np.float32) / 32768.0) * 2.0
            float_data = np.clip(float_data, -1.0, 1.0)
            
            # Append to buffer
            audio_buffer = np.concatenate([audio_buffer, float_data])
            
            # Process all available 512-sample chunks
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
                
                # Format input array for ONNX: concatenate 64-sample context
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
                
                # Feed audio energy to rhythm detector
                import time
                audio_energy = float(np.mean(np.abs(chunk)))
                rhythm_det = get_detector_for_participant(participant.identity)
                rhythm_det.add_audio_sample(time.time(), audio_energy)
                
                # VAD state machine logic with hysteresis using shared track_state
                if track_state["is_speaking"]:
                    if prob < deactivation_threshold:
                        track_state["silence_frames_count"] += 1
                    else:
                        track_state["silence_frames_count"] = 0
                    
                    if track_state["silence_frames_count"] >= 20: # Extended hold-over to bridge slow gaps
                        track_state["is_speaking"] = False
                        agent_state["is_speaking"] = False
                        # Broadcast silent state to browser clients
                        asyncio.create_task(room.local_participant.publish_data("silent", topic="vad"))
                else:
                    if prob > activation_threshold:
                        track_state["speech_frames_count"] += 1
                    else:
                        track_state["speech_frames_count"] = 0
                    
                    if track_state["speech_frames_count"] >= 3: # Faster activation trigger
                        track_state["is_speaking"] = True
                        agent_state["is_speaking"] = True
                        # Broadcast speaking state to browser clients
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
        logger.info(f"🎙️ [AUDIO] Stopped VAD processor for {participant.identity}")


async def handle_video_track(room: rtc.Room, track: rtc.Track, participant: rtc.RemoteParticipant):
    """
    Handles an incoming remote video track.
    Subscribes to raw RGB24 frames, converts them into OpenCV BGR format, crops
    the active speaker's lip/mouth area, and updates the dashboard. Saves a sample image.
    """
    import numpy as np
    import cv2
    from lip_detection import LipDetector

    logger.info(f"📹 [VIDEO] Starting Face Mesh/Lip cropper for track {track.sid} of participant '{participant.identity}'")
    agent_state["participant"] = participant.identity

    # Initialize Stage 2 LipDetector
    try:
        detector = LipDetector(target_size=(112, 112), padding_factor=1.4)
    except Exception as e:
        logger.error(f"Failed to initialize LipDetector: {e}")
        return

    # Subscribe to RGB24 format directly - LiveKit SDK processes conversion in C++
    video_stream = rtc.VideoStream(track, format=rtc.VideoBufferType.RGB24)

    ratio_history = deque(maxlen=20) # Approx 0.7s sliding window at 30fps
    prev_mouth_open = None
    prev_proxy_alert = None
    prev_rhythm_alert = None
    sustained_alert_counter = 0
    sustained_rhythm_counter = 0
    frame_count = 0
    try:
        loop = asyncio.get_event_loop()
        async for event in video_stream:
            video_frame = event.frame
            frame_count += 1
            agent_state["video_frames"] = frame_count

            # Skip every other frame to halve CPU load.
            # At 30fps input this gives ~15fps effective processing — more than
            # enough for real-time mouth/lip detection without the queue backlog.
            if frame_count % 2 == 0:
                continue

            # Convert memoryview to a flat uint8 numpy array
            arr = np.frombuffer(video_frame.data, dtype=np.uint8)
            
            # Reshape to 3-channel RGB image
            rgb_img = arr.reshape((video_frame.height, video_frame.width, 3))
            
            # Convert to BGR format required by OpenCV & MediaPipe
            bgr_img = cv2.cvtColor(rgb_img, cv2.COLOR_RGB2BGR)
            
            # Run MediaPipe FaceMesh in the thread pool so it does NOT block
            # the async event loop. This is the primary cause of the lag —
            # face_mesh.process() takes ~20-40ms on CPU and was starving the
            # audio VAD and other coroutines of execution time.
            lip_crop = await loop.run_in_executor(
                _video_executor, detector.get_lip_crop, bgr_img
            )
            
            if lip_crop is not None:
                agent_state["face_detected"] = True
                agent_state["mouth_open"] = detector.last_mouth_open
                agent_state["mouth_ratio"] = detector.last_ratio
                
                # Append ratio to sliding window history
                ratio_history.append(detector.last_ratio)
                
                # Measure lip movement range over the window
                # Raised from 0.015 to 0.030 — MediaPipe jitter on a still face
                # routinely fluctuates > 0.015 producing false MOVING readings
                if len(ratio_history) >= 10:
                    lip_range = max(ratio_history) - min(ratio_history)
                    lip_movement = (lip_range > 0.030)
                else:
                    lip_movement = True # Default true during startup window
                
                agent_state["lip_movement"] = lip_movement
                
                # ------------------------------------------
                # RHYTHM & SYNC LAG ALERTS ENGINE
                # ------------------------------------------
                import time
                curr_t = time.time()
                rhythm_det = get_detector_for_participant(participant.identity)
                rhythm_det.add_video_sample(curr_t, detector.last_ratio)
                
                analysis = rhythm_det.analyze(curr_t)
                agent_state["rhythm_corr"] = analysis.get("max_corr", 0.0)
                agent_state["rhythm_lag_ms"] = analysis.get("best_lag_ms", 0.0)
                agent_state["rhythm_status"] = analysis.get("status", "INSUFFICIENT_DATA")
                
                is_speaking = agent_state["is_speaking"]
                mouth_open = agent_state["mouth_open"]  # ratio > 0.08
                rhythm_status = analysis.get("status", "INSUFFICIENT_DATA")
                
                # Only check rhythm sync when user is actively speaking and lips are moving
                if is_speaking and lip_movement and rhythm_status in ["RHYTHM_MISMATCH", "SYNC_LAG"]:
                    sustained_rhythm_counter += 1
                else:
                    sustained_rhythm_counter = max(0, sustained_rhythm_counter - 1)
                
                # Trigger rhythm alert if mismatch/lag is sustained for 10 consecutive frames
                rhythm_alert = (sustained_rhythm_counter >= 10)
                agent_state["rhythm_alert"] = rhythm_alert
                
                # Publish rhythm status events on change
                if rhythm_alert != prev_rhythm_alert:
                    prev_rhythm_alert = rhythm_alert
                    if rhythm_alert:
                        payload = f"rhythm_alert_on:{rhythm_status}:{analysis.get('max_corr', 0.0):.2f}:{analysis.get('best_lag_ms', 0.0):.0f}"
                    else:
                        payload = "rhythm_alert_off"
                    asyncio.create_task(room.local_participant.publish_data(payload, topic="rhythm_status"))
                
                # Periodically publish raw rhythm stats for browser UI monitoring
                if frame_count % 15 == 0:
                    payload = f"rhythm_stats:{rhythm_status}:{analysis.get('max_corr', 0.0):.2f}:{analysis.get('best_lag_ms', 0.0):.0f}"
                    asyncio.create_task(room.local_participant.publish_data(payload, topic="rhythm_status"))

                # ------------------------------------------
                # PROXY SPEAKER RULES ENGINE (STILL LIPS / CLOSED MOUTH)
                # Two reliable proxy signals (either one can trigger):
                # 1. VAD hears voice but mouth never opens (primary — most reliable)
                # 2. VAD hears voice but lip range is too small (secondary — backup)
                # ------------------------------------------
                proxy_condition = is_speaking and (not mouth_open or not lip_movement)
                if proxy_condition:
                    sustained_alert_counter += 1
                else:
                    sustained_alert_counter = max(0, sustained_alert_counter - 1)
                
                # Trigger proxy alarm if mismatch is sustained for 8 consecutive frames
                proxy_alert = (sustained_alert_counter >= 8)
                agent_state["proxy_alert"] = proxy_alert
                
                # Publish proxy status events on change
                if proxy_alert != prev_proxy_alert:
                    prev_proxy_alert = proxy_alert
                    payload = "proxy_alert_on" if proxy_alert else "proxy_alert_off"
                    asyncio.create_task(room.local_participant.publish_data(payload, topic="proxy_status"))
                
                # Check for state changes to publish data packets efficiently
                if detector.last_mouth_open != prev_mouth_open:
                    prev_mouth_open = detector.last_mouth_open
                    payload = "mouth_open" if detector.last_mouth_open else "mouth_closed"
                    asyncio.create_task(room.local_participant.publish_data(payload, topic="mouth"))
                
                # Periodically save a visual verification sample to disk
                # Saving every 30 frames keeps the file updated in real-time
                if frame_count % 30 == 0:
                    cv2.imwrite("lips_crop.jpg", lip_crop)
                    agent_state["crop_saved"] = True
            else:
                agent_state["face_detected"] = False
                agent_state["mouth_open"] = False
                agent_state["mouth_ratio"] = 0.0
                agent_state["lip_movement"] = False
                agent_state["crop_saved"] = False
                ratio_history.clear()
                sustained_alert_counter = 0
                sustained_rhythm_counter = 0
                
                # Turn off proxy alert if face is lost
                if agent_state["proxy_alert"]:
                    agent_state["proxy_alert"] = False
                    if prev_proxy_alert != False:
                        prev_proxy_alert = False
                        asyncio.create_task(room.local_participant.publish_data("proxy_alert_off", topic="proxy_status"))
                
                # Turn off rhythm alert if face is lost
                if agent_state["rhythm_alert"]:
                    agent_state["rhythm_alert"] = False
                    if prev_rhythm_alert != False:
                        prev_rhythm_alert = False
                        asyncio.create_task(room.local_participant.publish_data("rhythm_alert_off", topic="rhythm_status"))
                
                # Publish face loss event
                if prev_mouth_open is not None:
                    prev_mouth_open = None
                    asyncio.create_task(room.local_participant.publish_data("mouth_none", topic="mouth"))
            
            update_dashboard()

    except asyncio.CancelledError:
        pass
    except Exception as e:
        logger.error(f"Error in video track processing: {e}")
    finally:
        await video_stream.aclose()
        logger.info(f"📹 [VIDEO] Stopped Face Mesh/Lip cropper for {participant.identity}")


async def main():
    room_name = sys.argv[1] if len(sys.argv) > 1 else "default-room"

    logger.info("====================================================")
    logger.info("  LiveKit Combined Audio/Video Agent (Stage 1 & 2)  ")
    logger.info("====================================================")
    logger.info(f"Target Room: {room_name}")
    logger.info(f"Server URL:  {LIVEKIT_URL}")
    logger.info(f"API Key:     ...{LIVEKIT_API_KEY[-4:] if LIVEKIT_API_KEY else 'None'}")
    logger.info(f"API Secret:  ...{LIVEKIT_API_SECRET[-4:] if LIVEKIT_API_SECRET else 'None'}")
    logger.info("====================================================")

    logger.info(f"Generating access token for room '{room_name}'...")
    token = (
        api.AccessToken(LIVEKIT_API_KEY, LIVEKIT_API_SECRET)
        .with_identity("proxy-speaker-vad-detector")
        .with_name("VAD & Lip Agent")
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
        kind_str = "AUDIO" if track.kind == rtc.TrackKind.KIND_AUDIO else "VIDEO" if track.kind == rtc.TrackKind.KIND_VIDEO else str(track.kind)
        logger.info(f"🔌 Event: track_subscribed - Track: {track.sid} ({kind_str}) from participant '{participant.identity}'")
        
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
        logger.info(f"📡 Event: track_published - Track: {publication.sid} ({kind_str}) published by '{participant.identity}' (Subscribed: {publication.subscribed})")

    @room.on("track_unsubscribed")
    def on_track_unsubscribed(
        track: rtc.Track,
        publication: rtc.TrackPublication,
        participant: rtc.RemoteParticipant,
    ):
        logger.info(f"🔌 Event: track_unsubscribed - Track {track.sid} of '{participant.identity}'")

    @room.on("track_muted")
    def on_track_muted(
        participant: rtc.RemoteParticipant,
        publication: rtc.TrackPublication,
    ):
        logger.info(f"🔇 Event: Track {publication.sid} of '{participant.identity}' was muted!")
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
        logger.info(f"🔊 Event: Track {publication.sid} of '{participant.identity}' was unmuted!")

    @room.on("participant_connected")
    def on_participant_connected(participant: rtc.RemoteParticipant):
        logger.info(f"👥 Event: participant_connected - '{participant.identity}' connected!")

    @room.on("participant_disconnected")
    def on_participant_disconnected(participant: rtc.RemoteParticipant):
        logger.info(f"👥 Event: participant_disconnected - '{participant.identity}' left!")

    logger.info(f"Connecting to room at {LIVEKIT_URL}...")
    try:
        await room.connect(LIVEKIT_URL, token)
        logger.info(f"Successfully connected to room: {room.name}")
        logger.info(f"Agent Participant identity: {room.local_participant.identity}")
        
        # Check if there are already active participants in the room
        for remote_participant in room.remote_participants.values():
            logger.info(f"🔍 Existing participant found in room: '{remote_participant.identity}'")
            for publication in remote_participant.tracks.values():
                pub_kind_str = "AUDIO" if publication.kind == rtc.TrackKind.KIND_AUDIO else "VIDEO" if publication.kind == rtc.TrackKind.KIND_VIDEO else str(publication.kind)
                logger.info(f"  └─ Track publication: {publication.sid} ({pub_kind_str}) | Subscribed: {publication.subscribed}")
                
                if publication.subscribed and publication.track:
                    if publication.track.kind == rtc.TrackKind.KIND_AUDIO:
                        asyncio.create_task(handle_audio_track(room, publication.track, publication, remote_participant))
                    elif publication.track.kind == rtc.TrackKind.KIND_VIDEO:
                        asyncio.create_task(handle_video_track(room, publication.track, remote_participant))

        # Keep running indefinitely
        while True:
            await asyncio.sleep(1)
            
    except asyncio.CancelledError:
        logger.info("Shutdown requested...")
    except Exception as e:
        logger.error(f"Error in LiveKit Combined Client: {e}")
    finally:
        logger.info("Disconnecting from room...")
        await room.disconnect()
        logger.info("Disconnected successfully.")


if __name__ == "__main__":
    try:
        asyncio.run(main())
    except KeyboardInterrupt:
        logger.info("KeyboardInterrupt: exiting.")
        print()
