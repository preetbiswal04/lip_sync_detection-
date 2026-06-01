import asyncio
import os
import sys
import logging
import time
from collections import deque
from dotenv import load_dotenv
from livekit import api, rtc
import numpy as np
import cv2

# Add TalkNet-ASD to sys.path
CURRENT_DIR = os.path.dirname(os.path.abspath(__file__))
TALKNET_DIR = os.path.join(CURRENT_DIR, "TalkNet-ASD")
if TALKNET_DIR not in sys.path:
    sys.path.insert(0, TALKNET_DIR)

from talknet_rhythm_detector import TalkNetDetector
from lip_detection import LipDetector

# Configure logging
logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s [%(levelname)s] %(message)s",
    datefmt="%H:%M:%S",
)
logger = logging.getLogger("livekit-talknet-agent")

# Load environment variables
load_dotenv()

LIVEKIT_URL = os.getenv("LIVEKIT_URL") or os.getenv("LIVEKIT_API_URL")
LIVEKIT_API_KEY = os.getenv("LIVEKIT_API_KEY")
LIVEKIT_API_SECRET = os.getenv("LIVEKIT_API_SECRET")

if not all([LIVEKIT_URL, LIVEKIT_API_KEY, LIVEKIT_API_SECRET]):
    logger.error("Missing LiveKit environment variables in .env!")
    sys.exit(1)

# Global TalkNet Agent Dashboard State
agent_state = {
    "vad_prob": 0.0,
    "is_speaking_vad": False,
    "audio_frames": 0,
    "face_detected": False,
    "video_frames": 0,
    "talknet_score": -99.0,
    "talknet_prob": 0.0,
    "talknet_speaking": False,
    "proxy_alert": False,
    "status": "CALIBRATING",
    "participant": "None"
}

# Thread-safe sliding buffers for deep learning sync
# TalkNet runs inference over the last 1.0 second window
video_frames_buffer = deque(maxlen=25)       # Grayscale 112x112 crops
audio_samples_buffer = deque(maxlen=16000)   # Raw audio samples at 16kHz mono

# Shared instances
talknet_detector = None
lip_detector = None

def update_dashboard():
    """
    Renders a real-time console dashboard for the TalkNet active speaker system.
    """
    speaking_label = "🎙️ VOICE" if agent_state["is_speaking_vad"] else "🔇 SILENT"
    face_label = "🟢 FACE DETECTED" if agent_state["face_detected"] else "🔴 NO FACE"
    
    # TalkNet metric formatting
    if agent_state["face_detected"]:
        talknet_label = f"🎯 TALKNET: {agent_state['talknet_prob']*100:5.1f}% (Logit: {agent_state['talknet_score']:+4.1f})"
    else:
        talknet_label = "🎯 TALKNET: --- % (Logit: ----.-)"
        
    # Alert state visualization
    if agent_state["proxy_alert"]:
        alert_label = "⚠️⚠️⚠️ PROXY DETECTED! ⚠️⚠️⚠️"
    elif agent_state["face_detected"] and agent_state["talknet_speaking"] and agent_state["is_speaking_vad"]:
        alert_label = "✅ REAL SPEAKER ACTIVE"
    elif agent_state["face_detected"] and not agent_state["talknet_speaking"] and agent_state["is_speaking_vad"]:
        alert_label = "⚠️  PROXY SUSPECT (Lips Still)"
    else:
        alert_label = "ℹ️  STANDBY"
        
    bar_length = int(agent_state["vad_prob"] * 10)
    bar = "█" * bar_length + "░" * (10 - bar_length)
    
    print(
        f"📊 [VAD: {agent_state['vad_prob']:.2f}] [{bar}] {speaking_label} (A-F: {agent_state['audio_frames']}) | "
        f"[{face_label}] (V-F: {agent_state['video_frames']}) | "
        f"{talknet_label} | {alert_label} | Part: '{agent_state['participant']}'",
        end="\r",
        flush=True
    )

async def handle_audio_track(room: rtc.Room, track: rtc.Track, participant: rtc.RemoteParticipant):
    """
    Decodes remote WebRTC PCM audio, feeds Silero VAD, and loads raw samples to the sliding buffer.
    """
    from livekit.plugins.silero.onnx_model import new_inference_session

    logger.info(f"🎙️ [AUDIO] Subscribing to audio track {track.sid} for participant '{participant.identity}'")
    agent_state["participant"] = participant.identity
    
    try:
        sess = new_inference_session(force_cpu=True)
    except Exception as e:
        logger.error(f"Failed to load Silero VAD ONNX: {e}")
        return

    context = np.zeros((1, 64), dtype=np.float32)
    state = np.zeros((2, 1, 128), dtype=np.float32)
    sr = np.array(16000, dtype=np.int64)

    is_speaking = False
    speech_frames_count = 0
    silence_frames_count = 0
    activation_threshold = 0.30
    deactivation_threshold = 0.20
    
    audio_buffer = np.array([], dtype=np.float32)

    # Automatically downsample to 16kHz mono in C++ layer
    audio_stream = rtc.AudioStream(track, sample_rate=16000, num_channels=1)
    frame_count = 0
    
    try:
        async for event in audio_stream:
            audio_frame = event.frame
            frame_count += 1
            agent_state["audio_frames"] = frame_count
            
            # Convert 16-bit PCM buffer to numpy array
            pcm_data = np.frombuffer(audio_frame.data, dtype=np.int16)
            
            # Convert to float32 and apply software pre-amplifier gain boost (2.0x)
            float_data = (pcm_data.astype(np.float32) / 32768.0) * 2.0
            float_data = np.clip(float_data, -1.0, 1.0)
            
            # Load raw boosted samples to sliding buffer
            for sample in float_data:
                audio_samples_buffer.append(sample)
            
            # Process Silero VAD in 512-sample chunks
            audio_buffer = np.concatenate([audio_buffer, float_data])
            while len(audio_buffer) >= 512:
                chunk = audio_buffer[:512]
                audio_buffer = audio_buffer[512:]
                
                input_audio = np.concatenate([context[0], chunk]).reshape(1, -1).astype(np.float32)
                ort_inputs = {"input": input_audio, "state": state, "sr": sr}
                
                out, new_state = sess.run(None, ort_inputs)
                state = new_state.copy()
                context = input_audio[:, -64:].copy()
                
                prob = float(out.item())
                agent_state["vad_prob"] = prob
                
                # Silero VAD state validation logic
                if prob > activation_threshold:
                    speech_frames_count += 1
                    silence_frames_count = 0
                    if not is_speaking and speech_frames_count >= 3:
                        is_speaking = True
                        agent_state["is_speaking_vad"] = True
                        # Broadcast speaking state to browser clients
                        asyncio.create_task(room.local_participant.publish_data("speaking", topic="vad"))
                else:
                    silence_frames_count += 1
                    speech_frames_count = 0
                    if is_speaking and silence_frames_count >= 20:
                        is_speaking = False
                        agent_state["is_speaking_vad"] = False
                        # Broadcast silent state to browser clients
                        asyncio.create_task(room.local_participant.publish_data("silent", topic="vad"))
                        
                update_dashboard()
                
    except asyncio.CancelledError:
        pass
    finally:
        await audio_stream.aclose()
        logger.info(f"🎙️ [AUDIO] Stopped VAD/Audio processing for {participant.identity}")

async def handle_video_track(room: rtc.Room, track: rtc.Track, participant: rtc.RemoteParticipant):
    """
    Subscribes to remote RGB24 video, detects face crops, feeds the sliding buffer,
    and coordinates CPU TalkNet model evaluation in a separate thread.
    """
    logger.info(f"📹 [VIDEO] Subscribing to video track {track.sid} for participant '{participant.identity}'")
    agent_state["participant"] = participant.identity
    
    # Initialize LipDetector
    global lip_detector, talknet_detector
    try:
        lip_detector = LipDetector(target_size=(112, 112), padding_factor=1.4)
    except Exception as e:
        logger.error(f"Failed to initialize LipDetector: {e}")
        return

    # Subscribe to RGB24 format directly
    video_stream = rtc.VideoStream(track, format=rtc.VideoBufferType.RGB24)
    
    frame_count = 0
    sustained_mismatch_counter = 0
    prev_mouth_open = None
    prev_proxy_alert = False
    prev_rhythm_alert = False
    missed_face_frames = 0
    last_known_crop = None
    
    try:
        async for event in video_stream:
            video_frame = event.frame
            frame_count += 1
            agent_state["video_frames"] = frame_count
            
            # Convert memoryview to RGB image
            arr = np.frombuffer(video_frame.data, dtype=np.uint8)
            rgb_img = arr.reshape((video_frame.height, video_frame.width, 3))
            
            # Convert to BGR format for OpenCV and MediaPipe
            bgr_img = cv2.cvtColor(rgb_img, cv2.COLOR_RGB2BGR)
            
            # Extract 112x112 mouth crop
            lip_crop = lip_detector.get_lip_crop(bgr_img)
            
            if lip_crop is not None:
                agent_state["face_detected"] = True
                missed_face_frames = 0
                
                # Convert to grayscale for TalkNet
                gray_crop = cv2.cvtColor(lip_crop, cv2.COLOR_BGR2GRAY)
                video_frames_buffer.append(gray_crop)
                last_known_crop = gray_crop
                
                # Check for mouth state changes and publish
                mouth_open = lip_detector.last_mouth_open
                if mouth_open != prev_mouth_open:
                    prev_mouth_open = mouth_open
                    payload = "mouth_open" if mouth_open else "mouth_closed"
                    asyncio.create_task(room.local_participant.publish_data(payload, topic="mouth"))
                
                # Run TalkNet evaluation every 10 frames to optimize CPU usage
                # We need a complete 1.0 second sliding window (25 frames and 16,000 samples)
                if frame_count % 10 == 0 and len(video_frames_buffer) >= 25 and len(audio_samples_buffer) >= 16000:
                    
                    # Snapshot the sliding window slices
                    # Deques are sliced into standard lists
                    face_frames_slice = list(video_frames_buffer)[-25:]
                    audio_samples_slice = np.array(list(audio_samples_buffer)[-16000:], dtype=np.float32)
                    
                    # Evaluate TalkNet model in a separate thread to prevent blocking the async loop!
                    talknet_results = await asyncio.to_thread(
                        talknet_detector.predict, 
                        face_frames_slice, 
                        audio_samples_slice
                    )
                    
                    # Update TalkNet metrics based on the current frame (index 24)
                    if talknet_results and len(talknet_results["scores"]) > 0:
                        curr_score = talknet_results["scores"][-1]
                        curr_prob = talknet_results["probs"][-1]
                        curr_speaking = talknet_results["speaking"][-1]
                        
                        agent_state["talknet_score"] = curr_score
                        agent_state["talknet_prob"] = curr_prob
                        agent_state["talknet_speaking"] = curr_speaking
                        
                        # ----------------------------------------------------
                        # ADVANCED DEEP LEARNING PROXY SPEAKS ALARM RULES
                        # ----------------------------------------------------
                        is_speaking_vad = agent_state["is_speaking_vad"]
                        
                        # If human speech is detected in VAD, but TalkNet says the face is not speaking
                        if is_speaking_vad and not curr_speaking:
                            sustained_mismatch_counter += 1
                        else:
                            sustained_mismatch_counter = max(0, sustained_mismatch_counter - 1)
                        
                        # Trigger alert if active mismatch is sustained for 2 evaluations (~0.6s)
                        proxy_alert = (sustained_mismatch_counter >= 2)
                        agent_state["proxy_alert"] = proxy_alert
                        agent_state["status"] = "ACTIVE"
                        
                        # Publish alerts and stats via LiveKit Data Channel
                        if proxy_alert != prev_proxy_alert:
                            prev_proxy_alert = proxy_alert
                            payload = "proxy_alert_on" if proxy_alert else "proxy_alert_off"
                            asyncio.create_task(room.local_participant.publish_data(payload, topic="proxy_status"))
                            
                        if proxy_alert != prev_rhythm_alert:
                            prev_rhythm_alert = proxy_alert
                            if proxy_alert:
                                payload = f"rhythm_alert_on:RHYTHM_MISMATCH:{curr_prob:.2f}:0"
                            else:
                                payload = "rhythm_alert_off"
                            asyncio.create_task(room.local_participant.publish_data(payload, topic="rhythm_status"))
                        
                        # Broadcast raw metrics periodically to update the browser UI stats badge
                        if frame_count % 15 == 0:
                            status_str = "RHYTHM_MISMATCH" if proxy_alert else "OK"
                            payload = f"rhythm_stats:{status_str}:{curr_prob:.2f}:0"
                            asyncio.create_task(room.local_participant.publish_data(payload, topic="rhythm_status"))
            else:
                missed_face_frames += 1
                if missed_face_frames > 15:
                    agent_state["face_detected"] = False
                    agent_state["talknet_score"] = -99.0
                    agent_state["talknet_prob"] = 0.0
                    agent_state["talknet_speaking"] = False
                    video_frames_buffer.clear()
                    sustained_mismatch_counter = 0
                    
                    if agent_state["proxy_alert"]:
                        agent_state["proxy_alert"] = False
                        if prev_proxy_alert != False:
                            prev_proxy_alert = False
                            asyncio.create_task(room.local_participant.publish_data("proxy_alert_off", topic="proxy_status"))
                            
                    if agent_state.get("rhythm_alert", False) or prev_rhythm_alert:
                        prev_rhythm_alert = False
                        asyncio.create_task(room.local_participant.publish_data("rhythm_alert_off", topic="rhythm_status"))
                            
                    if prev_mouth_open is not None:
                        prev_mouth_open = None
                        asyncio.create_task(room.local_participant.publish_data("mouth_none", topic="mouth"))
                else:
                    # Pad with last known crop to bridge temporary tracking drops
                    if last_known_crop is not None:
                        video_frames_buffer.append(last_known_crop)
                        
            update_dashboard()
            
    except asyncio.CancelledError:
        pass
    except Exception as e:
        logger.error(f"Error in video track processing: {e}")
    finally:
        await video_stream.aclose()
        logger.info(f"📹 [VIDEO] Stopped Face/Video processing for {participant.identity}")

async def main():
    room_name = sys.argv[1] if len(sys.argv) > 1 else "preet6907"

    logger.info("====================================================")
    logger.info("   Standalone TalkNet-ASD LiveKit Agent (Stage 6)   ")
    logger.info("====================================================")
    logger.info(f"Target Room: {room_name}")
    logger.info(f"Server URL:  {LIVEKIT_URL}")
    logger.info(f"API Key:     ...{LIVEKIT_API_KEY[-4:] if LIVEKIT_API_KEY else 'None'}")
    logger.info(f"API Secret:  ...{LIVEKIT_API_SECRET[-4:] if LIVEKIT_API_SECRET else 'None'}")
    logger.info("====================================================")

    # Initialize TalkNet Detector wrapper
    global talknet_detector
    try:
        talknet_detector = TalkNetDetector()
    except Exception as e:
        logger.error(f"FAILED to initialize TalkNetDetector: {e}")
        return

    logger.info(f"Generating access token for room '{room_name}'...")
    token = (
        api.AccessToken(LIVEKIT_API_KEY, LIVEKIT_API_SECRET)
        .with_identity("proxy-speaker-vad-detector")
        .with_name("TalkNet Agent")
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
    def on_track_subscribed(track: rtc.Track, publication: rtc.TrackPublication, participant: rtc.RemoteParticipant):
        if track.kind == rtc.TrackKind.KIND_AUDIO:
            asyncio.create_task(handle_audio_track(room, track, participant))
        elif track.kind == rtc.TrackKind.KIND_VIDEO:
            asyncio.create_task(handle_video_track(room, track, participant))

    @room.on("track_published")
    def on_track_published(publication: rtc.TrackPublication, participant: rtc.RemoteParticipant):
        logger.info(f"📡 Remote track published: {publication.sid} by '{participant.identity}' (Subscribed: {publication.subscribed})")

    @room.on("participant_connected")
    def on_participant_connected(participant: rtc.RemoteParticipant):
        logger.info(f"👥 Participant connected: '{participant.identity}'")

    @room.on("participant_disconnected")
    def on_participant_disconnected(participant: rtc.RemoteParticipant):
        logger.info(f"👥 Participant disconnected: '{participant.identity}'")

    logger.info(f"Connecting to room at {LIVEKIT_URL}...")
    try:
        await room.connect(LIVEKIT_URL, token)
        logger.info(f"Successfully connected to room: {room.name}")
        
        # Handle already subscribed tracks upon entry
        for remote_participant in room.remote_participants.values():
            logger.info(f"🔍 Existing participant in room: '{remote_participant.identity}'")
            for publication in remote_participant.tracks.values():
                if publication.subscribed and publication.track:
                    if publication.track.kind == rtc.TrackKind.KIND_AUDIO:
                        asyncio.create_task(handle_audio_track(room, publication.track, remote_participant))
                    elif publication.track.kind == rtc.TrackKind.KIND_VIDEO:
                        asyncio.create_task(handle_video_track(room, publication.track, remote_participant))

        # Keep running indefinitely
        while True:
            await asyncio.sleep(1)
            
    except asyncio.CancelledError:
        logger.info("Shutdown requested...")
    except Exception as e:
        logger.error(f"Error in TalkNet LiveAgent: {e}")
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
