import asyncio
import os
import sys
import logging
from dotenv import load_dotenv
from livekit import api, rtc
from livekit.plugins import silero

# Configure elegant logging
logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s [%(levelname)s] %(message)s",
    datefmt="%H:%M:%S",
)
logger = logging.getLogger("livekit-vad")

# Load environment variables
load_dotenv()

LIVEKIT_URL = os.getenv("LIVEKIT_URL") or os.getenv("LIVEKIT_API_URL")
LIVEKIT_API_KEY = os.getenv("LIVEKIT_API_KEY")
LIVEKIT_API_SECRET = os.getenv("LIVEKIT_API_SECRET")

if not all([LIVEKIT_URL, LIVEKIT_API_KEY, LIVEKIT_API_SECRET]):
    logger.error("Missing LiveKit environment variables in .env!")
    sys.exit(1)


# Global dictionary to track active audio track states by track.sid for thread-safe state resetting
active_audio_tracks = {}

async def handle_audio_track(room: rtc.Room, track: rtc.Track, publication: rtc.TrackPublication, participant: rtc.RemoteParticipant):
    """
    Handles an incoming remote audio track.
    Decodes the raw WebRTC PCM frames, downsamples to 16kHz mono, buffers to exactly 512-sample chunks,
    and runs direct Silero VAD ONNX inference on the chunks.
    Broadcats speaking state updates to browser clients in real time.
    """
    import numpy as np
    from livekit.plugins.silero.onnx_model import new_inference_session

    logger.info(f"Initializing direct Silero VAD ONNX Session for track {track.sid} of participant '{participant.identity}'")
    
    try:
        # Load the Silero VAD session directly (verified to work perfectly on this machine)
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
    
    # We will accumulate incoming samples in a float32 numpy buffer
    audio_buffer = np.array([], dtype=np.float32)

    # Read from track audio stream and automatically downsample to 16kHz mono
    audio_stream = rtc.AudioStream(track, sample_rate=16000, num_channels=1)
    logger.info(f"AudioStream created, waiting for frames from {participant.identity}...")
    
    frame_count = 0
    try:
        async for event in audio_stream:
            # If the publication is muted, reset state and skip processing
            if publication.muted:
                track_state["is_speaking"] = False
                track_state["speech_frames_count"] = 0
                track_state["silence_frames_count"] = 0
                audio_buffer = np.array([], dtype=np.float32)
                continue

            audio_frame = event.frame
            frame_count += 1
            if frame_count == 1:
                logger.info(f"🎙️ First audio frame received from participant '{participant.identity}'!")
            
            # 1. Convert memoryview to 16-bit PCM numpy array
            pcm_data = np.frombuffer(audio_frame.data, dtype=np.int16)
            
            # 2. Normalize to float32 between -1.0 and 1.0 and apply 2.0x software boost
            float_data = (pcm_data.astype(np.float32) / 32768.0) * 2.0
            float_data = np.clip(float_data, -1.0, 1.0)
            
            # Compute amplitude stats for live diagnostics
            rms = float(np.sqrt(np.mean(float_data**2))) if len(float_data) > 0 else 0.0
            max_val = float(np.max(np.abs(float_data))) if len(float_data) > 0 else 0.0

            # 3. Append to our audio buffer
            audio_buffer = np.concatenate([audio_buffer, float_data])
            
            # 4. Process all available 512-sample (32ms) chunks
            while len(audio_buffer) >= 512:
                # Double-check publication mute status inside inner loop
                if publication.muted:
                    track_state["is_speaking"] = False
                    track_state["speech_frames_count"] = 0
                    track_state["silence_frames_count"] = 0
                    audio_buffer = np.array([], dtype=np.float32)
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
                
                # VAD state machine logic with hysteresis using shared track_state
                if track_state["is_speaking"]:
                    if prob < deactivation_threshold:
                        track_state["silence_frames_count"] += 1
                    else:
                        track_state["silence_frames_count"] = 0
                    
                    if track_state["silence_frames_count"] >= 15: # Graceful silence deactivation
                        track_state["is_speaking"] = False
                        print(f"🔇 [SPEECH END] Participant '{participant.identity}' stopped speaking.\n")
                        # Broadcast silent state to browser clients
                        asyncio.create_task(room.local_participant.publish_data("silent", topic="vad"))
                else:
                    if prob > activation_threshold:
                        track_state["speech_frames_count"] += 1
                    else:
                        track_state["speech_frames_count"] = 0
                    
                    if track_state["speech_frames_count"] >= 3: # Fast voice activation
                        track_state["is_speaking"] = True
                        print(f"\n🎙️  [SPEECH START] Participant '{participant.identity}' started speaking!")
                        # Broadcast speaking state to browser clients
                        asyncio.create_task(room.local_participant.publish_data("speaking", topic="vad"))
                
                # Render real-time console VAD probability bar with RMS and MAX
                bar_length = int(prob * 20)
                bar = "█" * bar_length + "░" * (20 - bar_length)
                speaking_label = "SPEAKING" if track_state["is_speaking"] else "SILENT"
                print(
                    f"📊 [VAD prob={prob:.3f}] [RMS={rms:.4f} | MAX={max_val:.4f}] [{bar}] {speaking_label} | frames={frame_count}",
                    end="\r",
                    flush=True
                )
                
    except asyncio.CancelledError:
        pass
    finally:
        await audio_stream.aclose()
        if track_state["is_speaking"]:
            track_state["is_speaking"] = False
            asyncio.create_task(room.local_participant.publish_data("silent", topic="vad"))
        # Clean up global registry
        if track.sid in active_audio_tracks:
            del active_audio_tracks[track.sid]
        logger.info(f"Stopped audio track VAD processor for {participant.identity}")


async def main():
    room_name = sys.argv[1] if len(sys.argv) > 1 else "default-room"

    logger.info("==========================================")
    logger.info("  LiveKit VAD Agent Startup Diagnostics   ")
    logger.info("==========================================")
    logger.info(f"Target Room: {room_name}")
    logger.info(f"Server URL:  {LIVEKIT_URL}")
    logger.info(f"API Key:     ...{LIVEKIT_API_KEY[-4:] if LIVEKIT_API_KEY else 'None'}")
    logger.info(f"API Secret:  ...{LIVEKIT_API_SECRET[-4:] if LIVEKIT_API_SECRET else 'None'}")
    logger.info("==========================================")

    logger.info(f"Generating access token for room '{room_name}'...")
    token = (
        api.AccessToken(LIVEKIT_API_KEY, LIVEKIT_API_SECRET)
        .with_identity("proxy-speaker-vad-detector")
        .with_name("VAD Agent")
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
        publication: rtc.TrackPublication,
        participant: rtc.RemoteParticipant,
    ):
        logger.info(f"🔇 Event: Track {publication.sid} of '{participant.identity}' was muted!")
        if publication.kind == rtc.TrackKind.KIND_AUDIO:
            if publication.sid in active_audio_tracks:
                ts = active_audio_tracks[publication.sid]
                ts["is_speaking"] = False
                ts["speech_frames_count"] = 0
                ts["silence_frames_count"] = 0
            asyncio.create_task(room.local_participant.publish_data("silent", topic="vad"))

    @room.on("track_unmuted")
    def on_track_unmuted(
        publication: rtc.TrackPublication,
        participant: rtc.RemoteParticipant,
    ):
        logger.info(f"🔊 Event: Track {publication.sid} of '{participant.identity}' was unmuted!")

    @room.on("participant_connected")
    def on_participant_connected(participant: rtc.RemoteParticipant):
        logger.info(f"👥 Event: participant_connected - '{participant.identity}' connected to the room!")

    @room.on("participant_disconnected")
    def on_participant_disconnected(participant: rtc.RemoteParticipant):
        logger.info(f"👥 Event: participant_disconnected - '{participant.identity}' left the room!")

    logger.info(f"Connecting to room at {LIVEKIT_URL}...")
    try:
        await room.connect(LIVEKIT_URL, token)
        logger.info(f"Successfully connected to room: {room.name}")
        logger.info(f"Local participant identity: {room.local_participant.identity}")
        
        # Check if there are already active participants in the room
        for remote_participant in room.remote_participants.values():
            logger.info(f"🔍 Existing participant found in room: '{remote_participant.identity}'")
            for publication in remote_participant.tracks.values():
                pub_kind_str = "AUDIO" if publication.kind == rtc.TrackKind.KIND_AUDIO else "VIDEO" if publication.kind == rtc.TrackKind.KIND_VIDEO else str(publication.kind)
                logger.info(f"  └─ Track publication: {publication.sid} ({pub_kind_str}) | Subscribed: {publication.subscribed}")
                if publication.subscribed and publication.track and publication.track.kind == rtc.TrackKind.KIND_AUDIO:
                    asyncio.create_task(handle_audio_track(room, publication.track, publication, remote_participant))

        # Keep running indefinitely
        while True:
            await asyncio.sleep(1)
            
    except asyncio.CancelledError:
        logger.info("Shutdown requested...")
    except Exception as e:
        logger.error(f"Error in LiveKit VAD Client: {e}")
    finally:
        logger.info("Disconnecting from room...")
        await room.disconnect()
        logger.info("Disconnected successfully.")


if __name__ == "__main__":
    try:
        asyncio.run(main())
    except KeyboardInterrupt:
        logger.info("KeyboardInterrupt: exiting.")
