import os
import logging
from flask import Flask, render_template, jsonify, request
from dotenv import load_dotenv
from livekit import api

# Configure elegant logging
logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s [%(levelname)s] %(message)s",
    datefmt="%H:%M:%S",
)
logger = logging.getLogger("flask-web-tester")

load_dotenv()

LIVEKIT_URL = os.getenv("LIVEKIT_URL") or os.getenv("LIVEKIT_API_URL")
LIVEKIT_API_KEY = os.getenv("LIVEKIT_API_KEY")
LIVEKIT_API_SECRET = os.getenv("LIVEKIT_API_SECRET")

if not all([LIVEKIT_URL, LIVEKIT_API_KEY, LIVEKIT_API_SECRET]):
    logger.error("Missing LiveKit environment variables in .env!")
    raise RuntimeError("Missing LiveKit environment variables in .env!")

app = Flask(__name__)

@app.route("/")
def index():
    """
    Renders the main WebRTC connection interface.
    """
    return render_template("index.html", livekit_url=LIVEKIT_URL)

@app.route("/api/token", methods=["POST"])
def get_token():
    """
    Generates a LiveKit JWT token for a participant to join a room.
    """
    data = request.json or {}
    room_name = data.get("room", "default-room").strip()
    participant_name = data.get("identity", "tester-user").strip()

    if not room_name or not participant_name:
        return jsonify({"error": "Room name and Identity are required."}), 400

    logger.info(f"Generating token for user '{participant_name}' in room '{room_name}'")
    try:
        token = (
            api.AccessToken(LIVEKIT_API_KEY, LIVEKIT_API_SECRET)
            .with_identity(participant_name)
            .with_name(participant_name)
            .with_grants(
                api.VideoGrants(
                    room_join=True,
                    room=room_name,
                )
            )
            .to_jwt()
        )
        return jsonify({"token": token, "url": LIVEKIT_URL})
    except Exception as e:
        logger.error(f"Failed to generate access token: {e}")
        return jsonify({"error": str(e)}), 500

if __name__ == "__main__":
    app.run(host="127.0.0.1", port=8000, debug=True)
