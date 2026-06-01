import numpy as np
import pyaudio
from scipy.signal import butter, sosfilt

from livekit.plugins.silero.onnx_model import (
    new_inference_session
)

# =========================
# CONFIG
# =========================

RATE = 16000
CHUNK = 1024

VOICE_RMS_THRESHOLD = 0.01
SILERO_THRESHOLD = 0.6

# =========================
# BANDPASS
# =========================

def make_bandpass():

    return butter(
        5,
        [300/8000, 3400/8000],
        btype='band',
        output='sos'
    )

VOICE_SOS = make_bandpass()

# =========================
# LOAD SILERO
# =========================

sess = new_inference_session(
    force_cpu=True
)

context = np.zeros((1,64),dtype=np.float32)

state = np.zeros(
    (2,1,128),
    dtype=np.float32
)

sr = np.array(16000,dtype=np.int64)

# =========================
# AUDIO
# =========================

pa = pyaudio.PyAudio()

stream = pa.open(
    format=pyaudio.paFloat32,
    channels=1,
    rate=RATE,
    input=True,
    frames_per_buffer=CHUNK
)

print("Listening...")

while True:

    raw = np.frombuffer(
        stream.read(
            CHUNK,
            exception_on_overflow=False
        ),
        dtype=np.float32
    )

    # -------------------------
    # BANDPASS FILTER
    # -------------------------

    voiced = sosfilt(
        VOICE_SOS,
        raw
    )

    # -------------------------
    # RMS
    # -------------------------

    rms = np.sqrt(
        np.mean(voiced**2)
    )

    if rms < VOICE_RMS_THRESHOLD:

        print(
            "NO VOICE | quiet/noise",
            f"rms={rms:.5f}"
        )

        continue

    # -------------------------
    # SILERO
    # -------------------------

    chunk = voiced[:512]

    if len(chunk)<512:

        padded=np.zeros(
            512,
            dtype=np.float32
        )

        padded[:len(chunk)] = chunk

        chunk = padded

    input_audio = np.concatenate(
        [context[0],chunk]
    ).reshape(1,-1).astype(np.float32)

    ort_inputs = {
        "input":input_audio,
        "state":state,
        "sr":sr
    }

    out,new_state = sess.run(
        None,
        ort_inputs
    )

    state = new_state.copy()

    context = input_audio[:,-64:].copy()

    prob = float(out.item())

    if prob > SILERO_THRESHOLD:

        print(
            f"HUMAN VOICE | prob={prob:.2f}"
        )

    else:

        print(
            f"NOISE / NON-SPEECH | prob={prob:.2f}"
        )