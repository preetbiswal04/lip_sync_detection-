import cv2
import mediapipe as mp
import numpy as np

# ==========================================
# MEDIAPIPE FACE MESH SETUP
# ==========================================
mp_face_mesh = mp.solutions.face_mesh
face_mesh = mp_face_mesh.FaceMesh(
    max_num_faces=1,
    refine_landmarks=True,
    min_detection_confidence=0.5,
    min_tracking_confidence=0.5
)

# ==========================================
# CAMERA HARDWARE ACQUISITION WITH FALLBACKS
# ==========================================
cap = None
for cam_idx in [0, 1, 2]:
    cap = cv2.VideoCapture(cam_idx)
    if cap.isOpened():
        ret, frame = cap.read()
        if ret:
            print(f"[INFO] Successfully opened camera index: {cam_idx}")
            break
        cap.release()
else:
    print("[ERROR] Critical Error: Could not acquire any camera interface!")
    exit(1)

print("\n--- Mouth Open/Closed Detector (Scale-Invariant) ---")
print("Press 'q' inside the video window to quit.\n")

# ==========================================
# MAIN PROCESSING LOOP
# ==========================================
while True:
    ret, frame = cap.read()
    if not ret:
        break

    # Flip horizontally for mirrored feel
    frame = cv2.flip(frame, 1)
    h, w, c = frame.shape

    # MediaPipe requires RGB color space
    rgb = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
    results = face_mesh.process(rgb)

    status = "NO FACE"
    color = (120, 120, 120)
    ratio = 0.0

    if results.multi_face_landmarks:
        landmarks = results.multi_face_landmarks[0].landmark

        # Scale baseline: Inner eye corners (Landmark 33: Left, Landmark 263: Right)
        eye_left = np.array([landmarks[33].x, landmarks[33].y])
        eye_right = np.array([landmarks[263].x, landmarks[263].y])
        eye_dist = np.linalg.norm(eye_left - eye_right)

        # Mouth gap: Inner lip centers (Landmark 13: Upper, Landmark 14: Lower)
        lip_upper = np.array([landmarks[13].x, landmarks[13].y])
        lip_lower = np.array([landmarks[14].x, landmarks[14].y])
        mouth_gap = np.linalg.norm(lip_upper - lip_lower)

        # Distance-invariant normalized ratio
        if eye_dist > 0:
            ratio = mouth_gap / eye_dist
        else:
            ratio = 0.0

        # Classification based on robust 8% threshold
        THRESHOLD = 0.02
        if ratio > THRESHOLD:
            status = "MOUTH OPEN"
            color = (52, 211, 153) # Neon green-cyan
        else:
            status = "MOUTH CLOSED"
            color = (99, 102, 241) # Sleek Indigo/Blue

        # ------------------------------------------
        # DRAW LANDMARKS & CONNECTORS
        # ------------------------------------------
        # Convert normalized coordinates to screen pixel spaces
        ux = int(lip_upper[0] * w)
        uy = int(lip_upper[1] * h)
        lx = int(lip_lower[0] * w)
        ly = int(lip_lower[1] * h)

        el_x = int(eye_left[0] * w)
        el_y = int(eye_left[1] * h)
        er_x = int(eye_right[0] * w)
        er_y = int(eye_right[1] * h)

        # Draw Eye Corners & scale reference segment
        cv2.circle(frame, (el_x, el_y), 2, (239, 68, 68), -1) # Red left eye
        cv2.circle(frame, (er_x, er_y), 2, (239, 68, 68), -1) # Red right eye
        cv2.line(frame, (el_x, el_y), (er_x, er_y), (147, 197, 253), 1) # Thin light blue line

        # Draw Mouth Centers & inner gap segment
        cv2.circle(frame, (ux, uy), 2, (244, 63, 94), -1) # Hot Pink upper lip
        cv2.circle(frame, (lx, ly), 2, (244, 63, 94), -1) # Hot Pink lower lip
        cv2.line(frame, (ux, uy), (lx, ly), (34, 211, 238), 2) # Glowing cyan inner line

        # ------------------------------------------
        # DRAW TRANSLUCENT HUD OVERLAY CARD
        # ------------------------------------------
        # Create a beautiful translucent card in top left
        hud_bg = frame.copy()
        cv2.rectangle(hud_bg, (10, 10), (280, 100), (10, 10, 15), -1)
        cv2.addWeighted(hud_bg, 0.65, frame, 0.35, 0, frame)
        cv2.rectangle(frame, (10, 10), (280, 100), (255, 255, 255), 1, lineType=cv2.LINE_AA)

        # Render ratio and status text inside the card
        cv2.putText(
            frame,
            f"Mouth Ratio: {ratio:.4f}",
            (25, 65),
            cv2.FONT_HERSHEY_SIMPLEX,
            0.55,
            (255, 255, 255),
            1,
            lineType=cv2.LINE_AA
        )
        cv2.putText(
            frame,
            f"Threshold  : {THRESHOLD:.2f}",
            (25, 85),
            cv2.FONT_HERSHEY_SIMPLEX,
            0.5,
            (160, 160, 160),
            1,
            lineType=cv2.LINE_AA
        )

    # Display classified status text with neon color code
    cv2.putText(
        frame,
        status,
        (25, 45),
        cv2.FONT_HERSHEY_SIMPLEX,
        0.8,
        color,
        2,
        lineType=cv2.LINE_AA
    )

    # Show the output frame
    cv2.imshow("Mouth Open/Closed Detector (Scale-Invariant)", frame)

    # Read keystrokes
    key = cv2.waitKey(1)
    if key == ord('q'):
        break

cap.release()
cv2.destroyAllWindows()