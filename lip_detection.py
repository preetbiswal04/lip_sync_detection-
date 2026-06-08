import cv2
import numpy as np
import mediapipe as mp
import logging

logger = logging.getLogger("lip-detection")

class LipDetector:
    # Key indices of landmarks covering the entire mouth/lips area in MediaPipe FaceMesh
    LIP_LANDMARK_INDICES = [
        61, 185, 40, 39, 37, 0, 267, 269, 270, 409, 291,  # Upper outer lip
        375, 321, 405, 314, 17, 84, 181, 91, 146,         # Lower outer lip
        78, 191, 80, 81, 82, 13, 312, 311, 310, 415, 308,  # Upper inner lip
        324, 318, 402, 317, 14, 87, 178, 88, 95            # Lower inner lip
    ]

    def __init__(self, target_size=(112, 112), padding_factor=1.4):
        """
        Initializes the MediaPipe FaceMesh solution and parameters.
        """
        self.target_size = target_size
        self.padding_factor = padding_factor
        
        self.mp_face_mesh = mp.solutions.face_mesh
        self.face_mesh = self.mp_face_mesh.FaceMesh(
            max_num_faces=1,
            refine_landmarks=True,
            min_detection_confidence=0.5,
            min_tracking_confidence=0.5
        )
        self.last_ratio = 0.0
        self.last_mouth_open = False
        logger.info("Initialized MediaPipe FaceMesh for Lip Crop Extraction.")

    def get_lip_crop(self, bgr_img):
        """
        Processes a BGR image, detects the face, and returns a cropped mouth area of size target_size.
        Returns:
            cropped_lips (np.ndarray or None): The 112x112 BGR cropped mouth image, or None if no face is detected.
        """
        h, w, c = bgr_img.shape
        
        # Convert BGR to RGB for MediaPipe
        rgb_img = cv2.cvtColor(bgr_img, cv2.COLOR_BGR2RGB)
        results = self.face_mesh.process(rgb_img)

        if not results.multi_face_landmarks:
            self.last_ratio = 0.0
            self.last_mouth_open = False
            return None

        # Take the first detected face
        face_landmarks = results.multi_face_landmarks[0]

        # Calculate scale-invariant mouth gap ratio using inner eye corners (33 & 263)
        eye_left = np.array([face_landmarks.landmark[33].x, face_landmarks.landmark[33].y])
        eye_right = np.array([face_landmarks.landmark[263].x, face_landmarks.landmark[263].y])
        eye_dist = np.linalg.norm(eye_left - eye_right)

        lip_upper = np.array([face_landmarks.landmark[13].x, face_landmarks.landmark[13].y])
        lip_lower = np.array([face_landmarks.landmark[14].x, face_landmarks.landmark[14].y])
        mouth_gap = np.linalg.norm(lip_upper - lip_lower)

        if eye_dist > 0:
            self.last_ratio = mouth_gap / eye_dist
        else:
            self.last_ratio = 0.0

        self.last_mouth_open = (self.last_ratio > 0.08)

        # Extract coordinates of lip landmarks
        x_coords = []
        y_coords = []
        for idx in self.LIP_LANDMARK_INDICES:
            landmark = face_landmarks.landmark[idx]
            x_coords.append(landmark.x * w)
            y_coords.append(landmark.y * h)

        if not x_coords or not y_coords:
            return None

        # Bounding box coordinates
        x_min, x_max = min(x_coords), max(x_coords)
        y_min, y_max = min(y_coords), max(y_coords)

        # Calculate bounding box dimensions
        box_w = x_max - x_min
        box_h = y_max - y_min

        # Use the larger dimension to create a square bounding box
        box_size = max(box_w, box_h) * self.padding_factor

        # Bounding box center
        center_x = (x_min + x_max) / 2
        center_y = (y_min + y_max) / 2

        # Square bounding box coordinates
        x_start = int(center_x - box_size / 2)
        x_end = int(center_x + box_size / 2)
        y_start = int(center_y - box_size / 2)
        y_end = int(center_y + box_size / 2)

        # Handle out of bounds safely by padding the image if necessary
        pad_left = max(0, -x_start)
        pad_right = max(0, x_end - w)
        pad_top = max(0, -y_start)
        pad_bottom = max(0, y_end - h)

        if pad_left > 0 or pad_right > 0 or pad_top > 0 or pad_bottom > 0:
            padded_img = cv2.copyMakeBorder(
                bgr_img, pad_top, pad_bottom, pad_left, pad_right,
                cv2.BORDER_CONSTANT, value=[0, 0, 0]
            )
            # Adjust coordinates for padded image
            crop_x_start = x_start + pad_left
            crop_x_end = x_end + pad_left
            crop_y_start = y_start + pad_top
            crop_y_end = y_end + pad_top
            
            crop_img = padded_img[crop_y_start:crop_y_end, crop_x_start:crop_x_end]
        else:
            crop_img = bgr_img[y_start:y_end, x_start:x_end]

        # Safety check for empty crop
        if crop_img.size == 0:
            return None

        # Resize to standard target size
        resized_crop = cv2.resize(crop_img, self.target_size, interpolation=cv2.INTER_LINEAR)
        return resized_crop


class FaceDetector(LipDetector):
    def __init__(self, target_size=(112, 112), padding_factor=1.2):
        super().__init__(target_size=target_size, padding_factor=padding_factor)
        logger.info("Initialized FaceDetector for Face Crop Extraction.")

    def get_face_crop(self, bgr_img):
        """
        Processes a BGR image, detects the face, and returns a cropped face area of size target_size.
        Also updates self.last_ratio and self.last_mouth_open.
        """
        h, w, c = bgr_img.shape
        
        # Convert BGR to RGB for MediaPipe
        rgb_img = cv2.cvtColor(bgr_img, cv2.COLOR_BGR2RGB)
        results = self.face_mesh.process(rgb_img)

        if not results.multi_face_landmarks:
            self.last_ratio = 0.0
            self.last_mouth_open = False
            return None

        # Take the first detected face
        face_landmarks = results.multi_face_landmarks[0]

        # Calculate scale-invariant mouth gap ratio using inner eye corners (33 & 263)
        eye_left = np.array([face_landmarks.landmark[33].x, face_landmarks.landmark[33].y])
        eye_right = np.array([face_landmarks.landmark[263].x, face_landmarks.landmark[263].y])
        eye_dist = np.linalg.norm(eye_left - eye_right)

        lip_upper = np.array([face_landmarks.landmark[13].x, face_landmarks.landmark[13].y])
        lip_lower = np.array([face_landmarks.landmark[14].x, face_landmarks.landmark[14].y])
        mouth_gap = np.linalg.norm(lip_upper - lip_lower)

        if eye_dist > 0:
            self.last_ratio = mouth_gap / eye_dist
        else:
            self.last_ratio = 0.0

        self.last_mouth_open = (self.last_ratio > 0.08)

        # Extract coordinates of ALL face landmarks for the full face bounding box
        x_coords = [lm.x * w for lm in face_landmarks.landmark]
        y_coords = [lm.y * h for lm in face_landmarks.landmark]

        if not x_coords or not y_coords:
            return None

        # Bounding box coordinates
        x_min, x_max = min(x_coords), max(x_coords)
        y_min, y_max = min(y_coords), max(y_coords)

        # Calculate bounding box dimensions
        box_w = x_max - x_min
        box_h = y_max - y_min

        # Use the larger dimension to create a square bounding box
        box_size = max(box_w, box_h) * self.padding_factor

        # Bounding box center
        center_x = (x_min + x_max) / 2
        center_y = (y_min + y_max) / 2

        # Square bounding box coordinates
        x_start = int(center_x - box_size / 2)
        x_end = int(center_x + box_size / 2)
        y_start = int(center_y - box_size / 2)
        y_end = int(center_y + box_size / 2)

        # Handle out of bounds safely by padding the image if necessary
        pad_left = max(0, -x_start)
        pad_right = max(0, x_end - w)
        pad_top = max(0, -y_start)
        pad_bottom = max(0, y_end - h)

        if pad_left > 0 or pad_right > 0 or pad_top > 0 or pad_bottom > 0:
            padded_img = cv2.copyMakeBorder(
                bgr_img, pad_top, pad_bottom, pad_left, pad_right,
                cv2.BORDER_CONSTANT, value=[0, 0, 0]
            )
            # Adjust coordinates for padded image
            crop_x_start = x_start + pad_left
            crop_x_end = x_end + pad_left
            crop_y_start = y_start + pad_top
            crop_y_end = y_end + pad_top
            
            crop_img = padded_img[crop_y_start:crop_y_end, crop_x_start:crop_x_end]
        else:
            crop_img = bgr_img[y_start:y_end, x_start:x_end]

        # Safety check for empty crop
        if crop_img.size == 0:
            return None

        # Resize to standard target size
        resized_crop = cv2.resize(crop_img, self.target_size, interpolation=cv2.INTER_LINEAR)
        return resized_crop

