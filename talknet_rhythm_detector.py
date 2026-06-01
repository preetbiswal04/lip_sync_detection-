import os
import sys
import numpy as np
import torch
import cv2
import python_speech_features

# Add TalkNet-ASD directory to system path
CURRENT_DIR = os.path.dirname(os.path.abspath(__file__))
TALKNET_DIR = os.path.join(CURRENT_DIR, "TalkNet-ASD")
if TALKNET_DIR not in sys.path:
    sys.path.insert(0, TALKNET_DIR)

from model.talkNetModel import talkNetModel
from loss import lossAV

class TalkNetDetector:
    """
    Standalone CPU wrapper for TalkNet active speaker detection model.
    Downloads and maps the pre-trained weights to CPU for real-time local evaluation.
    """
    def __init__(self, weights_path=None):
        if weights_path is None:
            weights_path = os.path.join(TALKNET_DIR, "pretrain_TalkSet.model")
        
        self.device = torch.device("cpu")
        print(f"[TalkNet] Initializing TalkNet-ASD Detector on device: {self.device}")
        
        # Instantiate base models (CPU by default)
        self.model = talkNetModel()
        self.loss_av = lossAV()
        
        if not os.path.exists(weights_path):
            raise FileNotFoundError(
                f"[TalkNet] Pre-trained weights not found at: {weights_path}. "
                "Please run the download step first."
            )
            
        print(f"[TalkNet] Loading weights from {weights_path}...")
        try:
            # Load the pre-trained state dictionary on CPU
            loaded_state = torch.load(weights_path, map_location=self.device)
            
            # Map parameters from the full talkNet state_dict
            model_state = self.model.state_dict()
            loss_state = self.loss_av.state_dict()
            
            mapped_model = 0
            mapped_loss = 0
            
            for name, param in loaded_state.items():
                # Strip the DataParallel "module." prefix if present
                clean_name = name.replace("module.", "")
                
                if clean_name.startswith("model."):
                    sub_name = clean_name[6:] # Strip "model."
                    if sub_name in model_state:
                        model_state[sub_name].copy_(param)
                        mapped_model += 1
                elif clean_name.startswith("lossAV."):
                    sub_name = clean_name[7:] # Strip "lossAV."
                    if sub_name in loss_state:
                        loss_state[sub_name].copy_(param)
                        mapped_loss += 1
            
            print(f"[TalkNet] Successfully loaded weights. Mapped {mapped_model} model parameters and {mapped_loss} loss parameters.")
        except Exception as e:
            print(f"[TalkNet] Error loading weights: {e}")
            raise e
            
        # Put models in evaluation mode
        self.model.eval()
        self.loss_av.eval()

    def preprocess_video(self, face_frames):
        """
        Accepts a sequence of face crop images and processes them to TalkNet format.
        TalkNet expects a gray center crop of shape [1, T, 112, 112] normalized.
        
        Args:
            face_frames (list or np.ndarray): sequence of RGB or grayscale face crops.
        Returns:
            torch.Tensor: preprocessed tensor of shape [1, T, 112, 112].
        """
        processed_faces = []
        for frame in face_frames:
            # Convert to grayscale if RGB
            if len(frame.shape) == 3:
                gray = cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY)
            else:
                gray = frame.copy()
            
            # Resize to 224x224
            resized = cv2.resize(gray, (224, 224))
            
            # Center crop to 112x112 (from coordinate 56 to 168 in both axes)
            cropped = resized[56:168, 56:168]
            processed_faces.append(cropped)
            
        # Shape: [T, 112, 112]
        video_np = np.array(processed_faces, dtype=np.float32)
        
        # Convert to tensor and add batch dimension -> [1, T, 112, 112]
        video_tensor = torch.FloatTensor(video_np).unsqueeze(0)
        return video_tensor

    def preprocess_audio(self, audio_data, sample_rate=16000, target_len=None):
        """
        Extracts 13-dimensional MFCCs at 100fps from raw mono 16kHz audio buffer.
        
        Args:
            audio_data (np.ndarray): raw mono 16kHz PCM audio.
            sample_rate (int): sampling rate (default 16000).
            target_len (int): the exact number of MFCC frames needed (usually 4 * T).
        Returns:
            torch.Tensor: MFCC feature tensor of shape [1, target_len, 13].
        """
        if audio_data.dtype == np.float32:
            # Scale float32 range [-1.0, 1.0] to 16-bit PCM range to match file-based energy levels
            audio_data = audio_data * 32768.0

        # Extract 13-dim MFCC at 100fps (25ms window, 10ms step)
        mfcc = python_speech_features.mfcc(
            audio_data, 
            sample_rate, 
            numcep=13, 
            winlen=0.025, 
            winstep=0.010
        )
        
        # Slicing/padding to ensure exact size alignment with video frame count (4 * T)
        if target_len is not None:
            current_len = mfcc.shape[0]
            if current_len >= target_len:
                mfcc = mfcc[:target_len, :]
            else:
                # Pad with last frame if audio is too short
                pad_width = target_len - current_len
                last_frame = mfcc[-1:, :] if current_len > 0 else np.zeros((1, 13))
                padding = np.repeat(last_frame, pad_width, axis=0)
                mfcc = np.concatenate([mfcc, padding], axis=0)
                
        # Convert to tensor and add batch dimension -> [1, target_len, 13]
        audio_tensor = torch.FloatTensor(mfcc).unsqueeze(0)
        return audio_tensor

    def predict(self, face_frames, audio_samples, sample_rate=16000):
        """
        Performs active speaker inference on synchronized face crop and audio sequences.
        
        Args:
            face_frames (list or np.ndarray): sequence of T face frames.
            audio_samples (np.ndarray): raw audio samples corresponding to the video sequence.
            sample_rate (int): audio sample rate (default 16000).
        Returns:
            dict: scores, probabilities, and boolean speaking predictions per frame.
        """
        T = len(face_frames)
        if T == 0:
            return {"scores": [], "probs": [], "speaking": []}
            
        target_audio_len = 4 * T
        
        # Preprocess both inputs to CPU tensors
        video_tensor = self.preprocess_video(face_frames).to(self.device)
        audio_tensor = self.preprocess_audio(audio_samples, sample_rate, target_audio_len).to(self.device)
        
        with torch.no_grad():
            # TalkNet forward pass
            embedA = self.model.forward_audio_frontend(audio_tensor)
            embedV = self.model.forward_visual_frontend(video_tensor)
            
            # Cross-attention fusion
            embedA, embedV = self.model.forward_cross_attention(embedA, embedV)
            
            # Backend scoring
            out = self.model.forward_audio_visual_backend(embedA, embedV)
            
            # Compute logits using the loss layer FC
            # Squeeze is necessary because out is shape [-1, 256]
            logits = self.loss_av.FC(out.squeeze(1)) # Shape: [T, 2]
            
            # Extract speaker scores (logits difference/logit for index 1)
            # TalkNet demo score uses x[:, 1]
            scores = logits[:, 1].detach().cpu().numpy()
            
            # Compute softmax probabilities
            probs_tensor = torch.softmax(logits, dim=-1)
            probs = probs_tensor[:, 1].detach().cpu().numpy()
            
            # Speaking decision (prob >= 0.5 is equivalent to score >= 0.0)
            speaking = (scores >= 0.0).tolist()
            
            return {
                "scores": scores.tolist(),
                "probs": probs.tolist(),
                "speaking": speaking
            }

if __name__ == "__main__":
    print("=== TalkNet Standalone Test ===")
    
    # 1. Initialize detector
    try:
        detector = TalkNetDetector()
    except Exception as e:
        print(f"FAILED to initialize TalkNetDetector: {e}")
        sys.exit(1)
        
    # 2. Run Synthetic Sequence Test (T=25 frames, corresponding to 1.0 second of video/audio)
    T = 25
    print(f"\nRunning synthetic sequence test with T={T} frames...")
    
    # Generate 25 fake grayscale face frames (112x112)
    fake_video = [np.random.randint(0, 256, (112, 112), dtype=np.uint8) for _ in range(T)]
    
    # Generate 1.0 second of fake audio at 16000Hz
    fake_audio = np.random.randn(16000).astype(np.float32) * 0.1
    
    # Predict
    results = detector.predict(fake_video, fake_audio)
    
    print("\n--- Inference Results ---")
    print(f"Calculated scores count: {len(results['scores'])}")
    print(f"Sample logits: {results['scores'][:5]}")
    print(f"Sample probabilities: {results['probs'][:5]}")
    print(f"Speaking flags: {results['speaking'][:5]}")
    print("\nTalkNet Standalone CPU model verified successfully!")
