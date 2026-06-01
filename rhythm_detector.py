import numpy as np
from collections import deque
import logging

logger = logging.getLogger("rhythm-detector")

class RhythmDetector:
    def __init__(self, window_size_sec=3.0, bin_duration_sec=0.05, max_lag_sec=0.3):
        """
        Initializes the rhythm and lip sync mismatch detector.
        
        Args:
            window_size_sec (float): sliding window duration for correlation calculation.
            bin_duration_sec (float): duration of each temporal bin.
            max_lag_sec (float): maximum lag search range (both lead and lag).
        """
        self.window_size_sec = window_size_sec
        self.bin_duration_sec = bin_duration_sec
        self.max_lag_sec = max_lag_sec
        
        self.num_bins = int(window_size_sec / bin_duration_sec)
        self.max_lag_bins = int(max_lag_sec / bin_duration_sec)
        
        # We store up to 10 seconds of history to ensure we have enough data for the window + lag shifts
        max_history_len = int(10.0 / bin_duration_sec)
        self.audio_history = deque(maxlen=max_history_len)  # stores tuples: (timestamp, energy)
        self.video_history = deque(maxlen=max_history_len)  # stores tuples: (timestamp, mouth_ratio)
        
        logger.info(
            f"RhythmDetector initialized: window={window_size_sec}s ({self.num_bins} bins), "
            f"bin_width={bin_duration_sec}s, max_lag={max_lag_sec}s (±{self.max_lag_bins} bins)"
        )

    def add_audio_sample(self, timestamp: float, energy: float):
        """Adds a real-time audio energy sample with its timestamp."""
        self.audio_history.append((timestamp, energy))

    def add_video_sample(self, timestamp: float, ratio: float):
        """Adds a real-time mouth ratio sample with its timestamp."""
        self.video_history.append((timestamp, ratio))

    def clear(self):
        """Clears the history queues."""
        self.audio_history.clear()
        self.video_history.clear()

    def analyze(self, current_time: float):
        """
        Performs temporal alignment, interpolation, and cross-correlation.
        
        Returns:
            dict: {
                "status": str ("OK", "RHYTHM_MISMATCH", "SYNC_LAG", "INSUFFICIENT_DATA"),
                "max_corr": float,
                "best_lag_ms": float,
                "r_at_zero_lag": float
            }
        """
        # 1. Check if we have enough samples
        if len(self.audio_history) < 10 or len(self.video_history) < 10:
            return {
                "status": "INSUFFICIENT_DATA",
                "max_corr": 0.0,
                "best_lag_ms": 0.0,
                "r_at_zero_lag": 0.0,
                "message": "Not enough samples in queues"
            }

        # Define the window interval
        end_time = current_time
        start_time = end_time - self.window_size_sec

        # Extract samples within the historical window (+ max lag safety margin for boundary shifting)
        audio_samples = [s for s in self.audio_history if s[0] >= start_time - self.max_lag_sec and s[0] <= end_time + self.max_lag_sec]
        video_samples = [s for s in self.video_history if s[0] >= start_time - self.max_lag_sec and s[0] <= end_time + self.max_lag_sec]

        # Minimum sample density check
        if len(audio_samples) < 5 or len(video_samples) < 5:
            return {
                "status": "INSUFFICIENT_DATA",
                "max_corr": 0.0,
                "best_lag_ms": 0.0,
                "r_at_zero_lag": 0.0,
                "message": "Insufficient window density"
            }

        # 2. Setup uniform bins for the window
        # To handle shifts gracefully, let's create a larger grid that covers window + max_lag on both sides
        grid_start = start_time - self.max_lag_sec
        grid_end = end_time + self.max_lag_sec
        # Calculate number of bins for the extended grid
        grid_bins = int((grid_end - grid_start) / self.bin_duration_sec)
        bin_centers = np.linspace(grid_start + self.bin_duration_sec/2, grid_end - self.bin_duration_sec/2, grid_bins)

        # 3. Bin and interpolate the data onto the grid
        # For audio: map to closest bin center
        audio_ts = np.array([s[0] for s in audio_samples])
        audio_vals = np.array([s[1] for s in audio_samples])
        
        # Use np.interp to interpolate values onto bin centers linearly
        a_grid = np.interp(bin_centers, audio_ts, audio_vals, left=0.0, right=0.0)

        # For video: map to closest bin center
        video_ts = np.array([s[0] for s in video_samples])
        video_vals = np.array([s[1] for s in video_samples])
        v_grid = np.interp(bin_centers, video_ts, video_vals, left=float(video_vals[0]), right=float(video_vals[-1]))

        # The indices representing the core window (excluding the lag margin)
        # The core window starts at index `max_lag_bins` and is of length `num_bins`
        core_start_idx = self.max_lag_bins
        core_end_idx = core_start_idx + self.num_bins

        core_V = v_grid[core_start_idx:core_end_idx]

        # Calculate standard deviation of core video segment to check for static lips
        std_v = np.std(core_V)
        if std_v < 0.003:  # Lips are practically still, correlation calculation is meaningless/noisy
            return {
                "status": "OK",  # Default to OK, the proxy engine handles still lips explicitly
                "max_corr": 1.0,
                "best_lag_ms": 0.0,
                "r_at_zero_lag": 1.0,
                "message": "Lips are static"
            }

        # Calculate standard deviation of audio to make sure there is voice activity
        # If audio is completely silent/flat, don't trigger correlation errors
        core_A = a_grid[core_start_idx:core_end_idx]
        std_a = np.std(core_A)
        if std_a < 0.005:  # Audio has no speech/variance
            return {
                "status": "OK",
                "max_corr": 1.0,
                "best_lag_ms": 0.0,
                "r_at_zero_lag": 1.0,
                "message": "Audio is silent/flat"
            }

        # 4. Compute cross-correlation for each lag
        best_r = -1.0
        best_lag_bins = 0
        r_zero = 0.0

        for lag_bin in range(-self.max_lag_bins, self.max_lag_bins + 1):
            # A positive lag_bin means audio is shifted forward relative to video (audio leads video)
            # A_shifted will be taken from grid starting at core_start_idx + lag_bin
            start_idx = core_start_idx + lag_bin
            end_idx = start_idx + self.num_bins
            
            A_shifted = a_grid[start_idx:end_idx]
            
            # Compute Pearson correlation
            std_a_shifted = np.std(A_shifted)
            if std_a_shifted > 1e-6:
                corr = np.corrcoef(A_shifted, core_V)[0, 1]
                if not np.isnan(corr):
                    if lag_bin == 0:
                        r_zero = corr
                    if corr > best_r:
                        best_r = corr
                        best_lag_bins = lag_bin

        best_lag_ms = best_lag_bins * self.bin_duration_sec * 1000.0

        # 5. Apply thresholds
        # Correlation threshold = 0.35
        # Lag threshold = 200ms (absolute)
        status = "OK"
        if best_r < 0.35:
            status = "RHYTHM_MISMATCH"
        elif abs(best_lag_ms) >= 200.0:
            status = "SYNC_LAG"

        return {
            "status": status,
            "max_corr": float(best_r),
            "best_lag_ms": float(best_lag_ms),
            "r_at_zero_lag": float(r_zero)
        }
