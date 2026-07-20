import cv2
import numpy as np
from PyQt5.QtCore import QObject, pyqtSignal
from config import Config
import traceback
import os


class VideoHandler(QObject):
    frame_updated = pyqtSignal(int, np.ndarray)
    loading_progress = pyqtSignal(int)
    finished = pyqtSignal(object)

    def __init__(self):
        super().__init__()
        self.cap = None
        self.total_frames = 0
        self.current_frame_idx = 0
        self.frames = []
        self.memory_warning_issued = False
        self.video_path = ""
        self.frame_rate = 30
        self.width = 0
        self.height = 0
        self.is_image = False

    def load_video(self, file_path):
        try:
            self.release()
            self.video_path = file_path
            self.is_image = file_path.lower().endswith(('.png', '.jpg', '.jpeg', '.tif', '.tiff'))

            if self.is_image:
                frame = cv2.imread(file_path)
                if frame is None:
                    self.finished.emit(('error', "Failed to open image file"))
                    return False

                frame = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
                self.frames = [frame]
                self.total_frames = 1
                self.width = frame.shape[1]
                self.height = frame.shape[0]
                self.frame_rate = 1
                self.current_frame_idx = 0

                self.finished.emit(('success', {
                    "message": "Loaded image",
                    "total_frames": 1,
                    "frame_rate": 1,
                    "width": self.width,
                    "height": self.height,
                    "is_image": True
                }))
                return True
            else:
                self.cap = cv2.VideoCapture(file_path)
                if not self.cap.isOpened():
                    self.finished.emit(('error', "Failed to open video file"))
                    return False

                self.total_frames = int(self.cap.get(cv2.CAP_PROP_FRAME_COUNT))
                self.frame_rate = self.cap.get(cv2.CAP_PROP_FPS)
                self.width = int(self.cap.get(cv2.CAP_PROP_FRAME_WIDTH))
                self.height = int(self.cap.get(cv2.CAP_PROP_FRAME_HEIGHT))
                self.current_frame_idx = 0
                self.frames = []

                # Load initial frames with memory management
                success = self._load_frames_with_memory_management()
                if not success:
                    self.finished.emit(('error', "Memory limit exceeded while loading video"))
                    return False

                self.finished.emit(('success', {
                    "message": f"Loaded {len(self.frames)} frames",
                    "total_frames": self.total_frames,
                    "frame_rate": self.frame_rate,
                    "width": self.width,
                    "height": self.height,
                    "is_image": False
                }))
                return True
        except Exception as e:
            self.finished.emit(('error', f"Loading error: {str(e)}"))
            return False

    def _load_frames_with_memory_management(self):
        try:
            frame_count = 0
            while frame_count < self.total_frames and frame_count < Config.MAX_CACHE_FRAMES:
                ret, frame = self.cap.read()
                if not ret:
                    break

                # Convert to RGB and more memory-efficient format
                frame = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
                if frame.dtype == np.float64:
                    frame = frame.astype(np.float32)

                self.frames.append(frame)
                frame_count += 1

                # Emit progress every 10 frames
                if frame_count % 10 == 0:
                    self.loading_progress.emit(
                        int((frame_count / min(self.total_frames, Config.MAX_CACHE_FRAMES)) * 100))

                # Check memory usage
                if self._check_memory_usage() and not self.memory_warning_issued:
                    print(f"Warning: Approaching memory limit after loading {frame_count} frames")
                    self.memory_warning_issued = True
                    break

            return True
        except Exception as e:
            print(f"Frame loading error: {traceback.format_exc()}")
            return False

    def _check_memory_usage(self):
        # Simple memory check based on actual frame pixel data.
        # sys.getsizeof(self.frames) only reports the list's pointer array,
        # not the numpy arrays it holds, so it never reflected real usage.
        current_mem = sum(frame.nbytes for frame in self.frames) / (1024 * 1024)  # MB
        return current_mem > (Config.MAX_MEMORY_USAGE_MB * 0.8)

    def _read_frame(self, frame_idx):
        if 0 <= frame_idx < self.total_frames:
            self.cap.set(cv2.CAP_PROP_POS_FRAMES, frame_idx)
            ret, frame = self.cap.read()
            if ret:
                frame = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
                if frame_idx < len(self.frames):
                    self.frames[frame_idx] = frame
                else:
                    if len(self.frames) < Config.MAX_CACHE_FRAMES:
                        self.frames.append(frame)
                return frame
        return None

    def get_frame(self, frame_idx):
        if not 0 <= frame_idx < self.total_frames:
            return None

        if frame_idx < len(self.frames) and self.frames[frame_idx] is not None:
            return self.frames[frame_idx]
        return self._read_frame(frame_idx)

    def get_current_frame(self):
        return self.get_frame(self.current_frame_idx)

    def next_frame(self):
        if self.current_frame_idx < self.total_frames - 1:
            self.current_frame_idx += 1
            frame = self.get_frame(self.current_frame_idx)
            if frame is not None:
                self.frame_updated.emit(self.current_frame_idx, frame)

    def prev_frame(self):
        if self.current_frame_idx > 0:
            self.current_frame_idx -= 1
            frame = self.get_frame(self.current_frame_idx)
            if frame is not None:
                self.frame_updated.emit(self.current_frame_idx, frame)

    def seek(self, frame_idx):
        if 0 <= frame_idx < self.total_frames:
            self.current_frame_idx = frame_idx
            frame = self.get_frame(frame_idx)
            if frame is not None:
                self.frame_updated.emit(frame_idx, frame)

    def release(self):
        if self.cap:
            self.cap.release()
        self.frames = []
        self.total_frames = 0
        self.current_frame_idx = 0
        self.memory_warning_issued = False
        self.video_path = ""
        self.is_image = False