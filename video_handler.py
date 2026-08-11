"""Lazy image/video access for the interactive viewer.

The viewer only needs the current frame and a few nearby frames, so an LRU-style
cache is used instead of loading the complete recording into memory.
"""
from collections import OrderedDict
import os
import cv2
from PyQt5.QtCore import QObject, pyqtSignal
from acquisition_metadata import read_metadata

class VideoHandler(QObject):
    """Provides lazy, cached access to images and video frames so the viewer does not load an entire recording into memory."""
    frame_updated = pyqtSignal(int, object)
    loading_progress = pyqtSignal(int)
    finished = pyqtSignal(object)
    IMAGE_EXTENSIONS = (".png", ".jpg", ".jpeg", ".tif", ".tiff", ".bmp")

    def __init__(self):
        super().__init__()
        self.cap = None
        self.video_path = ""
        self.total_frames = 0
        self.current_frame_idx = 0
        self.frame_rate = 30.0
        self.width = 0
        self.height = 0
        self.is_image = False
        self._cache = OrderedDict()
        self.tiff = None
        self.tiff_pages = None
        self.metadata = {}

    def load_video(self, file_path):
        """Open an image or video and populate its metadata without loading the entire recording into memory."""
        self.release()
        self.video_path = file_path
        self.is_image = os.path.splitext(file_path)[1].lower() in self.IMAGE_EXTENSIONS
        self.metadata = read_metadata(file_path)
        is_tiff = os.path.splitext(file_path)[1].lower() in (".tif", ".tiff")
        if self.is_image and is_tiff:
            try:
                import tifffile
                self.tiff = tifffile.TiffFile(file_path)
                series = self.tiff.series[0]
                self.tiff_pages = series.pages
                axes = getattr(series, "axes", "")
                # This lightweight viewer treats each page as a time point. For
                # complex C/Z/T/channel OME datasets, metadata is still exposed
                # and the first series remains safely readable without loading it all.
                self.total_frames = len(self.tiff_pages)
                first = self._to_rgb(self.tiff_pages[0].asarray())
                self.frame_rate = 1.0 / self.metadata.get("frame_interval_seconds", 1.0) if self.metadata.get("frame_interval_seconds") else 1.0
                self.height, self.width = first.shape[:2]
                self._cache_put(0, first)
            except Exception:
                frame = cv2.imread(file_path, cv2.IMREAD_UNCHANGED)
                if frame is None:
                    self.finished.emit(("error", "Could not read TIFF image."))
                    return False
                frame = self._to_rgb(frame)
                self.total_frames = 1; self.frame_rate = 1.0
                self.height, self.width = frame.shape[:2]
                self._cache_put(0, frame)
        elif self.is_image:
            frame = cv2.imread(file_path, cv2.IMREAD_UNCHANGED)
            if frame is None:
                self.finished.emit(("error", "Could not read image."))
                return False
            frame = self._to_rgb(frame)
            self.total_frames = 1
            self.frame_rate = 1.0
            self.height, self.width = frame.shape[:2]
            self._cache_put(0, frame)
        else:
            self.cap = cv2.VideoCapture(file_path)
            if not self.cap.isOpened():
                self.finished.emit(("error", "Could not open video."))
                return False
            self.total_frames = int(self.cap.get(cv2.CAP_PROP_FRAME_COUNT))
            self.frame_rate = self.cap.get(cv2.CAP_PROP_FPS) or 30.0
            self.width = int(self.cap.get(cv2.CAP_PROP_FRAME_WIDTH))
            self.height = int(self.cap.get(cv2.CAP_PROP_FRAME_HEIGHT))
            if self.total_frames <= 0:
                self.total_frames = 1
        self.current_frame_idx = 0
        self.finished.emit(("success", {
            "message": f"Loaded {os.path.basename(file_path)}",
            "total_frames": self.total_frames,
            "frame_rate": self.frame_rate,
            "width": self.width,
            "height": self.height,
            "is_image": self.is_image,
        }))
        frame = self.get_frame(0)
        if frame is not None:
            self.frame_updated.emit(0, frame)
        return True

    @staticmethod
    def _to_rgb(frame):
        if frame.ndim == 2:
            return cv2.cvtColor(frame, cv2.COLOR_GRAY2RGB)
        if frame.shape[2] == 4:
            return cv2.cvtColor(frame, cv2.COLOR_BGRA2RGB)
        return cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)

    def _cache_put(self, idx, frame):
        self._cache[idx] = frame
        self._cache.move_to_end(idx)
        while len(self._cache) > 8:
            self._cache.popitem(last=False)

    def get_frame(self, frame_idx):
        """Return one requested frame, using the small cache when possible and seeking the video only when necessary."""
        if frame_idx < 0 or frame_idx >= self.total_frames:
            return None
        if frame_idx in self._cache:
            frame = self._cache.pop(frame_idx)
            self._cache[frame_idx] = frame
            return frame
        if self.is_image:
            if self.tiff_pages is not None and 0 <= frame_idx < len(self.tiff_pages):
                frame = self._to_rgb(self.tiff_pages[int(frame_idx)].asarray())
                self._cache_put(int(frame_idx), frame)
                return frame
            return self._cache.get(0)
        if self.cap is None:
            return None
        self.cap.set(cv2.CAP_PROP_POS_FRAMES, int(frame_idx))
        ok, frame = self.cap.read()
        if not ok:
            return None
        frame = self._to_rgb(frame)
        self._cache_put(frame_idx, frame)
        return frame

    def iter_frames(self, start=0, end=None):
        """Sequential iterator used by the batch pipeline."""
        if self.is_image:
            frame = self.get_frame(0)
            if frame is not None:
                yield 0, frame
            return
        if self.cap is None:
            return
        end = self.total_frames if end is None else min(end, self.total_frames)
        self.cap.set(cv2.CAP_PROP_POS_FRAMES, int(start))
        idx = int(start)
        while idx < end:
            ok, frame = self.cap.read()
            if not ok:
                break
            frame = self._to_rgb(frame)
            if idx == self.current_frame_idx or idx < start + 2:
                self._cache_put(idx, frame)
            yield idx, frame
            idx += 1

    def seek(self, frame_idx):
        """Move the viewer to a requested frame and emit the new image."""
        if self.total_frames <= 0:
            return False
        frame_idx = max(0, min(int(frame_idx), self.total_frames - 1))
        frame = self.get_frame(frame_idx)
        if frame is None:
            return False
        self.current_frame_idx = frame_idx
        self.frame_updated.emit(frame_idx, frame)
        return True

    def next_frame(self):
        """Advance the viewer by one frame."""
        return self.seek(self.current_frame_idx + 1)

    def prev_frame(self):
        """Move the viewer back by one frame."""
        return self.seek(self.current_frame_idx - 1)

    def release(self):
        if self.cap is not None:
            self.cap.release()
        self.cap = None
        if self.tiff is not None:
            self.tiff.close()
        self.tiff = None; self.tiff_pages = None
        self.metadata = {}
        self._cache.clear()
        self.total_frames = 0
        self.current_frame_idx = 0
        self.video_path = ""
        self.is_image = False
