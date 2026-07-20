import cv2
import numpy as np
from cellpose import models, core
from skimage import exposure
from config import Config
import traceback
from PyQt5.QtCore import pyqtSignal, QObject, QRunnable, QThreadPool
import logging

logger = logging.getLogger(__name__)


class DetectionTask(QRunnable):
    def __init__(self, detector, frame, frame_idx):
        super().__init__()
        self.detector = detector
        self.frame = frame
        self.frame_idx = frame_idx
        self.signals = detector.signals

    def run(self):
        try:
            if self.detector.model is None:
                self.signals.finished.emit(('error', "Model not initialized"))
                return

            result = self.detector._detect_cells_impl(self.frame, self.frame_idx)
            self.signals.finished.emit(('success', result))
        except Exception as e:
            traceback.print_exc()
            self.signals.finished.emit(('error', str(e)))


class DetectionSignals(QObject):
    finished = pyqtSignal(tuple)
    progress = pyqtSignal(int)


class CellDetector(QObject):
    def __init__(self):
        super().__init__()
        self.signals = DetectionSignals()
        self.threadpool = QThreadPool()
        self.use_gpu = core.use_gpu()
        self.model = None
        self._initialize_model()
        self.frame_detections = {}  # Store detections per frame

    def _initialize_model(self):
        try:
            self.model = models.CellposeModel(gpu=self.use_gpu, model_type='cyto')
            logger.info("Cellpose model initialized with cyto")
        except Exception as e:
            logger.warning(f"Error initializing cyto model: {e}")
            try:
                # Use CellposeModel here too (not the legacy Cellpose class) so
                # eval() keeps returning the (masks, flows, styles) 3-tuple
                # expected by _detect_cells_impl. The legacy Cellpose class was
                # removed in Cellpose 4 and its eval() returns a 4-tuple anyway.
                self.model = models.CellposeModel(gpu=self.use_gpu, model_type='cyto2')
                logger.info("Cellpose model initialized with cyto2")
            except Exception as e:
                logger.error(f"Fallback failed: {e}")
                self.signals.finished.emit(('error', "Model init failed"))

    def detect_cells(self, frame, frame_idx):
        if self.model is None:
            self.signals.finished.emit(('error', "Model not ready"))
            return

        task = DetectionTask(self, frame, frame_idx)
        self.threadpool.start(task)

    def _detect_cells_impl(self, frame, frame_idx):
        try:
            # Convert to grayscale if needed
            if len(frame.shape) == 3:
                frame_gray = cv2.cvtColor(frame, cv2.COLOR_RGB2GRAY)
            else:
                frame_gray = frame

            if Config.USE_CONTRAST_ENHANCEMENT:
                frame_gray = exposure.equalize_adapthist(frame_gray, clip_limit=Config.CONTRAST_CLIP_LIMIT)
                frame_gray = (frame_gray * 255).astype(np.uint8)

            # Convert back to 3 channels for Cellpose
            if len(frame_gray.shape) == 2:
                frame_gray = cv2.cvtColor(frame_gray, cv2.COLOR_GRAY2RGB)

            masks, flows, _ = self.model.eval(
                [frame_gray],
                diameter=Config.CELLPOSE_DIAMETER,
                flow_threshold=Config.CELLPOSE_FLOW_THRESHOLD,
                cellprob_threshold=Config.CELLPOSE_CELLPROB_THRESHOLD
            )

            features = self._extract_features(masks[0], frame, frame_idx)
            self.frame_detections[frame_idx] = features
            return features
        except Exception as e:
            logger.error(f"Detection error: {e}")
            raise e

    def _extract_features(self, masks, original_frame, frame_idx):
        features = []
        max_cells = min(masks.max(), Config.MAX_CELLS_PER_FRAME)

        for cell_id in range(1, max_cells + 1):
            try:
                cell_mask = (masks == cell_id).astype(np.uint8)
                contours, _ = cv2.findContours(cell_mask, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
                if not contours:
                    continue

                contour = max(contours, key=cv2.contourArea)
                M = cv2.moments(contour)
                if M["m00"] == 0:
                    continue

                cx = int(M["m10"] / M["m00"])
                cy = int(M["m01"] / M["m00"])
                x, y, w, h = cv2.boundingRect(contour)

                # Calculate intensity features from original frame
                intensity_values = original_frame[cell_mask.astype(bool)]
                if len(intensity_values) == 0:
                    continue

                features.append({
                    "id": cell_id,
                    "frame": frame_idx,
                    "contour": contour,
                    "centroid": (cx, cy),
                    "bbox": (x, y, w, h),
                    "area": cv2.contourArea(contour),
                    "aspect_ratio": w / float(h) if h > 0 else 1.0,
                    "mask": cell_mask,
                    "intensity_mean": np.mean(intensity_values),
                    "intensity_max": np.max(intensity_values),
                    "intensity_min": np.min(intensity_values),
                    "intensity_std": np.std(intensity_values)
                })

                # Update progress
                progress = int((cell_id / max_cells) * 100)
                self.signals.progress.emit(progress)

            except Exception as e:
                logger.warning(f"Error processing cell {cell_id}: {e}")
                continue

        return features

    def get_detections_for_frame(self, frame_idx):
        """Return detections for a specific frame"""
        return self.frame_detections.get(frame_idx, [])

    def clear_detections(self):
        """Clear all stored detections"""
        self.frame_detections = {}