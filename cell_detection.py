"""Cellpose segmentation and compact frame-level measurements.

The expensive segmentation step is intentionally separated from tracking. A
full analysis can use Cellpose on anchor frames and optical flow between them.
This keeps the original Cellpose-based measurements while avoiding thousands
of unnecessary model evaluations on smooth videos.
"""
import logging
import cv2
import numpy as np
from skimage import exposure
from config import Config

logger = logging.getLogger(__name__)


class CellDetector:
    """Cellpose-backed detector that converts an image into cell masks plus morphology and original-image intensity measurements."""
    def __init__(self, model_type=None, use_gpu=None):
        self.model_type = model_type or Config.CELLPOSE_MODEL
        self.use_gpu = use_gpu
        self.model = None
        self.frame_detections = {}
        self._clahe = cv2.createCLAHE(clipLimit=2.0, tileGridSize=(8, 8))
        self._load_model()

    def _load_model(self):
        errors = []
        try:
            from cellpose import models, core
            if self.use_gpu is None:
                self.use_gpu = core.use_gpu()
        except Exception as exc:
            raise RuntimeError(
                "Cellpose/PyTorch could not be loaded. On Windows, make sure "
                "PyTorch is initialized before PyQt5 and follow "
                "docs/WINDOWS_SETUP.md. Original error: " + str(exc)
            ) from exc
        for name in dict.fromkeys([self.model_type, "cyto2", "cyto"]):
            try:
                self.model = models.CellposeModel(gpu=self.use_gpu, model_type=name)
                self.model_type = name
                logger.info("Loaded Cellpose model %s, GPU=%s", name, self.use_gpu)
                return
            except Exception as exc:
                errors.append(f"{name}: {exc}")
        raise RuntimeError("Unable to initialize Cellpose. " + " | ".join(errors))

    def preprocess(self, frame, enhance=None, channel="Gray"):
        """Prepare an image for segmentation without altering the original data used for quantitative intensity measurements."""
        enhance = Config.USE_CONTRAST_ENHANCEMENT if enhance is None else enhance
        if frame.ndim == 3:
            if channel == "Red":
                gray = frame[:, :, 0]
            elif channel == "Green":
                gray = frame[:, :, 1]
            elif channel == "Blue":
                gray = frame[:, :, 2]
            else:
                gray = cv2.cvtColor(frame, cv2.COLOR_RGB2GRAY)
        else:
            gray = frame
        if enhance:
            # Keep the original adaptive-contrast behavior so optimization does
            # not silently change the segmentation model input. The major speed
            # gain comes from reducing unnecessary Cellpose evaluations.
            gray = exposure.equalize_adapthist(gray, clip_limit=Config.CONTRAST_CLIP_LIMIT)
            gray = np.clip(gray * 255, 0, 255).astype(np.uint8)
        else:
            gray = self._to_uint8(gray)
        return gray

    @staticmethod
    def _to_uint8(image):
        image = np.asarray(image)
        if image.dtype == np.uint8:
            return image
        if image.dtype == np.uint16:
            return (image / 257.0).clip(0, 255).astype(np.uint8)
        return cv2.normalize(image, None, 0, 255, cv2.NORM_MINMAX).astype(np.uint8)

    def detect(self, frame, frame_idx=0, diameter=None, flow_threshold=None, cellprob_threshold=None, enhance=None, channel="Gray"):
        """Run Cellpose segmentation and extract measurements from the original image."""
        if self.model is None:
            raise RuntimeError("Cellpose model is not initialized.")
        image = self.preprocess(frame, enhance, channel)
        result = self.model.eval(
            [image],
            diameter=Config.CELLPOSE_DIAMETER if diameter is None else diameter,
            flow_threshold=Config.CELLPOSE_FLOW_THRESHOLD if flow_threshold is None else flow_threshold,
            cellprob_threshold=Config.CELLPOSE_CELLPROB_THRESHOLD if cellprob_threshold is None else cellprob_threshold,
            channels=[0, 0],
        )
        masks = result[0] if isinstance(result, tuple) else result
        if isinstance(masks, list):
            masks = masks[0]
        cells = self._extract_features(np.asarray(masks), frame, frame_idx, channel=channel)
        return cells

    def detect_batch(self, frames, frame_indices=None, diameter=None, flow_threshold=None, cellprob_threshold=None, enhance=None, channel="Gray", batch_size=None):
        """Segment several frames in one Cellpose call.

        Batching is especially helpful on CUDA because the model spends less
        time being launched for each individual frame. Results are still
        returned in frame order, so the tracking logic does not change.
        """
        if not frames:
            return []
        if frame_indices is None:
            frame_indices = list(range(len(frames)))
        if len(frame_indices) != len(frames):
            raise ValueError("frame_indices must match frames")
        images = [self.preprocess(frame, enhance, channel) for frame in frames]
        result = self.model.eval(
            images,
            batch_size=int(batch_size or (Config.CELLPOSE_BATCH_SIZE_GPU if self.use_gpu else Config.CELLPOSE_BATCH_SIZE_CPU)),
            diameter=Config.CELLPOSE_DIAMETER if diameter is None else diameter,
            flow_threshold=Config.CELLPOSE_FLOW_THRESHOLD if flow_threshold is None else flow_threshold,
            cellprob_threshold=Config.CELLPOSE_CELLPROB_THRESHOLD if cellprob_threshold is None else cellprob_threshold,
            channels=[0, 0],
        )
        masks = result[0] if isinstance(result, tuple) else result
        if isinstance(masks, np.ndarray) and masks.ndim == 3:
            masks = list(masks)
        elif not isinstance(masks, (list, tuple)):
            masks = [masks]
        return [
            self._extract_features(np.asarray(mask), frame, int(frame_idx), channel=channel)
            for frame, frame_idx, mask in zip(frames, frame_indices, masks)
        ]

    @staticmethod
    def _intensity_channel(frame, channel="Gray"):
        """Return the raw measurement channel without contrast normalization.

        Segmentation preprocessing may use adaptive contrast, but quantitative
        intensity should come from the original acquisition values. This keeps
        intensity comparable across frames and prevents CLAHE from fabricating
        brightness changes.
        """
        if frame.ndim == 2:
            arr = frame
        elif channel == "Red":
            arr = frame[:, :, 0]
        elif channel == "Green":
            arr = frame[:, :, 1]
        elif channel == "Blue":
            arr = frame[:, :, 2]
        else:
            arr = cv2.cvtColor(frame, cv2.COLOR_RGB2GRAY)
        arr = np.asarray(arr)
        if np.issubdtype(arr.dtype, np.integer):
            return arr.astype(np.float32)
        arr = arr.astype(np.float32)
        if np.nanmax(arr) <= 1.5:
            arr *= 255.0
        return arr

    def _extract_features(self, masks, original_frame, frame_idx, channel="Gray"):
        if masks.size == 0:
            return []
        labels = np.asarray(masks)
        if labels.ndim != 2:
            return []
        max_label = int(labels.max())
        if max_label <= 0:
            return []

        ys, xs = np.nonzero(labels)
        flat_labels = labels[ys, xs].astype(np.int32, copy=False)
        area = np.bincount(flat_labels, minlength=max_label + 1)
        valid_labels = np.flatnonzero(area[1:] >= 3) + 1
        if valid_labels.size == 0:
            return []
        valid_labels = valid_labels[:Config.MAX_CELLS_PER_FRAME]

        # Compute geometry for every label in one vectorized pass. Using
        # bincount/minimum.at/maximum.at avoids scanning the full image once
        # per cell, which is a major cost on high-resolution microscopy frames.
        sum_x = np.bincount(flat_labels, weights=xs, minlength=max_label + 1)
        sum_y = np.bincount(flat_labels, weights=ys, minlength=max_label + 1)
        cx_all = sum_x / np.maximum(area, 1)
        cy_all = sum_y / np.maximum(area, 1)

        min_x = np.full(max_label + 1, labels.shape[1], dtype=np.int32)
        min_y = np.full(max_label + 1, labels.shape[0], dtype=np.int32)
        max_x = np.zeros(max_label + 1, dtype=np.int32)
        max_y = np.zeros(max_label + 1, dtype=np.int32)
        np.minimum.at(min_x, flat_labels, xs)
        np.minimum.at(min_y, flat_labels, ys)
        np.maximum.at(max_x, flat_labels, xs)
        np.maximum.at(max_y, flat_labels, ys)

        intensity_frame = self._intensity_channel(original_frame, channel)
        raw_channels = {}
        if original_frame.ndim == 3 and original_frame.shape[2] >= 3:
            raw_channels = {
                "red": original_frame[:, :, 0].astype(np.float32),
                "green": original_frame[:, :, 1].astype(np.float32),
                "blue": original_frame[:, :, 2].astype(np.float32),
            }
        cells = []
        frame_h, frame_w = labels.shape[:2]
        frame_area = float(frame_h * frame_w)

        for label in valid_labels:
            label = int(label)
            x0, x1 = int(min_x[label]), int(max_x[label])
            y0, y1 = int(min_y[label]), int(max_y[label])
            if x1 < x0 or y1 < y0:
                continue
            crop_mask = (labels[y0:y1 + 1, x0:x1 + 1] == label).astype(np.uint8)
            contours, _ = cv2.findContours(crop_mask, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
            if not contours:
                continue
            contour_local = max(contours, key=cv2.contourArea)
            contour = contour_local.copy()
            contour[:, 0, 0] += x0
            contour[:, 0, 1] += y0
            contour_area = float(cv2.contourArea(contour_local))
            perimeter = float(cv2.arcLength(contour_local, True))
            w = x1 - x0 + 1
            h = y1 - y0 + 1
            n = float(area[label])
            mask_bool = crop_mask.astype(bool)
            values = intensity_frame[y0:y1 + 1, x0:x1 + 1][mask_bool].astype(np.float64)
            if values.size == 0:
                continue

            # Background is estimated from a narrow ring around the cell. The
            # ring is intentionally local so illumination gradients are not
            # mistaken for biological intensity differences.
            ring = cv2.dilate(crop_mask, np.ones((5, 5), np.uint8), iterations=1).astype(bool)
            ring &= ~mask_bool
            background_values = intensity_frame[y0:y1 + 1, x0:x1 + 1][ring].astype(np.float64)
            background_mean = float(np.median(background_values)) if background_values.size else float(np.median(values))
            background_std = float(np.std(background_values)) if background_values.size > 1 else np.nan
            mean_intensity = float(np.mean(values))
            corrected_mean = float(mean_intensity - background_mean)
            integrated = float(np.sum(values))
            integrated_corrected = float(np.sum(values - background_mean))
            snr = corrected_mean / max(background_std, 1e-6) if np.isfinite(background_std) else np.nan

            def channel_stats(arr):
                vals = arr[y0:y1 + 1, x0:x1 + 1][mask_bool].astype(np.float64)
                if vals.size == 0:
                    return np.nan, np.nan, np.nan
                ch_ring = cv2.dilate(crop_mask, np.ones((5, 5), np.uint8), iterations=1).astype(bool)
                ch_ring &= ~mask_bool
                bg = arr[y0:y1 + 1, x0:x1 + 1][ch_ring].astype(np.float64)
                bgm = float(np.median(bg)) if bg.size else float(np.median(vals))
                return float(np.mean(vals)), float(np.mean(vals) - bgm), float(np.sum(vals - bgm))

            channel_values = {}
            if raw_channels:
                for name, arr in raw_channels.items():
                    mean_v, corrected_v, integrated_v = channel_stats(arr)
                    channel_values[f"{name}_mean"] = mean_v
                    channel_values[f"{name}_corrected_mean"] = corrected_v
                    channel_values[f"{name}_integrated"] = integrated_v
                # Pixel-wise fluorescence co-expression is useful when two
                # markers are recorded in separate RGB channels. Pearson
                # correlation is reported only when there is enough variation
                # to make it meaningful. It is a descriptive measurement, not
                # proof of molecular interaction.
                names = list(raw_channels)
                for i in range(len(names)):
                    for j in range(i + 1, len(names)):
                        a = raw_channels[names[i]][y0:y1 + 1, x0:x1 + 1][mask_bool].astype(np.float64)
                        b = raw_channels[names[j]][y0:y1 + 1, x0:x1 + 1][mask_bool].astype(np.float64)
                        corr = np.nan
                        if a.size >= 8 and np.std(a) > 1e-9 and np.std(b) > 1e-9:
                            corr = float(np.corrcoef(a, b)[0, 1])
                        channel_values[f"Pearson_{names[i]}_{names[j]}"] = corr
                channel_values["fluorescence_quality"] = float(max(0.0, min(1.0, snr / 10.0))) if np.isfinite(snr) else np.nan

            convex_area = float(cv2.contourArea(cv2.convexHull(contour_local)))
            circularity = (4.0 * np.pi * contour_area / (perimeter * perimeter)) if perimeter > 0 else 0.0
            solidity = contour_area / convex_area if convex_area > 0 else 0.0
            extent = contour_area / float(w * h) if w and h else 0.0
            aspect_ratio = float(max(w, h) / max(1, min(w, h)))
            area_fraction = n / frame_area
            border_touching = x0 <= 0 or y0 <= 0 or x1 >= frame_w - 1 or y1 >= frame_h - 1

            # Quality is a soft score for review and tracking. Only extremely
            # implausible masks are rejected. Real cells can be elongated,
            # irregular, or touch the border, so those properties alone are not
            # treated as errors.
            artifact_candidate = bool(
                area_fraction > Config.MAX_MASK_AREA_FRACTION or
                (aspect_ratio > Config.MAX_MASK_ASPECT_RATIO and n > 100) or
                (extent < Config.MIN_MASK_EXTENT and n > Config.MIN_MASK_AREA_FOR_ARTIFACT)
            )
            shape_score = (
                0.35 * np.clip(circularity, 0, 1) +
                0.30 * np.clip(solidity, 0, 1) +
                0.20 * np.clip(extent * 2.0, 0, 1) +
                0.15 * (0.0 if artifact_candidate else 1.0)
            )

            # Very large frame-filling masks and obvious text-like strips are
            # the main distractions Cellpose can return in microscope overlays.
            # Keep borderline objects but exclude only the extreme cases.
            if area_fraction > Config.HARD_REJECT_MASK_AREA_FRACTION or (
                aspect_ratio > Config.HARD_REJECT_MASK_ASPECT_RATIO and extent < 0.25
            ):
                continue

            cells.append({
                "id": label,
                "frame": int(frame_idx),
                "centroid": (float(cx_all[label]), float(cy_all[label])),
                "bbox": (x0, y0, int(w), int(h)),
                "area": int(area[label]),
                "aspect_ratio": aspect_ratio,
                "circularity": float(circularity),
                "solidity": float(solidity),
                "extent": float(extent),
                "shape_score": float(shape_score),
                "border_touching": bool(border_touching),
                "artifact_candidate": bool(artifact_candidate),
                "contour": contour,
                "intensity_mean": mean_intensity,
                "intensity_median": float(np.median(values)),
                "intensity_max": float(np.max(values)),
                "intensity_min": float(np.min(values)),
                "intensity_std": float(np.std(values)),
                "background_mean": background_mean,
                "background_std": background_std,
                "intensity_corrected_mean": corrected_mean,
                "integrated_intensity": integrated,
                "integrated_intensity_corrected": integrated_corrected,
                "intensity_snr": float(snr) if np.isfinite(snr) else np.nan,
                **channel_values,
                "intensity_channel": channel,
                "intensity_source": "segmentation_mask",
                "source": "detected",
                "interpolated": False,
            })
        return cells

    def set_device(self, use_gpu):
        """Switch the Cellpose model between the requested GPU and CPU execution modes."""
        use_gpu = bool(use_gpu)
        if self.model is not None and self.use_gpu == use_gpu:
            return
        self.use_gpu = use_gpu
        self.model = None
        self._load_model()

    def clear(self):
        self.frame_detections.clear()
