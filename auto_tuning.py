"""Automatic acquisition and analysis calibration.

The goal is to make the normal workflow start from the data rather than from a
list of unexplained Cellpose numbers. Calibration samples a small number of
frames, measures image quality and object geometry, and converts those
measurements into sensible starting values for segmentation, tracking, and
spatial analysis.

The calibration is deliberately lightweight. It does not run the complete
video, and it never stores the sampled frames after calibration.
"""
from dataclasses import dataclass, asdict
import math
import numpy as np
import cv2

from config import Config


@dataclass
class CalibrationResult:
    """Container for acquisition-specific parameters inferred from representative frames. Values are recommendations, not claims that the image contains a particular biological cell type."""
    channel: str
    contrast_enhancement: bool
    cell_diameter: int
    flow_threshold: float
    cellprob_threshold: float
    tracking_range: float
    max_frame_gap: int
    interaction_distance: float
    detection_interval: int
    estimated_cell_count: float
    estimated_cell_diameter: float
    estimated_motion_per_frame: float
    mean_intensity: float
    contrast: float
    edge_density: float
    median_circularity: float
    signal_profile: str
    sample_frames: int
    confidence: str
    notes: list

    def to_dict(self):
        return asdict(self)


class AutoTuner:
    """Infer practical defaults from a small sample of the recording."""

    CHANNELS = ("Gray", "Red", "Green", "Blue")

    def calibrate(self, frames, fps=30.0, width=0, height=0, frame_indices=None):
        """Sample representative frames and infer conservative starting parameters for the requested recording."""
        if frame_indices is None:
            frame_indices = list(range(len(frames)))
        valid = [(f, int(i)) for f, i in zip(frames, frame_indices) if f is not None]
        frames = [f for f, _ in valid]
        frame_indices = [i for _, i in valid]
        if not frames:
            raise ValueError("No frames were available for automatic calibration.")

        channel_scores = {name: [] for name in self.CHANNELS}
        stats = []
        component_diameters = []
        component_counts = []
        edge_scores = []
        circularities = []
        centroids_by_frame = []

        for frame in frames:
            channels = self._channels(frame)
            best_centroids = None
            best_score = -1.0
            for name, image in channels.items():
                image_u8 = self._to_u8(image)
                score = self._channel_score(image_u8)
                channel_scores[name].append(score)
                if score > best_score:
                    best_score = score
                    best_centroids = self._rough_centroids(image_u8)
            centroids_by_frame.append(best_centroids or [])

        channel = max(channel_scores, key=lambda k: np.mean(channel_scores[k]))
        selected = [self._to_u8(self._channels(f)[channel]) for f in frames]

        for image in selected:
            mean = float(np.mean(image))
            std = float(np.std(image))
            p1, p99 = np.percentile(image, [1, 99])
            contrast = float((p99 - p1) / 255.0)
            edges = cv2.Canny(image, 50, 150)
            edge_density = float(np.mean(edges > 0))
            count, diameters, frame_circularities = self._object_geometry(image)
            component_counts.append(count)
            component_diameters.extend(diameters)
            circularities.extend(frame_circularities)
            edge_scores.append(edge_density)
            stats.append((mean, std, contrast))

        mean_intensity = float(np.mean([s[0] for s in stats]))
        contrast = float(np.mean([s[2] for s in stats]))
        edge_density = float(np.mean(edge_scores))
        median_circularity = float(np.median(circularities)) if circularities else 0.0
        sample_scale = max(1.0, max(float(width), float(height)) / max(1.0, float(max(frames[0].shape[:2]))))
        estimated_diameter = self._robust_diameter(component_diameters) * sample_scale
        motion = self._estimate_motion(centroids_by_frame, frame_indices) * sample_scale
        if estimated_diameter <= 0:
            estimated_diameter = Config.CELLPOSE_DIAMETER

        # Cellpose diameter is a model scale estimate, so keep it conservative.
        cell_diameter = int(np.clip(round(estimated_diameter), 8, 150))
        if estimated_diameter < 8 or estimated_diameter > 150:
            cell_diameter = Config.CELLPOSE_DIAMETER

        use_contrast = contrast < 0.28 or np.mean([s[1] for s in stats]) < 25

        # Keep Cellpose's validated defaults rather than aggressively tuning
        # model thresholds from weak image statistics. Diameter, channel and
        # preprocessing are much safer parameters to infer automatically.
        flow = Config.CELLPOSE_FLOW_THRESHOLD
        cellprob = Config.CELLPOSE_CELLPROB_THRESHOLD

        tracking_range = max(cell_diameter * 1.8, motion * 2.5, 12.0)
        tracking_range = float(np.clip(tracking_range, 12, 250))
        max_gap = 2 if motion < cell_diameter else 3

        # Cellpose is the expensive part of the pipeline. Choose a conservative
        # anchor interval from observed motion rather than forcing a fixed value.
        # Faster motion gets more frequent anchors so trajectory quality is not
        # sacrificed for speed.
        # Target at most about half a cell diameter of motion between anchor
        # detections. This is based on motion per *video frame*, not the raw
        # displacement between calibration samples.
        if motion <= 1e-6:
            detection_interval = Config.MAX_ANCHOR_INTERVAL
        else:
            target_interval = 0.5 * cell_diameter / motion
            detection_interval = int(np.clip(round(target_interval), 3, Config.MAX_ANCHOR_INTERVAL))

        # Interaction distance is more useful when expressed relative to cell
        # size than as a universal pixel constant.
        interaction_distance = float(np.clip(cell_diameter * 1.5, 15, 300))

        confidence = self._confidence(
            estimated_diameter, contrast, len(component_diameters), motion
        )
        signal_profile = self._signal_profile(mean_intensity, contrast, edge_density)
        notes = [
            f"Selected {channel.lower()} channel from contrast and edge structure.",
            f"Estimated cell diameter: {cell_diameter} px at full video resolution.",
            f"The sample looks like {signal_profile}; median object circularity was {median_circularity:.2f}.",
            "Tracking range and interaction distance were scaled from the estimated cell size.",
            f"Recommended Cellpose anchor interval: every {detection_interval} frame(s); optical flow fills the frames between anchors.",
        ]
        if use_contrast:
            notes.append("The sample appears low contrast, so adaptive contrast enhancement was enabled.")
        if confidence != "High":
            notes.append("Confidence is limited. Review the preview before a long run.")

        return CalibrationResult(
            channel=channel,
            contrast_enhancement=use_contrast,
            cell_diameter=cell_diameter,
            flow_threshold=float(round(flow, 2)),
            cellprob_threshold=float(round(cellprob, 2)),
            tracking_range=float(round(tracking_range, 1)),
            max_frame_gap=int(max_gap),
            interaction_distance=float(round(interaction_distance, 1)),
            detection_interval=detection_interval,
            estimated_cell_count=float(np.mean(component_counts)),
            estimated_cell_diameter=float(round(estimated_diameter, 1)),
            estimated_motion_per_frame=float(round(motion, 2)),
            mean_intensity=float(round(mean_intensity, 1)),
            contrast=float(round(contrast, 3)),
            edge_density=float(round(edge_density, 3)),
            median_circularity=float(round(median_circularity, 3)),
            signal_profile=signal_profile,
            sample_frames=len(frames),
            confidence=confidence,
            notes=notes,
        )

    @staticmethod
    def _channels(frame):
        if frame.ndim == 2:
            return {"Gray": frame, "Red": frame, "Green": frame, "Blue": frame}
        if frame.shape[2] == 4:
            frame = frame[:, :, :3]
        # The project stores frames as RGB.
        return {
            "Gray": cv2.cvtColor(frame, cv2.COLOR_RGB2GRAY),
            "Red": frame[:, :, 0],
            "Green": frame[:, :, 1],
            "Blue": frame[:, :, 2],
        }

    @staticmethod
    def _to_u8(image):
        image = np.asarray(image)
        if image.dtype == np.uint8:
            return image
        image = cv2.normalize(image, None, 0, 255, cv2.NORM_MINMAX)
        return image.astype(np.uint8)

    @staticmethod
    def _channel_score(image):
        p1, p99 = np.percentile(image, [1, 99])
        spread = (p99 - p1) / 255.0
        std = float(np.std(image)) / 64.0
        edges = float(np.mean(cv2.Canny(image, 50, 150) > 0))
        return float(spread * 0.55 + min(std, 1.5) * 0.25 + min(edges * 5, 1.0) * 0.20)

    @staticmethod
    def _object_geometry(image):
        # A rough foreground estimate is enough for calibration. This is not
        # used as the final segmentation mask.
        blur = cv2.GaussianBlur(image, (0, 0), 1.2)
        _, binary = cv2.threshold(blur, 0, 255, cv2.THRESH_BINARY + cv2.THRESH_OTSU)
        if np.mean(binary > 0) > 0.65:
            binary = cv2.bitwise_not(binary)
        binary = cv2.morphologyEx(binary, cv2.MORPH_OPEN, np.ones((3, 3), np.uint8))
        binary = cv2.morphologyEx(binary, cv2.MORPH_CLOSE, np.ones((3, 3), np.uint8))
        num, labels, stats, _ = cv2.connectedComponentsWithStats(binary, 8)
        areas = stats[1:, cv2.CC_STAT_AREA]
        areas = areas[(areas >= 20) & (areas <= image.size * 0.15)]
        if len(areas) == 0:
            return 0, [], []
        diameters = [2.0 * math.sqrt(float(a) / math.pi) for a in areas]
        circularities = []
        for i in range(1, num):
            area = float(stats[i, cv2.CC_STAT_AREA])
            if area < 20 or area > image.size * 0.15:
                continue
            mask = np.uint8(labels == i)
            contours, _ = cv2.findContours(mask, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
            if not contours:
                continue
            perimeter = cv2.arcLength(max(contours, key=cv2.contourArea), True)
            if perimeter > 0:
                circularities.append(float(4.0 * math.pi * area / (perimeter * perimeter)))
        return len(areas), diameters, circularities

    def _rough_centroids(self, image):
        blur = cv2.GaussianBlur(image, (0, 0), 1.2)
        _, binary = cv2.threshold(blur, 0, 255, cv2.THRESH_BINARY + cv2.THRESH_OTSU)
        if np.mean(binary > 0) > 0.65:
            binary = cv2.bitwise_not(binary)
        num, labels, stats, centroids = cv2.connectedComponentsWithStats(binary, 8)
        result = []
        for i in range(1, num):
            area = stats[i, cv2.CC_STAT_AREA]
            if 20 <= area <= image.size * 0.10:
                result.append(tuple(centroids[i]))
        return result[:500]

    @staticmethod
    def _robust_diameter(values):
        if not values:
            return 0.0
        values = np.asarray(values, dtype=float)
        values = values[np.isfinite(values)]
        if values.size == 0:
            return 0.0
        q1, q3 = np.percentile(values, [25, 75])
        values = values[(values >= q1 * 0.55) & (values <= q3 * 1.8)]
        return float(np.median(values)) if values.size else 0.0

    @staticmethod
    def _signal_profile(mean_intensity, contrast, edge_density):
        if contrast < 0.18:
            return "low-contrast"
        if edge_density > 0.12:
            return "high-detail"
        if mean_intensity < 70 and contrast > 0.30:
            return "dark-background"
        return "moderate-contrast"

    @staticmethod
    def _estimate_motion(centroids_by_frame, frame_indices=None):
        motions = []
        if frame_indices is None:
            frame_indices = list(range(len(centroids_by_frame)))
        for a, b, ia, ib in zip(centroids_by_frame, centroids_by_frame[1:], frame_indices, frame_indices[1:]):
            if not a or not b or ib <= ia:
                continue
            pa = np.asarray(a, dtype=float)
            pb = np.asarray(b, dtype=float)
            distances = np.linalg.norm(pa[:, None, :] - pb[None, :, :], axis=2)
            nearest = distances.min(axis=1)
            if nearest.size:
                motions.append(float(np.median(nearest)) / float(ib - ia))
        return float(np.median(motions)) if motions else 0.0

    @staticmethod
    def _confidence(diameter, contrast, geometry_count, motion):
        score = 0
        if 8 <= diameter <= 100:
            score += 1
        if contrast >= 0.18:
            score += 1
        if geometry_count >= 10:
            score += 1
        if motion < max(diameter * 2, 40):
            score += 1
        return "High" if score >= 4 else "Medium" if score >= 2 else "Low"
