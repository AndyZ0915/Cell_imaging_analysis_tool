"""Spatial proximity and relative-location analysis.

Proximity is a measurable spatial relationship, not proof of biological
interaction. Relative motion is calculated from persistent track identities.
"""
import numpy as np
from scipy.spatial import cKDTree


class InteractionDetector:
    """Measures spatial proximity between persistent cells and summarizes sustained pairwise proximity events."""
    def __init__(self, threshold=50.0):
        self.interaction_threshold = float(threshold)

    def update_threshold(self, value):
        self.interaction_threshold = float(value)

    def detect_interactions(self, cells):
        """Find cells that are within the configured spatial proximity threshold on the current frame."""
        if len(cells) < 2:
            return []
        points = np.asarray([c["centroid"] for c in cells], dtype=float)
        pairs = cKDTree(points).query_pairs(self.interaction_threshold)
        return [{
            "cell1": cells[i]["id"],
            "cell2": cells[j]["id"],
            "track1": cells[i].get("track_id"),
            "track2": cells[j].get("track_id"),
            "distance": float(np.linalg.norm(points[i] - points[j])),
            "centroid1": tuple(points[i]),
            "centroid2": tuple(points[j]),
        } for i, j in pairs]

    def analyze_tracks(self, track_manager, width, height, fps=1.0):
        """Create per-frame movement, shape, intensity and neighbor metrics."""
        rows = []
        frame_cells = {}
        for track_id, track in track_manager.tracks.items():
            if not track:
                continue
            x0, y0 = track[0]["data"]["centroid"]
            for index, entry in enumerate(track):
                cell = entry["data"]
                x, y = cell["centroid"]
                if index:
                    previous_entry = track[index - 1]
                    previous = previous_entry["data"]["centroid"]
                    frame_gap = max(1, int(entry["frame"] - previous_entry["frame"]))
                else:
                    previous = (x, y)
                    frame_gap = 1
                dx, dy = x - x0, y - y0
                step = float(np.hypot(x - previous[0], y - previous[1]))
                speed_px_frame = step / frame_gap
                rows.append({
                    "Track_ID": track_id,
                    "Frame": entry["frame"],
                    "Time_Seconds": entry["frame"] / max(float(fps), 1e-9),
                    "Cell_ID": cell["id"],
                    "X": x, "Y": y,
                    "Relative_X": dx, "Relative_Y": dy,
                    "Normalized_X": x / width if width else np.nan,
                    "Normalized_Y": y / height if height else np.nan,
                    "Relative_Distance": float(np.hypot(dx, dy)),
                    "Step_Distance": step,
                    "Frame_Gap": frame_gap,
                    "Speed_Pixels_Per_Frame": speed_px_frame,
                    "Speed_Pixels_Per_Second": speed_px_frame * fps,
                    "Area": cell.get("area"),
                    "Aspect_Ratio": cell.get("aspect_ratio"),
                    "Circularity": cell.get("circularity"),
                    "Solidity": cell.get("solidity"),
                    "Shape_Score": cell.get("shape_score"),
                    "Border_Touching": cell.get("border_touching"),
                    "Artifact_Candidate": cell.get("artifact_candidate"),
                    "Intensity_Mean": cell.get("intensity_mean"),
                    "Intensity_Median": cell.get("intensity_median"),
                    "Intensity_Corrected_Mean": cell.get("intensity_corrected_mean"),
                    "Integrated_Intensity": cell.get("integrated_intensity"),
                    "Integrated_Intensity_Corrected": cell.get("integrated_intensity_corrected"),
                    "Intensity_SNR": cell.get("intensity_snr"),
                    "Intensity_Channel": cell.get("intensity_channel"),
                    "Intensity_Source": cell.get("intensity_source"),
                    "Source": cell.get("source", "detected"),
                    "Interpolated": bool(cell.get("interpolated", False)),
                    "Reappeared": bool(cell.get("reappeared", False)),
                    "Parent_Track_ID": cell.get("parent_track_id"),
                    "Track_Length": len(track),
                })
                frame_cells.setdefault(entry["frame"], []).append((track_id, (x, y)))
        nearest = {}
        for frame, items in frame_cells.items():
            if len(items) == 1:
                nearest[(frame, items[0][0])] = np.nan
                continue
            points = np.asarray([point for _, point in items], dtype=float)
            distances, _ = cKDTree(points).query(points, k=2)
            for i, (track_id, _) in enumerate(items):
                nearest[(frame, track_id)] = float(distances[i, 1])
        for row in rows:
            row["Nearest_Neighbor_Distance"] = nearest.get((row["Frame"], row["Track_ID"]), np.nan)
        return rows

    def summarize_interactions(self, detections):
        """Summarize persistent proximity events by Track ID.

        Proximity is reported as a measurable spatial event, not proof of
        physical or molecular interaction.
        """
        frame_pairs = {}
        for frame, cells in sorted(detections.items()):
            for item in self.detect_interactions(cells):
                a, b = item.get("track1"), item.get("track2")
                if a is None or b is None or a == b:
                    continue
                pair = tuple(sorted((int(a), int(b))))
                frame_pairs.setdefault(pair, []).append((int(frame), float(item["distance"])))
        rows = []
        for pair, observations in frame_pairs.items():
            observations.sort()
            start = prev = observations[0][0]
            distances = [observations[0][1]]
            runs = []
            for frame, distance in observations[1:]:
                if frame == prev + 1:
                    distances.append(distance)
                else:
                    runs.append((start, prev, distances))
                    start = frame
                    distances = [distance]
                prev = frame
            runs.append((start, prev, distances))
            for start, end, ds in runs:
                rows.append({"Track_1": pair[0], "Track_2": pair[1],
                             "Start_Frame": start, "End_Frame": end,
                             "Duration_Frames": end - start + 1,
                             "Mean_Distance": float(np.mean(ds)),
                             "Minimum_Distance": float(np.min(ds))})
        return rows
