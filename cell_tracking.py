"""Identity tracking plus conservative lineage/event detection.

The tracker distinguishes three different things that are easy to confuse:

* a normal frame-to-frame match,
* a cell that genuinely disappears from the observable field, and
* a possible division where one parent becomes two daughters.

The last two are reported as *events*, not silently forced into a track. A
microscope image alone cannot prove that a disappearance was biological death,
so the event classifier uses labels such as ``possible_death`` and
``likely_exit`` rather than pretending to know the cause.
"""
from collections import defaultdict
import numpy as np
from scipy.optimize import linear_sum_assignment
from config import Config


class TrackManager:
    """Maintains persistent cell identities across frames and records reappearances, exits, possible deaths, and conservative division and lineage events."""
    def __init__(self, tracking_range=None, max_frame_gap=None):
        self.tracking_range = float(Config.TRACKING_RANGE if tracking_range is None else tracking_range)
        self.max_frame_gap = int(Config.MAX_FRAME_GAP if max_frame_gap is None else max_frame_gap)
        self.reset()

    def reset(self):
        self.tracks = defaultdict(list)
        self.active_tracks = {}
        self.frame_tracks = {}
        self.next_id = 1
        self.frame_count = 0
        self.video_width = 0
        self.video_height = 0
        self.events = []
        self.lineage = {}
        self.dormant_tracks = {}
        self.dormant_since = {}

    def initialize(self, frame_idx, cells, width=0, height=0):
        self.reset()
        self.video_width = width
        self.video_height = height
        self._add_new(frame_idx, cells)
        self.frame_count = frame_idx

    def _add_new(self, frame_idx, cells, parent_id=None, event_type=None):
        entries = []
        for cell in cells:
            if self.next_id > Config.MAX_TRACKS:
                break
            track_id = self.next_id
            self.next_id += 1
            cell["track_id"] = track_id
            if parent_id is not None:
                cell["parent_track_id"] = parent_id
                cell["event_at_start"] = event_type or "division"
                self.lineage[track_id] = parent_id
            elif frame_idx > 0:
                cell["event_at_start"] = "appearance"
                self.events.append({"event": "appearance", "track_id": track_id, "frame": int(frame_idx), "reason": "new_detection"})
            self.tracks[track_id].append({"frame": frame_idx, "data": cell})
            self.active_tracks[track_id] = cell
            entries.append((track_id, cell))
        self.frame_tracks.setdefault(frame_idx, []).extend(entries)

    @staticmethod
    def _centroid_distance(a, b):
        return float(np.hypot(a[0] - b[0], a[1] - b[1]))

    def _looks_like_division(self, parent, daughters):
        """Conservative split test based on geometry and area conservation."""
        if len(daughters) != 2:
            return False
        p = parent["centroid"]
        d1, d2 = daughters
        c1, c2 = d1["centroid"], d2["centroid"]
        midpoint = ((c1[0] + c2[0]) / 2.0, (c1[1] + c2[1]) / 2.0)
        if self._centroid_distance(p, midpoint) > self.tracking_range * 0.8:
            return False
        if self._centroid_distance(c1, c2) > self.tracking_range * 1.8:
            return False
        parent_area = float(parent.get("area", 0))
        daughter_area = float(d1.get("area", 0) + d2.get("area", 0))
        if parent_area <= 0 or daughter_area <= 0:
            return False
        ratio = daughter_area / parent_area
        # Segmentation masks rarely conserve area perfectly. Keep this wide
        # enough for shape changes but narrow enough to reject most crossings.
        if not 0.45 <= ratio <= 1.75:
            return False
        if min(d1.get("area", 0), d2.get("area", 0)) < parent_area * 0.18:
            return False
        return True

    def _record_end(self, track_id, frame_idx, reason="disappearance"):
        track = self.tracks.get(track_id, [])
        if not track:
            return
        last = track[-1]["data"]
        x, y = last["centroid"]
        margin = max(2.0, min(self.video_width or 1, self.video_height or 1) * 0.03)
        near_border = (
            x <= margin or y <= margin or
            x >= (self.video_width - 1 - margin) or
            y >= (self.video_height - 1 - margin)
        )
        history = [e["data"] for e in track[-5:]]
        intensities = [float(c.get("intensity_mean")) for c in history if c.get("intensity_mean") is not None and np.isfinite(c.get("intensity_mean"))]
        areas = [float(c.get("area", np.nan)) for c in history if np.isfinite(c.get("area", np.nan))]
        intensity_drop = False
        area_drop = False
        if len(intensities) >= 3:
            intensity_drop = intensities[-1] < np.median(intensities[:-1]) * 0.75
        if len(areas) >= 3:
            area_drop = areas[-1] < np.median(areas[:-1]) * 0.75

        if reason == "end_of_recording":
            classification = "recording_end"
        elif near_border:
            classification = "likely_exit"
        elif intensity_drop and area_drop:
            classification = "possible_death"
        elif reason == "flow_lost":
            classification = "uncertain_disappearance"
        else:
            classification = "disappearance"
        self.events.append({
            "event": classification,
            "track_id": track_id,
            "frame": int(frame_idx),
            "last_seen_frame": int(track[-1]["frame"]),
            "x": float(x), "y": float(y),
            "near_border": bool(near_border),
            "intensity_drop": bool(intensity_drop),
            "area_drop": bool(area_drop),
            "reason": reason,
        })
        self.active_tracks.pop(track_id, None)

    def _move_to_dormant(self, track_id, frame_idx, reason):
        if track_id not in self.active_tracks:
            return
        self.dormant_tracks[track_id] = self.active_tracks.pop(track_id)
        self.dormant_since[track_id] = int(frame_idx)

    def _expire_dormant(self, frame_idx):
        expiry = max(self.max_frame_gap + 1, int(Config.REAPPEARANCE_GAP))
        for track_id in list(self.dormant_tracks):
            if frame_idx - self.dormant_since[track_id] > expiry:
                self.active_tracks[track_id] = self.dormant_tracks.pop(track_id)
                self._record_end(track_id, frame_idx, reason="disappearance")

    def _reattach_dormant(self, frame_idx, cells, unmatched):
        if not self.dormant_tracks or not unmatched:
            return set()
        candidates = []
        for tid, last in self.dormant_tracks.items():
            for i in unmatched:
                cell = cells[i]
                distance = self._centroid_distance(last["centroid"], cell["centroid"])
                # Allow a little more distance for a reappearance than for a
                # normal match because several frames may have been missed, but
                # keep the bound tied to the calibrated tracking scale.
                if distance > self.tracking_range * 1.5:
                    continue
                old_area = max(float(last.get("area", 1)), 1.0)
                area_ratio = float(cell.get("area", 1)) / old_area
                # A temporary segmentation change can alter measured area, but
                # a 4x change is too large to trust as the same object by default.
                if not 0.25 <= area_ratio <= 4.0:
                    continue
                old_shape = float(last.get("shape_score", 0.5))
                new_shape = float(cell.get("shape_score", 0.5))
                shape_delta = abs(old_shape - new_shape)
                # Shape is only a supporting identity cue, so use a permissive
                # threshold rather than rejecting cells that naturally deform.
                if shape_delta > 0.55:
                    continue
                candidates.append((distance + shape_delta * self.tracking_range, tid, i))
        used_tids, used_cells = set(), set()
        for _, tid, i in sorted(candidates):
            if tid in used_tids or i in used_cells or tid not in self.dormant_tracks:
                continue
            cell = cells[i]
            cell["track_id"] = tid
            cell["source"] = "reappeared"
            cell["interpolated"] = False
            cell["reappeared"] = True
            self.tracks[tid].append({"frame": frame_idx, "data": cell})
            self.active_tracks[tid] = cell
            self.dormant_tracks.pop(tid, None)
            self.dormant_since.pop(tid, None)
            self.events.append({"event": "reappearance", "track_id": tid, "frame": int(frame_idx)})
            used_tids.add(tid)
            used_cells.add(i)
        return used_cells

    def update(self, frame_idx, cells):
        """Match a Cellpose anchor and identify possible divisions safely."""
        cells = cells[:Config.MAX_CELLS_PER_FRAME]
        self._expire_dormant(frame_idx)
        track_ids = list(self.active_tracks)
        matched = set()
        matched_track_ids = set()

        if track_ids and cells:
            old = np.asarray([self.active_tracks[t]["centroid"] for t in track_ids], dtype=np.float32)
            new = np.asarray([c["centroid"] for c in cells], dtype=np.float32)
            distances_sq = ((old[:, None, :] - new[None, :, :]) ** 2).sum(axis=2)
            rows, cols = linear_sum_assignment(distances_sq)
            limit_sq = self.tracking_range * self.tracking_range
            for row, col in zip(rows, cols):
                if distances_sq[row, col] <= limit_sq:
                    track_id = track_ids[row]
                    cell = cells[col]
                    cell["track_id"] = track_id
                    cell["source"] = "detected"
                    cell["interpolated"] = False
                    self.tracks[track_id].append({"frame": frame_idx, "data": cell})
                    self.active_tracks[track_id] = cell
                    matched.add(col)
                    matched_track_ids.add(track_id)

        # A parent matched to one object while a second nearby object appears
        # can be a division. Only call it a division when area and geometry also
        # support the interpretation. The parent track is ended at this anchor
        # and both daughters get fresh persistent IDs linked to the parent.
        unmatched_indices = [i for i in range(len(cells)) if i not in matched]
        division_used = set()
        for parent_id in list(matched_track_ids):
            parent = self.active_tracks.get(parent_id)
            if parent is None:
                continue
            candidates = [i for i in unmatched_indices
                          if self._centroid_distance(parent["centroid"], cells[i]["centroid"]) <= self.tracking_range * 1.4]
            if len(candidates) < 1:
                continue
            matched_child = None
            for entry in self.tracks[parent_id][-1:]:
                if entry["frame"] == frame_idx:
                    matched_child = entry["data"]
            if matched_child is None:
                continue
            pairs = []
            for i in candidates:
                if self._looks_like_division(self.tracks[parent_id][-2]["data"] if len(self.tracks[parent_id]) > 1 else parent, [matched_child, cells[i]]):
                    pairs.append(i)
            if pairs:
                daughter_idx = pairs[0]
                # Convert the matched child into a daughter too. The original
                # parent track remains intact and ends one frame before this.
                last_parent_frame = self.tracks[parent_id][-2]["frame"] if len(self.tracks[parent_id]) > 1 else frame_idx
                if self.tracks[parent_id] and self.tracks[parent_id][-1]["frame"] == frame_idx:
                    self.tracks[parent_id].pop()
                # Remove the temporary parent assignment from the current
                # frame before the two daughter tracks are appended. Otherwise
                # the same image object can appear twice in frame_tracks.
                self.frame_tracks[frame_idx] = [
                    (tid, cell) for tid, cell in self.frame_tracks.get(frame_idx, [])
                    if tid != parent_id
                ]
                self.active_tracks.pop(parent_id, None)
                self.events.append({
                    "event": "division",
                    "track_id": parent_id,
                    "frame": int(frame_idx),
                    "last_seen_frame": int(last_parent_frame),
                    "daughter_count": 2,
                })
                d1 = dict(matched_child)
                d1.pop("track_id", None)
                d2 = cells[daughter_idx]
                self._add_new(frame_idx, [d1, d2], parent_id=parent_id, event_type="division")
                matched.add(daughter_idx)
                division_used.add(daughter_idx)
                # Remove the old parent from the active set and avoid treating
                # it as a disappearance below.

        # Give briefly missing cells a chance to reappear before creating a
        # brand-new identity. This protects tracks from transient segmentation
        # failures without treating a long disappearance as continuous.
        unmatched_indices = [i for i in range(len(cells)) if i not in matched]
        reattached = self._reattach_dormant(frame_idx, cells, unmatched_indices)
        matched.update(reattached)

        # Tracks that did not receive an anchor may still be kept briefly for
        # occlusion. Once the gap is too long, record an explicit event.
        for track_id in list(self.active_tracks):
            if track_id in self.lineage and self.tracks[track_id][-1]["frame"] == frame_idx:
                continue
            if track_id not in matched_track_ids:
                gap = frame_idx - self.tracks[track_id][-1]["frame"]
                if gap > self.max_frame_gap:
                    self._move_to_dormant(track_id, frame_idx, reason="anchor_missing")

        self._add_new(frame_idx, [c for i, c in enumerate(cells) if i not in matched and i not in division_used])
        self.frame_count = frame_idx

    @staticmethod
    def _translate_contour(contour, old_centroid, new_centroid):
        """Translate a trusted mask outline to the cell's newly tracked position."""
        shifted = np.asarray(contour, dtype=np.float32).copy()
        shifted[:, 0, 0] += float(new_centroid[0]) - float(old_centroid[0])
        shifted[:, 0, 1] += float(new_centroid[1]) - float(old_centroid[1])
        return np.round(shifted).astype(np.int32)

    def propagate(self, frame_idx, positions, frame=None):
        """Add a tracked position between segmentation anchors without pretending that a new segmentation mask or intensity measurement exists."""
        entries = []
        for track_id in list(self.active_tracks):
            if track_id not in positions:
                gap = frame_idx - self.tracks[track_id][-1]["frame"]
                if gap > self.max_frame_gap:
                    self._move_to_dormant(track_id, frame_idx, reason="flow_lost")
                continue
            previous = self.active_tracks[track_id]
            cell = dict(previous)
            cell["centroid"] = tuple(float(v) for v in positions[track_id])
            cell["frame"] = int(frame_idx)
            cell["track_id"] = track_id
            cell["source"] = "optical_flow"
            cell["interpolated"] = True
            # We do not have a new segmentation between anchors, but keeping a
            # translated copy of the last trusted outline lets the viewer show
            # the tracked cell on every frame without calling it a new mask.
            previous_contour = previous.get("contour")
            if previous_contour is not None:
                cell["translated_contour"] = self._translate_contour(
                    previous_contour, previous["centroid"], cell["centroid"]
                )
            cell.pop("contour", None)
            # Intensity/area measurements from a prior mask must not be copied
            # forward and presented as measurements of the current frame.
            for key in ("intensity_mean", "intensity_max", "intensity_min", "intensity_std", "integrated_intensity", "background_mean", "intensity_snr"):
                cell[key] = np.nan
            if previous.get("bbox"):
                px, py, pw, ph = previous["bbox"]
                ox, oy = previous["centroid"]
                nx, ny = cell["centroid"]
                cell["bbox"] = (int(round(px + nx - ox)), int(round(py + ny - oy)), int(pw), int(ph))
            self.tracks[track_id].append({"frame": frame_idx, "data": cell})
            self.active_tracks[track_id] = cell
            entries.append((track_id, cell))
        self.frame_tracks[frame_idx] = entries
        self.frame_count = frame_idx

    def finalize(self, frame_idx=None):
        """Close remaining tracks at the end of a recording and record the end-of-recording event."""
        end_frame = self.frame_count if frame_idx is None else int(frame_idx)
        for track_id in list(self.active_tracks):
            self._record_end(track_id, end_frame, reason="end_of_recording")
        for track_id in list(self.dormant_tracks):
            self.active_tracks[track_id] = self.dormant_tracks.pop(track_id)
            self.dormant_since.pop(track_id, None)
            self._record_end(track_id, end_frame, reason="disappearance")

    def track_all(self, detections, width, height):
        self.reset()
        self.video_width = width
        self.video_height = height
        first = True
        for frame_idx in sorted(detections):
            cells = detections[frame_idx]
            if first:
                self.initialize(frame_idx, cells, width, height)
                first = False
            else:
                self.update(frame_idx, cells)
        self.finalize(max(detections) if detections else 0)
        return self.tracks

    def get_tracks_for_frame(self, frame_idx):
        return self.frame_tracks.get(frame_idx, [])

    def get_track_data(self, track_id):
        return self.tracks.get(track_id)

    def get_trajectories(self, frame_idx=None, trail_length=40):
        result = {}
        for track_id, track in self.tracks.items():
            entries = [e for e in track if frame_idx is None or e["frame"] <= frame_idx]
            if trail_length and len(entries) > trail_length:
                entries = entries[-trail_length:]
            result[track_id] = entries
        return result
