from collections import defaultdict
import numpy as np
from config import Config
from PyQt5.QtCore import pyqtSignal, QObject
import traceback
import logging

logger = logging.getLogger(__name__)


class TrackManager(QObject):
    progress_updated = pyqtSignal(int)
    finished = pyqtSignal(object)
    tracks_updated = pyqtSignal()

    def __init__(self):
        super().__init__()
        self.tracks = defaultdict(list)
        self.active_tracks = {}
        self.next_id = 1
        self.frame_count = 0
        self.track_history = {}
        self.frame_tracks = {}  # Store tracks per frame for quick lookup

    def initialize(self, frame_idx, cells):
        try:
            if len(cells) > Config.MAX_CELLS_PER_FRAME:
                cells = cells[:Config.MAX_CELLS_PER_FRAME]

            self.frame_tracks[frame_idx] = []

            for cell in cells:
                if self.next_id > Config.MAX_TRACKS:
                    break

                track_id = self.next_id
                cell_entry = {
                    "frame": frame_idx,
                    "data": cell
                }
                self.tracks[track_id].append(cell_entry)
                self.active_tracks[track_id] = cell
                self.frame_tracks[frame_idx].append((track_id, cell))
                self.next_id += 1

                # Update progress
                progress = int((track_id / min(len(cells), Config.MAX_TRACKS)) * 100)
                self.progress_updated.emit(progress)

            self.frame_count = frame_idx
            self._update_track_history()
            self.finished.emit(('success', "Tracking initialized"))
            return True
        except Exception as e:
            logger.error(f"Tracking init error: {e}")
            self.finished.emit(('error', f"Tracking init error: {str(e)}"))
            return False

    def update(self, frame_idx, current_cells):
        try:
            if len(current_cells) > Config.MAX_CELLS_PER_FRAME:
                current_cells = current_cells[:Config.MAX_CELLS_PER_FRAME]

            self.frame_tracks[frame_idx] = []
            matched_cells = set()
            total_tracks = len(self.active_tracks)
            processed_tracks = 0

            # Match existing tracks
            for track_id, last_cell in list(self.active_tracks.items()):
                best_match = None
                min_dist = Config.TRACKING_RANGE

                for cell in current_cells:
                    if cell["id"] in matched_cells:
                        continue

                    dist = np.linalg.norm(np.array(last_cell["centroid"]) - np.array(cell["centroid"]))
                    if dist < min_dist:
                        min_dist = dist
                        best_match = cell

                if best_match:
                    cell_entry = {
                        "frame": frame_idx,
                        "data": best_match
                    }
                    self.tracks[track_id].append(cell_entry)
                    self.active_tracks[track_id] = best_match
                    self.frame_tracks[frame_idx].append((track_id, best_match))
                    matched_cells.add(best_match["id"])

                processed_tracks += 1
                progress = 25 + int((processed_tracks / max(1, total_tracks)) * 25)
                self.progress_updated.emit(progress)

            # Add new tracks for unmatched cells
            new_tracks_added = 0
            for cell in current_cells:
                if cell["id"] not in matched_cells:
                    if self.next_id > Config.MAX_TRACKS:
                        break

                    track_id = self.next_id
                    cell_entry = {
                        "frame": frame_idx,
                        "data": cell
                    }
                    self.tracks[track_id].append(cell_entry)
                    self.active_tracks[track_id] = cell
                    self.frame_tracks[frame_idx].append((track_id, cell))
                    self.next_id += 1
                    new_tracks_added += 1

                    # Update progress
                    progress = 50 + int((new_tracks_added / len(current_cells)) * 50)
                    self.progress_updated.emit(progress)

            # Clean up lost tracks
            lost_tracks = [
                tid for tid, cell in self.active_tracks.items()
                if frame_idx - self.tracks[tid][-1]["frame"] > Config.MAX_FRAME_GAP
            ]
            for tid in lost_tracks:
                del self.active_tracks[tid]

            self.frame_count = frame_idx
            self._update_track_history()
            self.finished.emit(('success', "Tracking updated"))
            self.tracks_updated.emit()
            return True
        except Exception as e:
            logger.error(f"Tracking error: {e}")
            self.finished.emit(('error', f"Tracking error: {str(e)}"))
            return False

    def _update_track_history(self):
        """Update the track history for visualization"""
        self.track_history = {
            tid: [{
                "frame": entry["frame"],
                "x": entry["data"]["centroid"][0],
                "y": entry["data"]["centroid"][1],
                "area": entry["data"]["area"],
                "mask": entry["data"]["mask"]
            } for entry in track]
            for tid, track in list(self.tracks.items())[:Config.MAX_TRACKS]
        }

    def get_tracks_for_frame(self, frame_idx):
        """Get all tracks for a specific frame"""
        return self.frame_tracks.get(frame_idx, [])

    def get_trajectories(self):
        """Get trajectories for visualization"""
        return self.track_history

    def get_track_data(self, track_id):
        """Get all data for a specific track"""
        if track_id in self.tracks:
            return self.tracks[track_id]
        return None

    def reset(self):
        """Reset all tracking data"""
        self.tracks = defaultdict(list)
        self.active_tracks = {}
        self.next_id = 1
        self.frame_count = 0
        self.track_history = {}
        self.frame_tracks = {}