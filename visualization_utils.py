"""OpenCV overlays used by the desktop interface.

The viewer deliberately separates detections, tracks, and interaction lines so
users can inspect one source of information at a time. Track colors are derived
from persistent Track IDs, which makes a selected cell visually stable while
moving through the recording.
"""
import cv2
import numpy as np
from config import Config


def _track_color(track_id, selected=False):
    """Return a deterministic BGR color for a track without changing its identity."""
    if not selected:
        return Config.TRACKING_COLOR
    # Hash the persistent ID into HSV so selected tracks remain visually distinct
    # across frames without maintaining a second color state in the tracker.
    hue = (int(track_id) * 37) % 180
    hsv = np.uint8([[[hue, 220, 255]]])
    return tuple(int(v) for v in cv2.cvtColor(hsv, cv2.COLOR_HSV2BGR)[0, 0])


def _translate_contour(contour, old_centroid, new_centroid):
    """Move a previous segmentation outline with the tracked cell.

    Optical flow gives us a new cell position between Cellpose anchor frames,
    but it does not give us a fresh mask. Translating the last trusted outline
    is a useful visual guide while clearly marking the result as tracked rather
    than pretending that a new segmentation was performed.
    """
    if contour is None:
        return None
    shifted = np.asarray(contour, dtype=np.float32).copy()
    dx = float(new_centroid[0]) - float(old_centroid[0])
    dy = float(new_centroid[1]) - float(old_centroid[1])
    shifted[:, 0, 0] += dx
    shifted[:, 0, 1] += dy
    return np.round(shifted).astype(np.int32)


def _current_track_entries(tracks, frame_idx):
    """Return the latest known cell state for each track at the current frame."""
    current = {}
    for track_id, entries in (tracks or {}).items():
        for entry in reversed(entries):
            if int(entry["frame"]) <= int(frame_idx):
                current[int(track_id)] = entry["data"]
                break
    return current


def draw_frame(frame, detections=None, tracks=None, interactions=None,
               detection_style="Cells", track_mode="All tracks", selected_tracks=None,
               show_ids=True, show_interactions=False, frame_idx=None):
    """Render the current cell state, trajectories, and optional interactions.

    The current cell state is drawn from persistent tracks when available, so
    every frame can show where each cell is. Cellpose frames use the real mask;
    optical-flow frames use a translated copy of the last trusted mask. The
    trajectory is a separate visual layer, which avoids making two colored lines
    look like two different cells.
    """
    out = cv2.cvtColor(frame, cv2.COLOR_GRAY2BGR) if frame.ndim == 2 else frame.copy()
    selected_tracks = {int(t) for t in (selected_tracks or set())}
    current_tracks = _current_track_entries(tracks, frame_idx) if frame_idx is not None else {}

    # Prefer the persistent tracking state because it exists on every processed
    # frame. If tracking is unavailable, fall back to the direct detections.
    geometry_cells = []
    if current_tracks:
        for track_id, cell in current_tracks.items():
            item = dict(cell)
            item["track_id"] = track_id
            geometry_cells.append(item)
    else:
        geometry_cells = list(detections or [])

    visible_geometry = geometry_cells
    if track_mode == "Selected tracks":
        visible_geometry = [c for c in geometry_cells if int(c.get("track_id", -1)) in selected_tracks]

    if detection_style in {"Cells", "Cells + Boxes"}:
        for cell in visible_geometry:
            contour = cell.get("contour")
            if contour is None and cell.get("translated_contour") is not None:
                contour = cell["translated_contour"]
            if contour is not None:
                source = cell.get("source", "detected")
                outline = Config.DETECTION_COLOR if source != "optical_flow" else Config.TRACKED_CELL_COLOR
                cv2.drawContours(out, [contour], -1, outline, 1)
            cx, cy = map(int, cell["centroid"])
            color = Config.DETECTION_COLOR if cell.get("source") != "optical_flow" else Config.TRACKED_CELL_COLOR
            cv2.circle(out, (cx, cy), 2, color, -1)
            if show_ids and cell.get("track_id") is not None:
                cv2.putText(out, f'T:{int(cell["track_id"])}', (cx + 5, cy + 12),
                            cv2.FONT_HERSHEY_SIMPLEX, 0.42, color, 1, cv2.LINE_AA)

    if detection_style in {"Boxes", "Cells + Boxes"}:
        for cell in visible_geometry:
            bbox = cell.get("bbox")
            if bbox:
                x, y, w, h = bbox
                color = Config.DETECTION_COLOR if cell.get("source") != "optical_flow" else Config.TRACKED_CELL_COLOR
                cv2.rectangle(out, (x, y), (x + w, y + h), color, 1)

    if track_mode != "Off":
        for track_id, track in (tracks or {}).items():
            tid = int(track_id)
            is_selected = tid in selected_tracks
            if track_mode == "Selected tracks" and not is_selected:
                continue
            color = _track_color(tid, selected=is_selected)
            thickness = 2 if is_selected else 1
            points = [
                (int(entry["data"]["centroid"][0]), int(entry["data"]["centroid"][1]))
                for entry in track
                if frame_idx is None or int(entry["frame"]) <= int(frame_idx)
            ]
            if len(points) > 1:
                cv2.polylines(out, [np.asarray(points[-45:], dtype=np.int32)], False, color, thickness)

    if show_interactions:
        for item in interactions or []:
            p1 = tuple(map(int, item["centroid1"]))
            p2 = tuple(map(int, item["centroid2"]))
            cv2.line(out, p1, p2, Config.INTERACTION_COLOR, 2)

    return out

