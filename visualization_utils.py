import cv2
import numpy as np
from config import Config
import matplotlib.pyplot as plt
from matplotlib.backends.backend_agg import FigureCanvasAgg
from matplotlib.figure import Figure


def draw_detections(frame, cells):
    """Draw cell detections on a frame"""
    if len(frame.shape) == 2:
        display_frame = cv2.cvtColor(frame, cv2.COLOR_GRAY2BGR)
    else:
        display_frame = frame.copy()

    for cell in cells:
        # Draw contour
        cv2.drawContours(display_frame, [cell["contour"]], -1, Config.DETECTION_COLOR, 1)

        # Draw bounding box
        x, y, w, h = cell["bbox"]
        cv2.rectangle(display_frame, (x, y), (x + w, y + h), Config.BBOX_COLOR, 1)

        # Draw centroid
        cx, cy = cell["centroid"]
        cv2.circle(display_frame, (cx, cy), 3, Config.DETECTION_COLOR, -1)

        # Draw ID
        cv2.putText(display_frame, f"ID:{cell['id']}", (cx + 10, cy),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.5, Config.ID_COLOR, 1, cv2.LINE_AA)

    return display_frame


def draw_tracks(frame, trajectories, current_frame_idx):
    """Draw cell tracks on a frame"""
    if len(frame.shape) == 2:
        display_frame = cv2.cvtColor(frame, cv2.COLOR_GRAY2BGR)
    else:
        display_frame = frame.copy()

    # Draw active tracks
    for track_id, track in trajectories.items():
        # Find current position
        current_pos = None
        for point in reversed(track):
            if point["frame"] == current_frame_idx:
                current_pos = (int(point["x"]), int(point["y"]))
                break

        if current_pos:
            # Draw ID at current position
            cv2.putText(display_frame, f"ID:{track_id}",
                        (current_pos[0] + 10, current_pos[1]),
                        cv2.FONT_HERSHEY_SIMPLEX, 0.5, Config.ID_COLOR, 1, cv2.LINE_AA)

            # Draw track history
            points = []
            for point in track:
                if point["frame"] <= current_frame_idx:
                    points.append((int(point["x"]), int(point["y"])))

            if len(points) > 1:
                for i in range(1, len(points)):
                    cv2.line(display_frame, points[i - 1], points[i], Config.TRACKING_COLOR, 1)

    return display_frame


def create_intensity_plot(cell_data):
    """Create a matplotlib plot of intensity over time for a cell"""
    fig = Figure(figsize=(5, 3), dpi=100)
    canvas = FigureCanvasAgg(fig)
    ax = fig.add_subplot(111)

    frames = [d["frame"] for d in cell_data]
    intensities = [d["data"]["intensity_mean"] for d in cell_data]

    ax.plot(frames, intensities, 'b-')
    ax.set_xlabel('Frame')
    ax.set_ylabel('Intensity')
    ax.set_title('Intensity Over Time')
    ax.grid(True)

    canvas.draw()
    buf = canvas.buffer_rgba()
    plot_image = np.asarray(buf)
    plot_image = cv2.cvtColor(plot_image, cv2.COLOR_RGBA2BGR)

    return plot_image


def draw_frame_with_detections_and_tracks(frame, frame_idx, detector, track_manager, show_detections=True,
                                          show_tracks=True):
    """Draw both detections and tracks on a frame"""
    if len(frame.shape) == 2:
        display_frame = cv2.cvtColor(frame, cv2.COLOR_GRAY2BGR)
    else:
        display_frame = frame.copy()

    if show_detections:
        cells = detector.get_detections_for_frame(frame_idx)
        for cell in cells:
            # Draw contour
            cv2.drawContours(display_frame, [cell["contour"]], -1, Config.DETECTION_COLOR, 1)

            # Draw bounding box
            x, y, w, h = cell["bbox"]
            cv2.rectangle(display_frame, (x, y), (x + w, y + h), Config.BBOX_COLOR, 1)

            # Draw centroid
            cx, cy = cell["centroid"]
            cv2.circle(display_frame, (cx, cy), 3, Config.DETECTION_COLOR, -1)

            # Draw ID
            cv2.putText(display_frame, f"ID:{cell['id']}", (cx + 10, cy),
                        cv2.FONT_HERSHEY_SIMPLEX, 0.5, Config.ID_COLOR, 1, cv2.LINE_AA)

    if show_tracks:
        tracks = track_manager.get_tracks_for_frame(frame_idx)
        for track_id, cell in tracks:
            # Draw track ID
            cx, cy = cell["centroid"]
            cv2.putText(display_frame, f"Track:{track_id}", (cx + 10, cy + 20),
                        cv2.FONT_HERSHEY_SIMPLEX, 0.5, Config.TRACKING_COLOR, 1, cv2.LINE_AA)

            # Draw track history
            track_data = track_manager.get_track_data(track_id)
            if track_data and len(track_data) > 1:
                points = []
                for entry in track_data:
                    if entry["frame"] <= frame_idx:
                        points.append((int(entry["data"]["centroid"][0]), int(entry["data"]["centroid"][1])))

                if len(points) > 1:
                    for i in range(1, len(points)):
                        cv2.line(display_frame, points[i - 1], points[i], Config.TRACKING_COLOR, 1)

    return display_frame