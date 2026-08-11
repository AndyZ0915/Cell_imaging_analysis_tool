"""Background orchestration for calibration, segmentation, tracking and analysis."""
import os
import time
import cv2
import numpy as np
import pandas as pd
from PyQt5.QtCore import QObject, pyqtSignal, pyqtSlot
from cell_detection import CellDetector
from cell_tracking import TrackManager
from interaction_detection import InteractionDetector
from intensity_analysis import IntensityAnalyzer
from auto_tuning import AutoTuner
from config import Config
from population_analysis import PopulationAnalyzer
from acquisition_metadata import read_metadata, effective_frame_interval, TiffSequenceReader


class AnalysisWorker(QObject):
    """Background Qt worker that runs calibration, segmentation, tracking, fluorescence measurement, interaction analysis, and population summaries without blocking the GUI."""
    progress = pyqtSignal(int)
    status = pyqtSignal(str)
    frame_detected = pyqtSignal(int, object)
    live_update = pyqtSignal(int, object, object, object, object)
    calibration_finished = pyqtSignal(object)
    finished = pyqtSignal(object)
    failed = pyqtSignal(str)

    def __init__(self):
        super().__init__()
        self.detector = None
        self.cancel_requested = False
        self.last_calibration = None

    def _ensure_detector(self, use_gpu=None):
        if self.detector is None:
            self.status.emit("Loading Cellpose model...")
            self.detector = CellDetector(use_gpu=use_gpu)
        elif use_gpu is not None and bool(self.detector.use_gpu) != bool(use_gpu):
            self.status.emit("Switching Cellpose device...")
            self.detector.set_device(use_gpu)
        self.status.emit(
            f"Cellpose {self.detector.model_type} on {'GPU' if self.detector.use_gpu else 'CPU'}"
        )

    @staticmethod
    def _open_source(path):
        image_exts = (".png", ".jpg", ".jpeg", ".tif", ".tiff", ".bmp")
        is_image = os.path.splitext(path)[1].lower() in image_exts
        if is_image:
            if os.path.splitext(path)[1].lower() in (".tif", ".tiff"):
                try:
                    reader = TiffSequenceReader(path)
                    # A multipage TIFF is treated as a time sequence. Single-page
                    # TIFFs still flow through the same code without loading all pages.
                    return reader, None, False
                except Exception:
                    pass
            image = cv2.imread(path, cv2.IMREAD_UNCHANGED)
            if image is None:
                raise RuntimeError("Could not read the image for processing.")
            return None, image, True
        cap = cv2.VideoCapture(path)
        if not cap.isOpened():
            raise RuntimeError("Could not open the video for processing.")
        return cap, None, False

    @staticmethod
    def _to_rgb(frame):
        if frame.ndim == 2:
            return cv2.cvtColor(frame, cv2.COLOR_GRAY2RGB)
        if frame.shape[2] == 4:
            return cv2.cvtColor(frame, cv2.COLOR_BGRA2RGB)
        return cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)

    @staticmethod
    def _sample_indices(total, count):
        if total <= 1:
            return [0]
        count = min(int(count), int(total))
        return sorted(set(np.linspace(0, total - 1, count).round().astype(int).tolist()))

    def _sample_frames(self, path, count):
        cap, image, is_image = self._open_source(path)
        if is_image:
            return [self._to_rgb(image)], [0], 1.0, image.shape[1], image.shape[0]
        total = max(1, int(cap.get(cv2.CAP_PROP_FRAME_COUNT)))
        fps = cap.get(cv2.CAP_PROP_FPS) or 30.0
        width = int(cap.get(cv2.CAP_PROP_FRAME_WIDTH))
        height = int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT))
        frames = []
        indices = []
        sample_indices = self._sample_indices(total, count)
        for idx in sample_indices:
            cap.set(cv2.CAP_PROP_POS_FRAMES, int(idx))
            ok, frame = cap.read()
            if not ok:
                continue
            frame = self._to_rgb(frame)
            scale = min(1.0, Config.CALIBRATION_MAX_SIDE / max(frame.shape[:2]))
            if scale < 1.0:
                frame = cv2.resize(frame, None, fx=scale, fy=scale, interpolation=cv2.INTER_AREA)
            frames.append(frame)
            indices.append(int(idx))
        cap.release()
        return frames, indices, fps, width, height

    @pyqtSlot(object)
    def calibrate(self, payload):
        """Sample representative frames and infer conservative starting parameters for the requested recording."""
        try:
            self.cancel_requested = False
            path, use_gpu, manual_calibration = payload
            self.status.emit("Sampling the recording for automatic calibration...")
            frames, frame_indices, fps, width, height = self._sample_frames(path, Config.CALIBRATION_SAMPLE_FRAMES)
            if not frames:
                raise RuntimeError("The recording could not provide calibration frames.")
            self.progress.emit(15)
            tuner = AutoTuner()
            result = tuner.calibrate(frames, fps=fps, width=width, height=height, frame_indices=frame_indices)
            result_dict = result.to_dict()
            result_dict["device"] = "GPU" if use_gpu else "CPU"
            meta = read_metadata(path)
            result_dict["metadata"] = meta
            result_dict["pixel_size_x_um"] = manual_calibration.get("pixel_size_x_um") or meta.get("pixel_size_x_um")
            result_dict["pixel_size_y_um"] = manual_calibration.get("pixel_size_y_um") or meta.get("pixel_size_y_um")
            result_dict["frame_interval_seconds"] = effective_frame_interval(fps, meta.get("frame_interval_seconds"), manual_calibration.get("frame_interval_seconds"))
            result_dict["fps"] = fps
            result_dict["width"] = width
            result_dict["height"] = height
            self.last_calibration = result_dict
            self.progress.emit(100)
            self.status.emit(
                f"Calibration complete: {result.channel} channel, ~{result.cell_diameter}px cells, "
                f"{result.confidence.lower()} confidence"
            )
            self.calibration_finished.emit(result_dict)
        except Exception as exc:
            self.failed.emit(f"Automatic calibration failed: {exc}")

    @pyqtSlot(object)
    def run_current(self, payload):
        """Run Cellpose on one frame so the user can preview or validate the current segmentation settings."""
        try:
            self.cancel_requested = False
            frame, frame_idx, settings = payload
            # --- Model/device setup and anchor schedule ---
            self._ensure_detector(settings.get("use_gpu"))
            cells = self.detector.detect(frame, frame_idx, **self._detector_settings(settings))
            self.frame_detected.emit(frame_idx, cells)
            self.finished.emit({"mode": "current", "frame": frame_idx, "cells": cells})
        except Exception as exc:
            self.failed.emit(str(exc))

    @staticmethod
    def _detector_settings(settings):
        return {
            "diameter": settings.get("diameter"),
            "flow_threshold": settings.get("flow_threshold"),
            "cellprob_threshold": settings.get("cellprob_threshold"),
            "enhance": settings.get("enhance"),
            "channel": settings.get("channel", "Gray"),
        }

    @staticmethod
    def _flow_points(previous_gray, current_gray, track_points):
        """Track active centroids and return positions plus quality diagnostics."""
        if not track_points:
            return {}, 0.0, float("inf")
        ids = list(track_points)
        points = np.asarray([track_points[t] for t in ids], dtype=np.float32).reshape(-1, 1, 2)
        prev = previous_gray
        curr = current_gray
        scale = min(1.0, Config.FLOW_MAX_SIDE / max(prev.shape[:2]))
        if scale < 1.0:
            prev = cv2.resize(prev, None, fx=scale, fy=scale, interpolation=cv2.INTER_AREA)
            curr = cv2.resize(curr, None, fx=scale, fy=scale, interpolation=cv2.INTER_AREA)
            points_for_flow = points * scale
        else:
            points_for_flow = points
        next_points, status, error = cv2.calcOpticalFlowPyrLK(
            prev, curr, points_for_flow, None,
            winSize=(21, 21), maxLevel=3,
            criteria=(cv2.TERM_CRITERIA_EPS | cv2.TERM_CRITERIA_COUNT, 15, 0.03),
        )
        if next_points is None or status is None:
            return {}, 0.0, float("inf")
        result = {}
        errors = []
        for i, track_id in enumerate(ids):
            if status[i, 0] != 1:
                continue
            err = float(error[i, 0]) if error is not None else 0.0
            if err > 30.0:
                continue
            point = next_points[i, 0] / scale
            if not np.all(np.isfinite(point)):
                continue
            result[track_id] = (float(point[0]), float(point[1]))
            errors.append(err)
        valid_fraction = len(result) / max(1, len(ids))
        median_error = float(np.median(errors)) if errors else float("inf")
        return result, valid_fraction, median_error

    @staticmethod
    def _gray(frame):
        if frame.ndim == 2:
            return frame
        return cv2.cvtColor(frame, cv2.COLOR_RGB2GRAY)

    @pyqtSlot(object)
    def run_all(self, payload):
        """Run a single-pass, live-tracking analysis.

        The earlier pipeline decoded the video once to find Cellpose anchors and
        then decoded it a second time to track between them. That made the UI
        look stuck and doubled the I/O cost. The live pipeline processes frames
        once, uses Cellpose only at scheduled anchor frames, and uses optical
        flow between anchors. The current frame and recent tracks are streamed
        to the GUI while the scan is running.
        """
        cap = None
        started = time.monotonic()
        try:
            self.cancel_requested = False
            video_path, settings = payload
            cap, image, is_image = self._open_source(video_path)
            if is_image:
                total, fps = 1, 1.0
                height, width = image.shape[:2]
            else:
                total = max(1, int(cap.get(cv2.CAP_PROP_FRAME_COUNT)))
                fps = cap.get(cv2.CAP_PROP_FPS) or 30.0
                width = int(cap.get(cv2.CAP_PROP_FRAME_WIDTH))
                height = int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT))
            metadata = read_metadata(video_path)
            frame_interval_seconds = effective_frame_interval(
                fps, metadata.get("frame_interval_seconds"), settings.get("frame_interval_seconds")
            )
            pixel_size_x_um = settings.get("pixel_size_x_um") or metadata.get("pixel_size_x_um")
            pixel_size_y_um = settings.get("pixel_size_y_um") or metadata.get("pixel_size_y_um")

            # --- Model/device setup and anchor schedule ---
            self._ensure_detector(settings.get("use_gpu"))
            interaction = InteractionDetector(
                settings.get("interaction_distance", Config.INTERACTION_DISTANCE)
            )
            mode = settings.get("analysis_mode", "Balanced")
            auto_interval = max(1, int(settings.get("detection_interval", 8)))
            if mode == "Maximum Accuracy":
                detection_interval = 1
            elif mode == "Fast":
                detection_interval = min(Config.MAX_ANCHOR_INTERVAL, max(6, auto_interval * 2))
            else:
                detection_interval = min(Config.MAX_ANCHOR_INTERVAL, max(3, auto_interval))
            if total <= detection_interval * 2:
                detection_interval = 1

            anchor_indices = set(range(0, total, detection_interval))
            anchor_indices.add(total - 1)
            if is_image:
                anchor_indices = {0}

            tracker = TrackManager(
                tracking_range=settings.get("tracking_range"),
                max_frame_gap=max(2, int(settings.get("max_frame_gap", 2))),
            )

            # --- Streaming state ---
            previous_gray = None
            processed = 0
            anchor_count = 0
            forced_anchor_count = 0
            last_ui_update = 0.0
            last_status_update = 0.0
            last_cells = []

            self.progress.emit(1)
            self.status.emit(
                f"Live scan started | {total:,} frames | Cellpose every {detection_interval} frame(s)"
            )

            def publish_live(idx, frame, cells):
                nonlocal last_ui_update, last_status_update
                now = time.monotonic()
                # Stream the viewer at a human-visible rate without making Qt
                # redraw compete with image processing.
                if idx != total - 1 and now - last_ui_update < 0.12:
                    return
                recent_tracks = {}
                for track_id, entries in tracker.tracks.items():
                    if not entries:
                        continue
                    if entries[-1]["frame"] < idx - 45:
                        continue
                    recent_tracks[track_id] = entries[-45:]
                self.live_update.emit(
                    int(idx), frame, cells, recent_tracks,
                    interaction.detect_interactions(cells),
                )
                last_ui_update = now
                if now - last_status_update >= 0.25 or idx == total - 1:
                    elapsed = max(1e-6, now - started)
                    rate = (idx + 1) / elapsed
                    remaining = max(0, total - idx - 1)
                    eta = remaining / rate if rate > 0 else 0
                    self.status.emit(
                        f"Live tracking | frame {idx + 1:,}/{total:,} | "
                        f"{rate:.1f} frames/s | {anchor_count} Cellpose | "
                        f"{forced_anchor_count} corrections | ETA {self._format_eta(eta)}"
                    )
                    last_status_update = now

            def process_frame(idx, frame):
                nonlocal previous_gray, processed, anchor_count, forced_anchor_count, last_cells
                gray = self._gray(frame)
                scheduled_anchor = idx in anchor_indices or idx == 0
                flow_positions = {}
                valid_fraction = 1.0
                flow_error = 0.0

                if not scheduled_anchor and previous_gray is not None and tracker.active_tracks:
                    flow_positions, valid_fraction, flow_error = self._flow_points(
                        previous_gray,
                        gray,
                        {tid: cell["centroid"] for tid, cell in tracker.active_tracks.items()},
                    )
                    if valid_fraction < Config.FLOW_MIN_VALID_FRACTION or flow_error > Config.FLOW_MAX_ERROR:
                        scheduled_anchor = True
                        forced_anchor_count += 1

                if scheduled_anchor:
                    self.progress.emit(max(1, int((idx / max(1, total)) * 92)))
                    self.status.emit(
                        f"Segmenting frame {idx + 1:,}/{total:,} with Cellpose..."
                    )
                    cells = self.detector.detect(
                        frame, idx, **self._detector_settings(settings)
                    )
                    if idx == 0 or not tracker.tracks:
                        tracker.initialize(idx, cells, width, height)
                    else:
                        tracker.update(idx, cells)
                    anchor_count += 1
                else:
                    tracker.propagate(idx, flow_positions, frame)
                    cells = [entry[1] for entry in tracker.get_tracks_for_frame(idx)]

                previous_gray = gray
                last_cells = cells
                processed = idx + 1
                self.progress.emit(max(1, int((processed / max(1, total)) * 92)))
                publish_live(idx, frame, cells)

            # --- Single-pass frame processing ---
            if is_image:
                process_frame(0, self._to_rgb(image))
            else:
                for idx in range(total):
                    if self.cancel_requested:
                        self.status.emit("Cancellation received. Finalizing results collected so far...")
                        break
                    ok, bgr = cap.read()
                    if not ok:
                        break
                    process_frame(idx, self._to_rgb(bgr))

            cancelled = self.cancel_requested
            if not cancelled:
                tracker.finalize(processed - 1 if processed else 0)
            all_cells = {
                frame: [cell for _, cell in entries]
                for frame, entries in tracker.frame_tracks.items()
            }
            if not all_cells and not processed:
                self.finished.emit({"mode": "cancelled"})
                return

            # --- Final metrics and export-ready tables ---
            self.progress.emit(94)
            self.status.emit("Building movement, spatial, and interaction metrics...")
            tracker.fps = fps
            relative_rows = interaction.analyze_tracks(tracker, width, height, fps)
            relative_df = pd.DataFrame(relative_rows)
            detection_df = IntensityAnalyzer.detections_to_dataframe(all_cells)
            track_df = self._track_dataframe(tracker)
            interaction_df = self._interaction_dataframe(all_cells, interaction)
            interaction_summary_df = pd.DataFrame(interaction.summarize_interactions(all_cells))
            population_df = PopulationAnalyzer.summarize(tracker, fps)
            track_summary_df = PopulationAnalyzer.track_summary(tracker, fps)
            # Attach frame-level proximity counts without changing the meaning
            # of the underlying interaction table.
            if not population_df.empty and not interaction_df.empty:
                counts = interaction_df.groupby("Frame").agg(
                    Interactions=("Frame", "size"),
                    Unique_Interaction_Pairs=("Track_1", lambda s: len({tuple(sorted((a, b))) for a, b in zip(s, interaction_df.loc[s.index, "Track_2"]) if pd.notna(a) and pd.notna(b)})),
                ).reset_index()
                population_df = population_df.drop(columns=["Interactions", "Unique_Interaction_Pairs"]).merge(counts, on="Frame", how="left")
                population_df[["Interactions", "Unique_Interaction_Pairs"]] = population_df[["Interactions", "Unique_Interaction_Pairs"]].fillna(0).astype(int)
            events_df = pd.DataFrame(tracker.events)
            # Keep pixel measurements as the source of truth and add physical units
            # only when the acquisition has a declared spatial calibration.
            if pixel_size_x_um and pixel_size_y_um:
                relative_df["X_Um"] = relative_df["X"] * float(pixel_size_x_um)
                relative_df["Y_Um"] = relative_df["Y"] * float(pixel_size_y_um)
                relative_df["Relative_X_Um"] = relative_df["Relative_X"] * float(pixel_size_x_um)
                relative_df["Relative_Y_Um"] = relative_df["Relative_Y"] * float(pixel_size_y_um)
                relative_df["Relative_Distance_Um"] = np.hypot(relative_df["Relative_X_Um"], relative_df["Relative_Y_Um"])
                relative_df["Step_Distance_Um"] = relative_df["Step_Distance"] * float(np.sqrt(pixel_size_x_um * pixel_size_y_um))
                relative_df["Speed_Um_Per_Min"] = relative_df.get("Speed_Pixels_Per_Second", pd.Series(np.nan,index=relative_df.index)) * float(np.sqrt(pixel_size_x_um * pixel_size_y_um)) * 60.0
                detection_df["Area_Um2"] = detection_df["Area"] * float(pixel_size_x_um) * float(pixel_size_y_um)
                track_summary_df["Mean_Area_Um2"] = track_summary_df["Mean_Area"] * float(pixel_size_x_um) * float(pixel_size_y_um)
                track_summary_df["Max_Area_Um2"] = track_summary_df["Max_Area"] * float(pixel_size_x_um) * float(pixel_size_y_um)
                track_summary_df["Mean_Speed_Um_Per_Min"] = track_summary_df["Mean_Speed_Pixels_Per_Second"] * float(np.sqrt(pixel_size_x_um * pixel_size_y_um)) * 60.0
                track_summary_df["Max_Speed_Um_Per_Min"] = track_summary_df["Max_Speed_Pixels_Per_Second"] * float(np.sqrt(pixel_size_x_um * pixel_size_y_um)) * 60.0
                interaction_df["Distance_Um"] = interaction_df["Distance"] * float(np.sqrt(pixel_size_x_um * pixel_size_y_um))
                interaction_summary_df["Mean_Distance_Um"] = interaction_summary_df["Mean_Distance"] * float(np.sqrt(pixel_size_x_um * pixel_size_y_um))
                interaction_summary_df["Minimum_Distance_Um"] = interaction_summary_df["Minimum_Distance"] * float(np.sqrt(pixel_size_x_um * pixel_size_y_um))
            population_df["Time_Minutes"] = population_df["Time_Seconds"] / 60.0
            population_df["Mean_Area_Um2"] = population_df.get("Mean_Area", pd.Series(np.nan,index=population_df.index)) * float(pixel_size_x_um * pixel_size_y_um) if pixel_size_x_um and pixel_size_y_um else np.nan
            self.progress.emit(100)
            self.finished.emit({
                "mode": "cancelled" if cancelled else "all",
                "partial": bool(cancelled),
                "detections": all_cells,
                "tracks": tracker,
                "detection_df": detection_df,
                "track_df": track_df,
                "relative_df": relative_df,
                "interaction_df": interaction_df,
                "interaction_summary_df": interaction_summary_df,
                "population_df": population_df,
                "track_summary_df": track_summary_df,
                "events_df": events_df,
                "lineage": dict(tracker.lineage),
                "fps": fps,
                "width": width,
                "height": height,
                "frames_processed": processed,
                "anchor_frames": anchor_count,
                "scheduled_anchor_frames": len(anchor_indices),
                "forced_anchor_frames": forced_anchor_count,
                "detection_interval": detection_interval,
                "calibration": self.last_calibration,
                "metadata": metadata,
                "pixel_size_x_um": pixel_size_x_um,
                "pixel_size_y_um": pixel_size_y_um,
                "frame_interval_seconds": frame_interval_seconds,
            })
        except Exception as exc:
            self.failed.emit(str(exc))
        finally:
            if cap is not None:
                cap.release()

    @staticmethod
    def _format_eta(seconds):
        seconds = max(0, int(seconds))
        if seconds < 60:
            return f"{seconds}s"
        minutes, sec = divmod(seconds, 60)
        if minutes < 60:
            return f"{minutes}m {sec:02d}s"
        hours, minutes = divmod(minutes, 60)
        return f"{hours}h {minutes:02d}m"

    @staticmethod
    def _track_dataframe(tracker):
        rows = []
        for track_id, track in tracker.tracks.items():
            for entry in track:
                c = entry["data"]
                rows.append({
                    "Track_ID": track_id, "Frame": entry["frame"], "Time_Seconds": entry["frame"] / max(1e-9, float(getattr(tracker, "fps", 1.0))), "Cell_ID": c["id"],
                    "X": c["centroid"][0], "Y": c["centroid"][1], "Area": c["area"],
                    "Aspect_Ratio": c.get("aspect_ratio"), "Circularity": c.get("circularity"),
                    "Solidity": c.get("solidity"), "Shape_Score": c.get("shape_score"),
                    "Border_Touching": c.get("border_touching"), "Artifact_Candidate": c.get("artifact_candidate"),
                    "Intensity_Mean": c.get("intensity_mean"), "Intensity_Median": c.get("intensity_median"),
                    "Intensity_Max": c.get("intensity_max"), "Intensity_Min": c.get("intensity_min"),
                    "Intensity_Std": c.get("intensity_std"), "Background_Mean": c.get("background_mean"),
                    "Intensity_Corrected_Mean": c.get("intensity_corrected_mean"),
                    "Integrated_Intensity": c.get("integrated_intensity"),
                    "Integrated_Intensity_Corrected": c.get("integrated_intensity_corrected"),
                    "Intensity_SNR": c.get("intensity_snr"),
                    "Red_Mean": c.get("red_mean"), "Green_Mean": c.get("green_mean"), "Blue_Mean": c.get("blue_mean"),
                    "Red_Corrected_Mean": c.get("red_corrected_mean"), "Green_Corrected_Mean": c.get("green_corrected_mean"), "Blue_Corrected_Mean": c.get("blue_corrected_mean"),
                    "Red_Integrated": c.get("red_integrated"), "Green_Integrated": c.get("green_integrated"), "Blue_Integrated": c.get("blue_integrated"),
                    "Pearson_Red_Green": c.get("Pearson_red_green"), "Pearson_Red_Blue": c.get("Pearson_red_blue"), "Pearson_Green_Blue": c.get("Pearson_green_blue"),
                    "Fluorescence_Quality": c.get("fluorescence_quality"),
                    "Intensity_Channel": c.get("intensity_channel"),
                    "Intensity_Source": c.get("intensity_source"),
                    "Source": c.get("source", "detected"),
                    "Interpolated": bool(c.get("interpolated", False)),
                })
        return pd.DataFrame(rows)

    @staticmethod
    def _interaction_dataframe(detections, detector):
        rows = []
        for frame, cells in detections.items():
            for item in detector.detect_interactions(cells):
                rows.append({
                    "Frame": frame, "Cell_1": item["cell1"], "Cell_2": item["cell2"],
                    "Track_1": item.get("track1"), "Track_2": item.get("track2"),
                    "Distance": item["distance"],
                })
        return pd.DataFrame(rows)

    @pyqtSlot()
    def cancel(self):
        """Request cooperative cancellation. The current inference step is allowed to finish safely, then the worker stops before processing another frame."""
        self.cancel_requested = True
