"""Desktop application for automated cell imaging analysis.

The normal workflow is intentionally data-driven: open a recording, let the
application calibrate itself from representative frames, review the proposed
settings, then run the full analysis. Manual controls remain available under
Advanced overrides when a specialized experiment needs them.
"""
import sys

if sys.platform == "win32":
    try:
        import torch
    except Exception as exc:
        raise RuntimeError(
            "PyTorch could not initialize. Follow docs/WINDOWS_SETUP.md. "
            f"Original error: {exc}"
        ) from exc
else:
    import torch

import pandas as pd
import cv2
from PyQt5.QtCore import Qt, QTimer, QThread, pyqtSignal
from PyQt5.QtGui import QImage, QPixmap
from PyQt5.QtWidgets import (
    QApplication, QMainWindow, QWidget, QVBoxLayout, QHBoxLayout, QLabel,
    QPushButton, QFileDialog, QMessageBox, QTabWidget, QTableWidget,
    QTableWidgetItem, QProgressBar, QSlider, QGroupBox, QCheckBox,
    QSpinBox, QDoubleSpinBox, QComboBox, QHeaderView, QAbstractItemView,
    QFormLayout, QSplitter, QListWidget, QListWidgetItem, QScrollArea
)

from config import Config
from video_handler import VideoHandler
from cell_tracking import TrackManager
from interaction_detection import InteractionDetector
from data_export import DataExporter
from acquisition_metadata import read_metadata
from statistics_analysis import StatisticsAnalyzer
from analysis_pipeline import AnalysisWorker
from visualization_utils import draw_frame


class MainWindow(QMainWindow):
    """Main PyQt application window. It owns the controls and presentation layer while analysis work runs in the background worker."""
    start_current = pyqtSignal(object)
    start_all = pyqtSignal(object)
    start_calibration = pyqtSignal(object)
    cancel_work = pyqtSignal()

    def __init__(self):
        super().__init__()
        self.setWindowTitle("Cell Imaging Analysis Tool")
        self.resize(1550, 920)
        self.video = VideoHandler()
        self.tracks = TrackManager()
        self.interactions = InteractionDetector(Config.INTERACTION_DISTANCE)
        self.exporter = DataExporter()
        self.current_frame = None
        self.current_frame_idx = 0
        self.detections = {}
        self.results = {}
        self.processing = False
        self.calibrated = False
        self.calibration = None
        self.pending_action = None
        self.live_tracks = {}
        self.live_interactions = []
        self.acquisition_metadata = {}

        self._build_worker()
        self._build_ui()
        self._connect()
        self._update_device_status()
        self._update_state()

    def _build_worker(self):
        self.thread = QThread(self)
        self.worker = AnalysisWorker()
        self.worker.moveToThread(self.thread)
        self.start_current.connect(self.worker.run_current, Qt.QueuedConnection)
        self.start_all.connect(self.worker.run_all, Qt.QueuedConnection)
        self.start_calibration.connect(self.worker.calibrate, Qt.QueuedConnection)
        self.cancel_work.connect(self.worker.cancel, Qt.QueuedConnection)
        self.worker.progress.connect(self._progress)
        self.worker.status.connect(self._status)
        self.worker.frame_detected.connect(self._frame_detected)
        self.worker.live_update.connect(self._live_update)
        self.worker.calibration_finished.connect(self._calibration_finished)
        self.worker.finished.connect(self._analysis_finished)
        self.worker.failed.connect(self._analysis_failed)
        self.thread.start()

    def _build_ui(self):
        root = QWidget()
        layout = QHBoxLayout(root)
        layout.setContentsMargins(6, 6, 6, 6)
        splitter = QSplitter(Qt.Horizontal)
        splitter.setChildrenCollapsible(False)

        # The control panel contains more information than can fit vertically
        # on a normal display. Scrolling the controls keeps each section
        # readable instead of shrinking every widget to fit the window.
        control_content = QWidget()
        control_content.setMinimumWidth(380)
        left = QVBoxLayout(control_content)
        left.setContentsMargins(8, 8, 8, 8)
        left.setSpacing(8)

        self._file_controls(left)
        self._device_controls(left)
        self._video_controls(left)
        self._calibration_controls(left)
        self._advanced_controls(left)
        self._analysis_controls(left)
        self._display_controls(left)
        left.addStretch(1)

        controls_scroll = QScrollArea()
        controls_scroll.setWidgetResizable(True)
        controls_scroll.setHorizontalScrollBarPolicy(Qt.ScrollBarAlwaysOff)
        controls_scroll.setVerticalScrollBarPolicy(Qt.ScrollBarAsNeeded)
        controls_scroll.setFrameShape(QScrollArea.NoFrame)
        controls_scroll.setWidget(control_content)

        display = QWidget()
        right = QVBoxLayout(display)
        right.setContentsMargins(4, 4, 4, 4)
        self._display_area(right)

        splitter.addWidget(controls_scroll)
        splitter.addWidget(display)
        splitter.setStretchFactor(0, 0)
        splitter.setStretchFactor(1, 1)
        splitter.setSizes([410, 1140])
        splitter.setCollapsible(0, False)
        layout.addWidget(splitter)
        self.setCentralWidget(root)
        self.status = self.statusBar()
        self.progress = QProgressBar()
        self.progress.setMinimumWidth(220)
        self.progress.setVisible(False)
        self.status.addPermanentWidget(self.progress)

    def _file_controls(self, layout):
        group = QGroupBox("Project")
        box = QVBoxLayout(group)
        self.open_btn = QPushButton("Open Image or Video")
        self.process_btn = QPushButton("Run Full Analysis")
        self.cancel_btn = QPushButton("Cancel")
        self.export_btn = QPushButton("Export Analysis")
        box.addWidget(self.open_btn)
        box.addWidget(self.process_btn)
        box.addWidget(self.cancel_btn)
        box.addWidget(self.export_btn)
        layout.addWidget(group)

    def _device_controls(self, layout):
        group = QGroupBox("Compute")
        form = QFormLayout(group)
        self.device_combo = QComboBox()
        self.device_combo.addItems(["Automatic", "GPU", "CPU"])
        self.device_status = QLabel()
        self.device_status.setWordWrap(True)
        form.addRow("Cellpose device", self.device_combo)
        form.addRow("Status", self.device_status)
        layout.addWidget(group)

    def _video_controls(self, layout):
        group = QGroupBox("Viewer")
        box = QVBoxLayout(group)
        self.frame_label = QLabel("Frame: 0 / 0")
        self.slider = QSlider(Qt.Horizontal)
        row = QHBoxLayout()
        self.prev_btn = QPushButton("Previous")
        self.play_btn = QPushButton("Play")
        self.next_btn = QPushButton("Next")
        row.addWidget(self.prev_btn)
        row.addWidget(self.play_btn)
        row.addWidget(self.next_btn)
        box.addWidget(self.frame_label)
        box.addWidget(self.slider)
        box.addLayout(row)
        layout.addWidget(group)

    def _calibration_controls(self, layout):
        group = QGroupBox("Automatic Calibration")
        box = QVBoxLayout(group)
        self.calibrate_btn = QPushButton("Calibrate From Video")
        self.auto_check = QCheckBox("Use automatic settings for analysis")
        self.auto_check.setChecked(True)
        self.calibration_summary = QLabel("Open a recording to analyze its image quality and cell geometry.")
        self.calibration_summary.setWordWrap(True)
        self.calibration_summary.setStyleSheet("padding: 4px;")
        box.addWidget(self.calibrate_btn)
        box.addWidget(self.auto_check)
        box.addWidget(self.calibration_summary)
        form = QFormLayout()
        self.pixel_x = QDoubleSpinBox(); self.pixel_x.setRange(0.000001, 10000.0); self.pixel_x.setDecimals(6); self.pixel_x.setSpecialValueText("Unknown")
        self.pixel_y = QDoubleSpinBox(); self.pixel_y.setRange(0.000001, 10000.0); self.pixel_y.setDecimals(6); self.pixel_y.setSpecialValueText("Unknown")
        self.frame_interval = QDoubleSpinBox(); self.frame_interval.setRange(0.000001, 86400.0); self.frame_interval.setDecimals(4); self.frame_interval.setSpecialValueText("Use FPS / metadata")
        self.pixel_x.setValue(0.0); self.pixel_y.setValue(0.0); self.frame_interval.setValue(0.0)
        form.addRow("Pixel size X (µm/px)", self.pixel_x)
        form.addRow("Pixel size Y (µm/px)", self.pixel_y)
        form.addRow("Frame interval (s)", self.frame_interval)
        box.addLayout(form)
        self.metadata_summary = QLabel("Physical calibration: unknown")
        self.metadata_summary.setWordWrap(True)
        box.addWidget(self.metadata_summary)
        layout.addWidget(group)

    def _advanced_controls(self, layout):
        group = QGroupBox("Advanced Overrides")
        group.setCheckable(True)
        group.setChecked(False)
        form = QFormLayout(group)
        self.diameter = QSpinBox(); self.diameter.setRange(5, 200); self.diameter.setValue(Config.CELLPOSE_DIAMETER)
        self.flow = QDoubleSpinBox(); self.flow.setRange(-10, 10); self.flow.setSingleStep(.05); self.flow.setValue(Config.CELLPOSE_FLOW_THRESHOLD)
        self.cellprob = QDoubleSpinBox(); self.cellprob.setRange(-10, 10); self.cellprob.setSingleStep(.05); self.cellprob.setValue(Config.CELLPOSE_CELLPROB_THRESHOLD)
        self.contrast = QCheckBox("Adaptive contrast enhancement"); self.contrast.setChecked(Config.USE_CONTRAST_ENHANCEMENT)
        self.channel = QComboBox(); self.channel.addItems(["Gray", "Red", "Green", "Blue"])
        self.track_range = QDoubleSpinBox(); self.track_range.setRange(1, 500); self.track_range.setValue(Config.TRACKING_RANGE)
        self.gap = QSpinBox(); self.gap.setRange(0, 20); self.gap.setValue(Config.MAX_FRAME_GAP)
        self.interaction_distance = QDoubleSpinBox(); self.interaction_distance.setRange(1, 1000); self.interaction_distance.setValue(Config.INTERACTION_DISTANCE)
        form.addRow("Cell diameter", self.diameter)
        form.addRow("Flow threshold", self.flow)
        form.addRow("Cell probability", self.cellprob)
        form.addRow("Image channel", self.channel)
        form.addRow(self.contrast)
        form.addRow("Tracking range", self.track_range)
        form.addRow("Max frame gap", self.gap)
        form.addRow("Interaction distance", self.interaction_distance)
        layout.addWidget(group)
        self.advanced_group = group

    def _analysis_controls(self, layout):
        group = QGroupBox("Analysis")
        form = QFormLayout(group)
        self.analysis_mode = QComboBox()
        self.analysis_mode.addItems(["Fast", "Balanced", "Maximum Accuracy"])
        self.analysis_mode.setCurrentText("Balanced")
        self.analysis_mode.setToolTip(
            "Fast uses fewer Cellpose anchor frames. Balanced is recommended. "
            "Maximum Accuracy runs Cellpose on every frame."
        )
        self.detect_btn = QPushButton("Preview Current Frame")
        self.track_btn = QPushButton("Track Detected Frames")
        self.track_combo = QComboBox()
        self.plot_btn = QPushButton("Plot Selected Track")
        form.addRow("Processing mode", self.analysis_mode)
        form.addRow(self.detect_btn)
        form.addRow(self.track_btn)
        form.addRow("Track", self.track_combo)
        form.addRow(self.plot_btn)
        layout.addWidget(group)

    def _display_controls(self, layout):
        group = QGroupBox("Display")
        box = QVBoxLayout(group)

        self.det_cb = QCheckBox("Show detections")
        self.det_cb.setChecked(True)
        self.det_mode = QComboBox()
        self.det_mode.addItems(["Cells", "Boxes", "Cells + Boxes"])
        self.det_mode.setCurrentText("Cells")
        self.det_mode.setToolTip("Choose whether detections are drawn as cell outlines, boxes, or both.")

        self.track_cb = QCheckBox("Show tracks")
        self.track_cb.setChecked(True)
        self.track_mode = QComboBox()
        self.track_mode.addItems(["All tracks", "Selected tracks", "Selected + all tracks"])
        self.track_mode.setCurrentText("All tracks")
        self.track_mode.setToolTip(
            "Show every track, only the marked tracks, or all tracks with marked tracks highlighted."
        )

        self.id_cb = QCheckBox("Show IDs")
        self.id_cb.setChecked(True)
        self.interaction_cb = QCheckBox("Show interaction / proximity lines")
        self.interaction_cb.setChecked(False)
        self.marked_label = QLabel("Marked tracks")
        self.marked_tracks = QListWidget()
        self.marked_tracks.setSelectionMode(QAbstractItemView.ExtendedSelection)
        self.marked_tracks.setMaximumHeight(130)
        self.marked_tracks.setToolTip(
            "Ctrl-click or Shift-click to mark one or several cells. In Selected mode, only these tracks are shown."
        )
        self.clear_marked_btn = QPushButton("Clear marked tracks")

        box.addWidget(self.det_cb)
        detection_row = QHBoxLayout()
        detection_row.addWidget(QLabel("Detection style"))
        detection_row.addWidget(self.det_mode, 1)
        box.addLayout(detection_row)
        box.addWidget(self.track_cb)
        track_row = QHBoxLayout()
        track_row.addWidget(QLabel("Track display"))
        track_row.addWidget(self.track_mode, 1)
        box.addLayout(track_row)
        box.addWidget(self.id_cb)
        box.addWidget(self.interaction_cb)
        self.marked_label.setStyleSheet("font-weight: bold; margin-top: 4px;")
        box.addWidget(self.marked_label)
        box.addWidget(self.marked_tracks)
        box.addWidget(self.clear_marked_btn)
        layout.addWidget(group)

    def _display_area(self, layout):
        self.video_label = QLabel("Open an image or video to begin")
        self.video_label.setAlignment(Qt.AlignCenter)
        self.video_label.setMinimumSize(650, 500)
        self.video_label.setStyleSheet("background: #111; color: #ddd;")
        self.tabs = QTabWidget()
        self._build_dashboard_tab()
        self._build_statistics_tab()
        self.tabs.addTab(self.video_label, "Viewer")
        self._add_table_tab("Detections", ["Frame", "Cell_ID", "Track_ID", "X", "Y", "Area", "Intensity_Mean", "Red_Mean", "Green_Mean", "Blue_Mean", "Source"])
        self._add_table_tab("Tracking", ["Track_ID", "Frame", "Cell_ID", "X", "Y", "Area", "Intensity_Mean"])
        self._add_table_tab("Relative Location", ["Track_ID", "Frame", "X", "Y", "X_Um", "Y_Um", "Relative_X", "Relative_Y", "Relative_X_Um", "Relative_Y_Um", "Relative_Distance", "Relative_Distance_Um", "Step_Distance", "Step_Distance_Um", "Nearest_Neighbor_Distance", "Speed_Um_Per_Min"])
        self._add_table_tab("Interactions", ["Frame", "Cell_1", "Cell_2", "Track_1", "Track_2", "Distance", "Distance_Um"])
        self._add_table_tab("Interaction Summary", ["Track_1", "Track_2", "Start_Frame", "End_Frame", "Duration_Frames", "Mean_Distance", "Mean_Distance_Um", "Minimum_Distance", "Minimum_Distance_Um"])
        self._add_table_tab("Population", ["Frame", "Time_Seconds", "Observed_Cells", "Active_Tracks", "Measured_Cells", "Interpolated_Cells", "New_Appearances", "Division_Events", "New_Daughter_Cells", "Reappearances", "Likely_Exits", "Possible_Deaths", "Interactions", "Unique_Interaction_Pairs"])
        self._add_table_tab("Cell Summary", ["Track_ID", "Parent_Track_ID", "First_Frame", "Last_Frame", "Lifetime_Seconds", "Observed_Frames", "Mean_Area", "Mean_Area_Um2", "Mean_Corrected_Intensity", "Mean_Speed_Pixels_Per_Second", "Mean_Speed_Um_Per_Min", "Fate"])
        self._add_table_tab("Events", ["event", "track_id", "frame", "last_seen_frame", "daughter_count", "reason"])
        layout.addWidget(self.tabs)

    def _build_dashboard_tab(self):
        page = QWidget()
        # The dashboard uses horizontal groups stacked vertically. A simple
        # vertical layout keeps the summary readable without an unnecessary grid.
        layout = QVBoxLayout(page)
        title = QLabel("Cell population overview")
        title.setStyleSheet("font-size: 20px; font-weight: bold; padding: 8px;")
        layout.addWidget(title)
        self.dashboard_labels = {}
        row = QHBoxLayout()
        for key, label in [("observed", "Observed cells"), ("active", "Active tracks"), ("new", "New appearances"), ("daughters", "Daughter cells"), ("divisions", "Division events"), ("interactions", "Interaction events"), ("deaths", "Possible deaths"), ("exits", "Likely exits")]:
            box = QGroupBox(label)
            box_layout = QVBoxLayout(box)
            value = QLabel("0")
            value.setStyleSheet("font-size: 18px; font-weight: bold;")
            box_layout.addWidget(value)
            self.dashboard_labels[key] = value
            row.addWidget(box)
            if len(self.dashboard_labels) == 4:
                layout.addLayout(row); row = QHBoxLayout()
        layout.addLayout(row)
        self.dashboard_note = QLabel(
            "Active means an identity has a tracked observation at that frame. "
            "Possible death is a review flag, not proof of biological death. "
            "Proximity is reported as interaction evidence, not proof of molecular contact."
        )
        self.dashboard_note.setWordWrap(True)
        self.dashboard_note.setStyleSheet("padding: 8px;")
        layout.addWidget(self.dashboard_note)
        self.tabs.addTab(page, "Dashboard")

    def _build_statistics_tab(self):
        """Create a compact statistics workspace; plots are rendered only after results exist."""
        page = QWidget(); layout = QVBoxLayout(page)
        self.stats_status = QLabel("Run an analysis to populate statistics."); self.stats_status.setWordWrap(True)
        layout.addWidget(self.stats_status)
        self.stats_buttons = []
        self.save_plot_btn = QPushButton("Save Last Plot")
        self.save_plot_btn.clicked.connect(self._save_last_plot)
        self.save_plot_btn.setEnabled(False)
        layout.addWidget(self.save_plot_btn)
        self._last_figure = None
        for title, key in [("Population over time", "population"), ("MSD curve", "msd"), ("Speed distribution", "speed"), ("Fate breakdown", "fate"), ("Trajectory overview", "trajectory"), ("Fluorescence vs area", "fluorescence")]:
            btn = QPushButton(f"Plot: {title}"); btn.clicked.connect(lambda _, k=key: self._plot_statistic(k)); layout.addWidget(btn); self.stats_buttons.append(btn)
        layout.addStretch(); self.tabs.addTab(page, "Statistics")

    def _plot_statistic(self, key):
        if not self.results: return
        try:
            import matplotlib.pyplot as plt
            from statistics_analysis import StatisticsAnalyzer
            fig, ax = plt.subplots()
            if key == "population":
                df=self.results.get("population", pd.DataFrame()); ax.plot(df.get("Time_Minutes", df.get("Time_Seconds", [])), df.get("Active_Tracks", []), label="Active"); ax.plot(df.get("Time_Minutes", df.get("Time_Seconds", [])), df.get("Observed_Cells", []), label="Observed"); ax.set_xlabel("Time (min)"); ax.set_ylabel("Cells"); ax.legend()
            elif key == "msd":
                df=StatisticsAnalyzer.msd(self.results.get("tracking"), self.results.get("pixel_size_x_um"), self.results.get("pixel_size_y_um"), self.results.get("frame_interval_seconds")); ax.plot(df.get("Lag_Seconds", []), df.get("MSD", [])); ax.set_xlabel("Lag (s)"); ax.set_ylabel("MSD (µm²)" if self.results.get("pixel_size_x_um") else "MSD (pixels²)")
            elif key == "speed":
                df=StatisticsAnalyzer.speed_distribution(self.results.get("cell_summary")); ax.hist(df.get("Mean_Speed", pd.Series(dtype=float)).dropna(), bins=20); ax.set_xlabel("Mean speed"); ax.set_ylabel("Tracks")
            elif key == "fate":
                df=StatisticsAnalyzer.fate_counts(self.results.get("cell_summary")); ax.bar(df.get("Fate", []), df.get("Count", [])); ax.tick_params(axis="x", rotation=45); ax.set_ylabel("Tracks")
            elif key == "trajectory":
                df=self.results.get("tracking", pd.DataFrame());
                for tid,g in df.groupby("Track_ID"):
                    ax.plot(g["X"], g["Y"], linewidth=0.8)
                ax.invert_yaxis(); ax.set_xlabel("X (px)"); ax.set_ylabel("Y (px)"); ax.set_title("Cell trajectories")
            elif key == "fluorescence":
                df=self.results.get("detections", pd.DataFrame()); x=df.get("Area_Um2", df.get("Area", [])); y=df.get("Intensity_Corrected_Mean", []); ax.scatter(x,y,s=8); ax.set_xlabel("Area (µm²)" if "Area_Um2" in df else "Area (px²)"); ax.set_ylabel("Corrected intensity")
            fig.tight_layout(); self._last_figure = fig; self.save_plot_btn.setEnabled(True); plt.show()
        except Exception as exc:
            QMessageBox.warning(self, "Plot unavailable", f"Could not create the statistic plot:\n{exc}")

    def _save_last_plot(self):
        """Save the currently displayed statistic figure as PNG or SVG."""
        if self._last_figure is None:
            return
        path, _ = QFileDialog.getSaveFileName(self, "Save Figure", "cell_analysis_figure.png", "PNG (*.png);;SVG (*.svg)")
        if not path:
            return
        try:
            self._last_figure.savefig(path, dpi=300, bbox_inches="tight")
            self.status.showMessage(f"Figure saved to {path}", 5000)
        except Exception as exc:
            QMessageBox.warning(self, "Figure export failed", str(exc))

    def _update_dashboard(self, result):
        pop = result.get("population_df", pd.DataFrame())
        if pop is None or pop.empty:
            return
        last = pop.iloc[-1]
        self.dashboard_labels["observed"].setText(str(int(last.get("Observed_Cells", 0))))
        self.dashboard_labels["active"].setText(str(int(last.get("Active_Tracks", 0))))
        self.dashboard_labels["new"].setText(str(int(pop.get("New_Appearances", pd.Series(dtype=int)).sum())))
        self.dashboard_labels["daughters"].setText(str(int(pop.get("New_Daughter_Cells", pd.Series(dtype=int)).sum())))
        self.dashboard_labels["divisions"].setText(str(int(pop.get("Division_Events", pd.Series(dtype=int)).sum())))
        self.dashboard_labels["interactions"].setText(str(int(pop.get("Interactions", pd.Series(dtype=int)).sum())))
        self.dashboard_labels["deaths"].setText(str(int(pop.get("Possible_Deaths", pd.Series(dtype=int)).sum())))
        self.dashboard_labels["exits"].setText(str(int(pop.get("Likely_Exits", pd.Series(dtype=int)).sum())))

    def _add_table_tab(self, title, headers):
        table = QTableWidget(0, len(headers))
        table.setHorizontalHeaderLabels(headers)
        table.setEditTriggers(QAbstractItemView.NoEditTriggers)
        table.setSelectionBehavior(QAbstractItemView.SelectRows)
        table.setAlternatingRowColors(True)
        table.setWordWrap(False)
        table.setHorizontalScrollMode(QAbstractItemView.ScrollPerPixel)
        table.setVerticalScrollMode(QAbstractItemView.ScrollPerPixel)
        # Keep columns adjustable instead of forcing every wide results table
        # to expand beyond the viewport. The table can scroll horizontally.
        table.horizontalHeader().setSectionResizeMode(QHeaderView.Interactive)
        table.horizontalHeader().setStretchLastSection(True)
        setattr(self, title.lower().replace(" ", "_") + "_table", table)
        self.tabs.addTab(table, title)

    def _connect(self):
        self.open_btn.clicked.connect(self.open_file)
        self.process_btn.clicked.connect(self.run_full_analysis)
        self.cancel_btn.clicked.connect(self.cancel_analysis)
        self.export_btn.clicked.connect(self.export_analysis)
        self.calibrate_btn.clicked.connect(self.calibrate_video)
        self.detect_btn.clicked.connect(self.detect_current)
        self.track_btn.clicked.connect(self.track_detected)
        self.plot_btn.clicked.connect(self.plot_track)
        self.slider.valueChanged.connect(self._seek)
        self.prev_btn.clicked.connect(self.video.prev_frame)
        self.next_btn.clicked.connect(self.video.next_frame)
        self.play_btn.clicked.connect(self.toggle_play)
        self.video.frame_updated.connect(self._show_frame)
        self.interaction_distance.valueChanged.connect(self._set_interaction_distance)
        self.device_combo.currentIndexChanged.connect(self._device_changed)
        self.auto_check.toggled.connect(self._update_state)
        self.analysis_mode.currentIndexChanged.connect(self._update_state)
        self.det_cb.toggled.connect(self._redraw)
        self.det_mode.currentTextChanged.connect(lambda *_: self._redraw())
        self.track_cb.toggled.connect(lambda *_: self._redraw())
        self.track_mode.currentTextChanged.connect(lambda *_: self._redraw())
        self.id_cb.toggled.connect(lambda *_: self._redraw())
        self.interaction_cb.toggled.connect(lambda *_: self._redraw())
        self.marked_tracks.itemSelectionChanged.connect(self._redraw)
        self.clear_marked_btn.clicked.connect(self.marked_tracks.clearSelection)

    def _update_device_status(self):
        if torch.cuda.is_available():
            name = torch.cuda.get_device_name(0)
            self.device_status.setText(f"CUDA GPU available: {name}")
        else:
            self.device_status.setText("No CUDA GPU detected. CPU mode is available.")

    def _device_changed(self):
        if self.video.total_frames and not self.processing:
            self.calibrated = False
            self.calibration_summary.setText("Compute device changed. Recalibration is recommended.")
        self._update_state()

    def _device_value(self):
        choice = self.device_combo.currentText()
        if choice == "GPU":
            if not torch.cuda.is_available():
                QMessageBox.warning(self, "GPU unavailable", "CUDA is not available in this PyTorch installation. CPU will be used.")
                return False
            return True
        if choice == "CPU":
            return False
        return bool(torch.cuda.is_available())

    def open_file(self):
        path, _ = QFileDialog.getOpenFileName(
            self, "Open Image or Video", "",
            "Media (*.mp4 *.avi *.mov *.mkv *.wmv *.png *.jpg *.jpeg *.tif *.tiff *.bmp)"
        )
        if not path:
            return
        if self.video.load_video(path):
            self.acquisition_metadata = read_metadata(path)
            self.detections.clear(); self.tracks.reset(); self.results.clear()
            self.calibrated = False; self.calibration = None
            self._clear_tables(); self._update_state()
            meta=self.acquisition_metadata
            if meta.get("pixel_size_x_um") and meta.get("pixel_size_y_um"):
                self.pixel_x.setValue(float(meta["pixel_size_x_um"])); self.pixel_y.setValue(float(meta["pixel_size_y_um"]))
            if meta.get("frame_interval_seconds"):
                self.frame_interval.setValue(float(meta["frame_interval_seconds"]))
            self.metadata_summary.setText(f"Metadata: {meta.get('source','none')} | Pixel: {meta.get('pixel_size_x_um','unknown')} × {meta.get('pixel_size_y_um','unknown')} µm/px | Δt: {meta.get('frame_interval_seconds','unknown')} s")
            self.status.showMessage("Media loaded. Starting automatic calibration...")
            self.calibrate_video(auto=True)

    def calibrate_video(self, auto=False):
        if not self.video.video_path or self.processing:
            return
        self.processing = True
        self.pending_action = None
        self.progress.setVisible(True); self.progress.setValue(0)
        self.calibration_summary.setText("Sampling representative frames and estimating cell scale, image channel, contrast, motion, and spatial thresholds...")
        self._update_state()
        self.start_calibration.emit((self.video.video_path, self._device_value(), {"pixel_size_x_um": self.pixel_x.value() or None, "pixel_size_y_um": self.pixel_y.value() or None, "frame_interval_seconds": self.frame_interval.value() or None}))

    def _calibration_finished(self, result):
        self.processing = False
        self.calibrated = True
        self.calibration = result
        self._apply_calibration(result)
        self.progress.setVisible(False)
        self.calibration_summary.setText(self._calibration_text(result))
        self._update_state()
        if self.pending_action == "full":
            self.pending_action = None
            QTimer.singleShot(50, self.run_full_analysis)
        elif self.pending_action == "current":
            self.pending_action = None
            QTimer.singleShot(50, self.detect_current)

    def _apply_calibration(self, result):
        self.diameter.setValue(int(result["cell_diameter"]))
        self.flow.setValue(float(result["flow_threshold"]))
        self.cellprob.setValue(float(result["cellprob_threshold"]))
        self.contrast.setChecked(bool(result["contrast_enhancement"]))
        self.channel.setCurrentText(result["channel"])
        self.track_range.setValue(float(result["tracking_range"]))
        self.gap.setValue(int(result["max_frame_gap"]))
        self.interaction_distance.setValue(float(result["interaction_distance"]))

    @staticmethod
    def _calibration_text(result):
        return (
            f"{result['confidence']} confidence | {result['channel']} channel | "
            f"cell scale ~{result['cell_diameter']} px | tracking {result['tracking_range']:.1f} px | "
            f"interaction {result['interaction_distance']:.1f} px\n"
            f"Sampled {result['sample_frames']} frames. {result['notes'][0]} "
            f"{' '.join(result['notes'][1:])}"
        )

    def _settings(self):
        # Auto mode uses the latest calibration as the source of truth. When
        # Advanced overrides are enabled, the spinboxes become the explicit
        # contract for detection/tracking settings instead.
        if self.auto_check.isChecked() and self.calibration:
            return {
                "diameter": self.calibration["cell_diameter"],
                "flow_threshold": self.calibration["flow_threshold"],
                "cellprob_threshold": self.calibration["cellprob_threshold"],
                "enhance": self.calibration["contrast_enhancement"],
                "channel": self.calibration["channel"],
                "tracking_range": self.calibration["tracking_range"],
                "max_frame_gap": self.calibration["max_frame_gap"],
                "interaction_distance": self.calibration["interaction_distance"],
                "use_gpu": self._device_value(),
                "analysis_mode": self.analysis_mode.currentText(),
                "detection_interval": self.calibration.get("detection_interval", 4),
                "pixel_size_x_um": self.pixel_x.value() or None, "pixel_size_y_um": self.pixel_y.value() or None,
                "frame_interval_seconds": self.frame_interval.value() or None,
            }
        return {
            "diameter": self.diameter.value(), "flow_threshold": self.flow.value(),
            "cellprob_threshold": self.cellprob.value(), "enhance": self.contrast.isChecked(),
            "channel": self.channel.currentText(), "tracking_range": self.track_range.value(),
            "max_frame_gap": self.gap.value(), "interaction_distance": self.interaction_distance.value(),
            "use_gpu": self._device_value(),
            "analysis_mode": self.analysis_mode.currentText(),
            "detection_interval": self.calibration.get("detection_interval", 4) if self.calibration else 4,
            "pixel_size_x_um": self.pixel_x.value() or None, "pixel_size_y_um": self.pixel_y.value() or None,
            "frame_interval_seconds": self.frame_interval.value() or None,
        }

    def _ensure_calibration(self, action):
        # Run/Preview can be requested before calibration finishes. Store the
        # requested action and replay it after the worker reports calibration.
        if self.auto_check.isChecked() and not self.calibrated:
            self.pending_action = action
            self.calibrate_video()
            return False
        return True

    def detect_current(self):
        if not self.video.total_frames or self.processing:
            return
        # In Auto mode, calibration is a prerequisite because it supplies the
        # image scale and tracking settings used by the preview detector.
        if not self._ensure_calibration("current"):
            return
        if self.current_frame is None:
            return
        self.processing = True; self.progress.setVisible(True); self.progress.setValue(0); self._update_state()
        self.start_current.emit((self.current_frame.copy(), self.current_frame_idx, self._settings()))

    def run_full_analysis(self):
        if not self.video.total_frames or self.processing:
            return
        # Keep the same Auto/Advanced contract as the single-frame preview:
        # never start a full scan with stale automatic parameters.
        if not self._ensure_calibration("full"):
            return
        self.processing = True; self.progress.setVisible(True); self.progress.setValue(0); self._clear_tables(); self._update_state()
        self.status.showMessage("Running full segmentation, tracking, and spatial analysis...")
        self.start_all.emit((self.video.video_path, self._settings()))

    def cancel_analysis(self):
        if self.processing:
            self.cancel_work.emit()
            self.status.showMessage("Cancellation requested. The current segmentation will finish, then the partial scan will be finalized.")

    def _progress(self, value):
        self.progress.setValue(int(value))

    def _status(self, text):
        self.status.showMessage(text)

    def _frame_detected(self, frame_idx, cells):
        self.detections[int(frame_idx)] = cells
        self._redraw()

    def _live_update(self, frame_idx, frame, cells, tracks, interactions):
        """Update the viewer during a running analysis without waiting for completion."""
        # Analysis can produce frames much faster than Qt needs to redraw them.
        # The worker already throttles live signals, so this method only updates
        # GUI state and never performs additional analysis work.
        self.current_frame_idx = int(frame_idx)
        self.current_frame = frame
        self.detections[int(frame_idx)] = cells
        self.live_tracks = tracks or {}
        self.live_interactions = interactions or []
        self.frame_label.setText(f"Live frame: {self.current_frame_idx + 1} / {self.video.total_frames}")
        self.slider.blockSignals(True)
        self.slider.setValue(self.current_frame_idx)
        self.slider.blockSignals(False)
        self._redraw(live=True)

    def _analysis_finished(self, result):
        self.processing = False
        self.progress.setVisible(False)
        mode = result.get("mode")
        if mode == "current":
            self.detections[result["frame"]] = result["cells"]
            self._populate_table(self.detections_table, self._detection_rows(self.detections))
            self._redraw()
            self.status.showMessage(f"Preview complete: {len(result['cells'])} cells detected.", 5000)
        elif mode == "cancelled":
            if result.get("tracks") is not None:
                self.detections = result.get("detections", {})
                self.tracks = result["tracks"]
                self.results = {
                    "detections": result.get("detection_df", pd.DataFrame()),
                    "tracking": result.get("track_df", pd.DataFrame()),
                    "relative_location": result.get("relative_df", pd.DataFrame()),
                    "interactions": result.get("interaction_df", pd.DataFrame()),
                    "interaction_summary": result.get("interaction_summary_df", pd.DataFrame()),
                    "population": result.get("population_df", pd.DataFrame()),
                    "cell_summary": result.get("track_summary_df", pd.DataFrame()),
                    "events": result.get("events_df", pd.DataFrame()),
                    "pixel_size_x_um": result.get("pixel_size_x_um"), "pixel_size_y_um": result.get("pixel_size_y_um"),
                    "frame_interval_seconds": result.get("frame_interval_seconds"),
                }
                self._populate_table(self.detections_table, result.get("detection_df", pd.DataFrame()).to_dict("records"))
                self._populate_table(self.tracking_table, result.get("track_df", pd.DataFrame()).to_dict("records"))
                self._populate_table(self.relative_location_table, result.get("relative_df", pd.DataFrame()).to_dict("records"))
                self._populate_table(self.interactions_table, result.get("interaction_df", pd.DataFrame()).to_dict("records"))
                self._populate_table(self.interaction_summary_table, result.get("interaction_summary_df", pd.DataFrame()).to_dict("records"))
                self._populate_table(self.population_table, result.get("population_df", pd.DataFrame()).to_dict("records"))
                self._populate_table(self.cell_summary_table, result.get("track_summary_df", pd.DataFrame()).to_dict("records"))
                self._populate_table(self.events_table, result.get("events_df", pd.DataFrame()).to_dict("records"))
                self._update_dashboard(result)
                self.status.showMessage(
                    f"Scan cancelled after {result.get('frames_processed', 0):,} frames. Partial results are available.", 8000
                )
            else:
                self.status.showMessage("Scan cancelled before any frames were completed.", 5000)
            self.live_tracks = {}
            self.live_interactions = []
            self._redraw()
        elif mode == "all":
            self.detections = result["detections"]
            self.tracks = result["tracks"]
            self.results = {
                "detections": result["detection_df"],
                "tracking": result["track_df"],
                "relative_location": result["relative_df"],
                "interactions": result["interaction_df"],
                "interaction_summary": result.get("interaction_summary_df", pd.DataFrame()),
                "population": result.get("population_df", pd.DataFrame()),
                "cell_summary": result.get("track_summary_df", pd.DataFrame()),
                "events": result.get("events_df", pd.DataFrame()),
                "pixel_size_x_um": result.get("pixel_size_x_um"), "pixel_size_y_um": result.get("pixel_size_y_um"),
                "frame_interval_seconds": result.get("frame_interval_seconds"),
            }
            self._populate_table(self.detections_table, result["detection_df"].to_dict("records"))
            self._populate_table(self.tracking_table, result["track_df"].to_dict("records"))
            self._populate_table(self.relative_location_table, result["relative_df"].to_dict("records"))
            self._populate_table(self.interactions_table, result["interaction_df"].to_dict("records"))
            self._populate_table(self.interaction_summary_table, result.get("interaction_summary_df", pd.DataFrame()).to_dict("records"))
            self._populate_table(self.population_table, result.get("population_df", pd.DataFrame()).to_dict("records"))
            self._populate_table(self.cell_summary_table, result.get("track_summary_df", pd.DataFrame()).to_dict("records"))
            self._populate_table(self.events_table, result.get("events_df", pd.DataFrame()).to_dict("records"))
            self._update_dashboard(result)
            if result.get("pixel_size_x_um") and result.get("pixel_size_y_um"):
                self.stats_status.setText(f"Physical calibration: {result['pixel_size_x_um']:.6g} × {result['pixel_size_y_um']:.6g} µm/px | frame interval {result.get('frame_interval_seconds', 0):.6g} s. Raw pixel measurements remain available in exports.")
            else:
                self.stats_status.setText("Physical calibration is unavailable. Statistics remain in pixels/frames where required; no biological scale is guessed.")
            self.track_combo.clear()
            for track_id in sorted(self.tracks.tracks):
                self.track_combo.addItem(str(track_id), track_id)
            self._populate_marked_tracks()
            self.live_tracks = {}
            self.live_interactions = []
            self.status.showMessage(
                f"Analysis complete: {result['frames_processed']} frames, {len(self.tracks.tracks)} tracks, "
                f"{len(result['relative_df'])} relative-location measurements. "
                f"Cellpose ran on {result.get('anchor_frames', result['frames_processed'])} anchor frames.", 10000
            )
            self._redraw()
        self._update_state()

    def _analysis_failed(self, message):
        self.processing = False
        self.progress.setVisible(False)
        self._update_state()
        QMessageBox.critical(self, "Analysis failed", str(message))

    def _populate_marked_tracks(self):
        """Refresh the multi-select track list while preserving any IDs that were already marked."""
        previous = self._selected_track_ids()
        self.marked_tracks.blockSignals(True)
        self.marked_tracks.clear()
        for track_id in sorted(self.tracks.tracks):
            item = QListWidgetItem(f"Track {track_id}")
            item.setData(Qt.UserRole, int(track_id))
            self.marked_tracks.addItem(item)
            if int(track_id) in previous:
                item.setSelected(True)
        self.marked_tracks.blockSignals(False)

    def _selected_track_ids(self):
        """Return the persistent IDs currently marked by the user."""
        return {int(item.data(Qt.UserRole)) for item in self.marked_tracks.selectedItems()}

    def _show_frame(self, frame_idx, frame):
        self.current_frame_idx = int(frame_idx)
        self.current_frame = frame
        self.frame_label.setText(f"Frame: {self.current_frame_idx + 1} / {self.video.total_frames}")
        self.slider.blockSignals(True)
        self.slider.setRange(0, max(0, self.video.total_frames - 1))
        self.slider.setValue(self.current_frame_idx)
        self.slider.blockSignals(False)
        self._redraw()

    def _seek(self, value):
        self.video.seek(int(value))

    def toggle_play(self):
        if not self.video.total_frames:
            return
        if not hasattr(self, "timer"):
            self.timer = QTimer(self)
            self.timer.timeout.connect(self._advance_frame)
        if self.timer.isActive():
            self.timer.stop(); self.play_btn.setText("Play")
        else:
            interval = max(1, int(1000 / max(1.0, self.video.frame_rate)))
            self.timer.start(interval); self.play_btn.setText("Pause")

    def _advance_frame(self):
        if not self.video.next_frame():
            self.timer.stop(); self.play_btn.setText("Play")

    def _redraw(self, live=False):
        """Render the current frame using explicit overlay modes and marked tracks."""
        if self.current_frame is None:
            return
        frame_detections = self.detections.get(self.current_frame_idx, [])
        if live or self.processing:
            frame_tracks = self.live_tracks
            interactions = self.live_interactions
        else:
            track_entries = self.tracks.get_tracks_for_frame(self.current_frame_idx)
            frame_tracks = {}
            for track_id, _ in track_entries:
                track = self.tracks.get_track_data(track_id) or []
                frame_tracks[track_id] = track
            interactions = self.interactions.detect_interactions(frame_detections)

        selected = self._selected_track_ids()
        detection_style = self.det_mode.currentText() if self.det_cb.isChecked() else "None"
        track_mode = self.track_mode.currentText() if self.track_cb.isChecked() else "Off"
        out = draw_frame(
            self.current_frame, detections=frame_detections, tracks=frame_tracks,
            interactions=interactions, detection_style=detection_style,
            track_mode=track_mode, selected_tracks=selected,
            show_ids=self.id_cb.isChecked(),
            show_interactions=self.interaction_cb.isChecked(),
            frame_idx=self.current_frame_idx,
        )
        rgb = cv2.cvtColor(out, cv2.COLOR_BGR2RGB)
        h, w, ch = rgb.shape
        image = QImage(rgb.data, w, h, ch * w, QImage.Format_RGB888).copy()
        pixmap = QPixmap.fromImage(image)
        self.video_label.setPixmap(pixmap.scaled(self.video_label.size(), Qt.KeepAspectRatio, Qt.SmoothTransformation))

    def track_detected(self):
        if not self.detections:
            return
        self.tracks = TrackManager(self.track_range.value(), self.gap.value())
        self.tracks.track_all(self.detections, self.video.width, self.video.height)
        self.track_combo.clear()
        for track_id in sorted(self.tracks.tracks):
            self.track_combo.addItem(str(track_id), track_id)
        self._populate_marked_tracks()
        self.results["tracking"] = self._track_dataframe(self.tracks)
        self._populate_table(self.tracking_table, self.results["tracking"].to_dict("records"))
        self._update_state(); self._redraw()
        self.status.showMessage(f"Tracking complete: {len(self.tracks.tracks)} tracks.", 5000)

    def plot_track(self):
        track_id = self.track_combo.currentData()
        if track_id is None:
            return
        track = self.tracks.get_track_data(int(track_id))
        if not track:
            return
        try:
            import matplotlib.pyplot as plt
            xs = [e["data"]["centroid"][0] for e in track]
            ys = [e["data"]["centroid"][1] for e in track]
            fig, ax = plt.subplots()
            ax.plot(xs, ys, marker="o", markersize=2)
            ax.invert_yaxis()
            ax.set_xlabel("X position (pixels)"); ax.set_ylabel("Y position (pixels)")
            ax.set_title(f"Track {track_id} trajectory")
            ax.set_aspect("equal", adjustable="datalim")
            fig.tight_layout(); plt.show()
        except Exception as exc:
            QMessageBox.warning(self, "Plot unavailable", f"Could not create the trajectory plot:\n{exc}")

    def export_analysis(self):
        if not self.results:
            return
        path, _ = QFileDialog.getSaveFileName(
            self, "Export Analysis", "cell_analysis.xlsx", "Excel Workbook (*.xlsx);;CSV (*.csv)"
        )
        if not path:
            return
        try:
            if path.lower().endswith(".csv"):
                self.exporter.export_data(self.results.get("relative_location", pd.DataFrame()), path)
            else:
                self.exporter.export_workbook(path, **self.results)
            QMessageBox.information(self, "Export complete", f"Results exported to:\n{path}")
        except Exception as exc:
            QMessageBox.critical(self, "Export failed", str(exc))

    @staticmethod
    def _detection_rows(detections):
        rows = []
        for frame, cells in sorted(detections.items()):
            for c in cells:
                rows.append({
                    "Frame": frame, "Cell_ID": c.get("id", ""),
                    "X": c.get("centroid", (None, None))[0], "Y": c.get("centroid", (None, None))[1],
                    "Area": c.get("area", ""), "Intensity_Mean": c.get("intensity_mean", ""),
                    "Source": c.get("source", "detected"),
                    "Interpolated": bool(c.get("interpolated", False)),
                    "Intensity_Std": c.get("intensity_std", ""),
                })
        return rows

    @staticmethod
    def _track_dataframe(tracker):
        rows = []
        for track_id, track in tracker.tracks.items():
            for entry in track:
                c = entry["data"]
                rows.append({
                    "Track_ID": track_id, "Frame": entry["frame"], "Cell_ID": c.get("id", ""),
                    "X": c["centroid"][0], "Y": c["centroid"][1], "Area": c.get("area", ""),
                    "Intensity_Mean": c.get("intensity_mean", ""),
                })
        return pd.DataFrame(rows)

    def _populate_table(self, table, rows):
        table.setRowCount(len(rows))
        if not rows:
            return
        headers = [table.horizontalHeaderItem(i).text() for i in range(table.columnCount())]
        for r, row in enumerate(rows):
            for c, header in enumerate(headers):
                value = row.get(header, "")
                if value != value:
                    value = ""
                table.setItem(r, c, QTableWidgetItem(str(value)))

    def _clear_tables(self):
        for table in (self.detections_table, self.tracking_table, self.relative_location_table, self.interactions_table, self.interaction_summary_table, self.population_table, self.cell_summary_table, self.events_table):
            table.setRowCount(0)

    def _set_interaction_distance(self, value):
        Config.INTERACTION_DISTANCE = float(value)
        self.interactions.update_threshold(value)

    def _update_state(self):
        has_media = self.video.total_frames > 0
        busy = self.processing
        self.open_btn.setEnabled(not busy)
        self.calibrate_btn.setEnabled(has_media and not busy)
        self.process_btn.setEnabled(has_media and not busy)
        self.detect_btn.setEnabled(has_media and not busy)
        self.track_btn.setEnabled(bool(self.detections) and not busy)
        self.export_btn.setEnabled(bool(self.results) and not busy)
        self.cancel_btn.setEnabled(busy)
        self.prev_btn.setEnabled(has_media); self.next_btn.setEnabled(has_media); self.slider.setEnabled(has_media)
        self.plot_btn.setEnabled(bool(self.tracks.tracks) and not busy)

    def closeEvent(self, event):
        if self.processing:
            self.cancel_work.emit()
        if hasattr(self, "timer"):
            self.timer.stop()
        self.video.release(); self.thread.quit(); self.thread.wait(3000)
        event.accept()


if __name__ == "__main__":
    app = QApplication(sys.argv)
    window = MainWindow()
    window.show()
    sys.exit(app.exec_())
