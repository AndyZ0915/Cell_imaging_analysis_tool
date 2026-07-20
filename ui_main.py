import sys
import os
import numpy as np
import pandas as pd
import cv2
from PyQt5.QtWidgets import (QMainWindow, QWidget, QVBoxLayout, QHBoxLayout,
                             QLabel, QPushButton, QFileDialog, QMessageBox,
                             QTabWidget, QGraphicsView, QGraphicsScene,
                             QGraphicsPixmapItem, QSplitter, QTableWidget,
                             QTableWidgetItem, QProgressBar, QSlider, QGroupBox,
                             QCheckBox, QSpinBox, QDoubleSpinBox, QComboBox,
                             QDockWidget, QTextEdit, QAction, QMenu, QToolBar,
                             QApplication)
from PyQt5.QtCore import Qt, QTimer, pyqtSlot, QSize
from PyQt5.QtGui import QPixmap, QImage, QColor, QIcon, QPainter

from config import Config
from video_handler import VideoHandler
from cell_detection import CellDetector
from cell_tracking import TrackManager
from intensity_analysis import IntensityAnalyzer
from data_export import DataExporter
from interaction_detection import InteractionDetector
from visualization_utils import (draw_detections, draw_tracks, create_intensity_plot,
                                 draw_frame_with_detections_and_tracks)


class MainWindow(QMainWindow):
    def __init__(self):
        super().__init__()
        self.setWindowTitle("Cell Analysis Toolkit")
        self.setGeometry(100, 100, 1400, 900)

        # Initialize modules
        self.video_handler = VideoHandler()
        self.cell_detector = CellDetector()
        self.track_manager = TrackManager()
        self.intensity_analyzer = IntensityAnalyzer()
        self.data_exporter = DataExporter()
        self.interaction_detector = InteractionDetector()

        # State variables
        self.current_frame = None
        self.current_frame_idx = 0
        self.cells = []
        self.is_playing = False
        self.show_detections = True
        self.show_tracks = True
        self.processing_timer = QTimer()
        self.processing_timer.setSingleShot(True)
        self.play_timer = QTimer()
        self.video_info = {}
        self.current_track_id = None
        self.batch_processing = False
        self.batch_frames_pending = 0

        # Initialize UI
        self._setup_ui()
        self._create_actions()
        self._create_menus()
        self._create_toolbar()
        self._connect_signals()

        # Update UI state
        self._update_ui_state()

    def _setup_ui(self):
        # Main widget and layout
        self.main_widget = QWidget()
        self.setCentralWidget(self.main_widget)
        self.main_layout = QHBoxLayout(self.main_widget)

        # Splitter for left/right panels
        self.splitter = QSplitter(Qt.Horizontal)

        # Left panel - controls
        self.control_panel = QWidget()
        self.control_layout = QVBoxLayout(self.control_panel)
        self.control_layout.setAlignment(Qt.AlignTop)

        # Right panel - display
        self.display_panel = QWidget()
        self.display_layout = QVBoxLayout(self.display_panel)

        # Setup control panels
        self._setup_file_controls()
        self._setup_video_controls()
        self._setup_detection_controls()
        self._setup_visualization_controls()
        self._setup_analysis_controls()

        # Setup display area
        self._setup_display_area()

        # Add panels to splitter
        self.splitter.addWidget(self.control_panel)
        self.splitter.addWidget(self.display_panel)
        self.main_layout.addWidget(self.splitter)

        # Status bar
        self.status_bar = self.statusBar()
        self.progress_bar = QProgressBar()
        self.progress_bar.setMaximum(100)
        self.progress_bar.setVisible(False)
        self.status_bar.addPermanentWidget(self.progress_bar)

        # Set default values
        self._load_default_settings()

    def _setup_file_controls(self):
        file_group = QGroupBox("File Operations")
        file_layout = QVBoxLayout(file_group)

        self.load_file_btn = QPushButton("Load Image/Video")
        self.export_btn = QPushButton("Export Results")
        self.export_btn.setEnabled(False)

        file_layout.addWidget(self.load_file_btn)
        file_layout.addWidget(self.export_btn)
        self.control_layout.addWidget(file_group)

    def _setup_video_controls(self):
        video_group = QGroupBox("Video Controls")
        video_layout = QVBoxLayout(video_group)

        self.frame_slider = QSlider(Qt.Horizontal)
        self.frame_slider.setTickPosition(QSlider.TicksBelow)

        control_buttons = QHBoxLayout()
        self.play_btn = QPushButton("Play")
        self.prev_btn = QPushButton("Previous")
        self.next_btn = QPushButton("Next")

        control_buttons.addWidget(self.prev_btn)
        control_buttons.addWidget(self.play_btn)
        control_buttons.addWidget(self.next_btn)

        self.frame_label = QLabel("Frame: 0/0")

        video_layout.addWidget(self.frame_label)
        video_layout.addWidget(self.frame_slider)
        video_layout.addLayout(control_buttons)
        self.control_layout.addWidget(video_group)

    def _setup_detection_controls(self):
        detect_group = QGroupBox("Detection Settings")
        detect_layout = QVBoxLayout(detect_group)

        params_layout = QHBoxLayout()
        self.diameter_spin = QSpinBox()
        self.diameter_spin.setRange(1, 100)
        params_layout.addWidget(QLabel("Diameter:"))
        params_layout.addWidget(self.diameter_spin)

        self.flow_thresh_spin = QDoubleSpinBox()
        self.flow_thresh_spin.setRange(0.0, 1.0)
        self.flow_thresh_spin.setSingleStep(0.1)
        params_layout.addWidget(QLabel("Flow Thresh:"))
        params_layout.addWidget(self.flow_thresh_spin)

        self.cellprob_thresh_spin = QDoubleSpinBox()
        self.cellprob_thresh_spin.setRange(-6.0, 6.0)
        self.cellprob_thresh_spin.setSingleStep(0.1)
        params_layout.addWidget(QLabel("CellProb Thresh:"))
        params_layout.addWidget(self.cellprob_thresh_spin)

        self.contrast_cb = QCheckBox("Enhance Contrast")
        self.contrast_cb.setChecked(True)

        detect_layout.addLayout(params_layout)
        detect_layout.addWidget(self.contrast_cb)

        action_layout = QHBoxLayout()
        self.detect_btn = QPushButton("Detect Current Frame")
        self.detect_btn.setEnabled(False)
        self.detect_all_btn = QPushButton("Detect All Frames")
        self.detect_all_btn.setEnabled(False)
        self.track_btn = QPushButton("Track Cells")
        self.track_btn.setEnabled(False)

        action_layout.addWidget(self.detect_btn)
        action_layout.addWidget(self.detect_all_btn)
        action_layout.addWidget(self.track_btn)
        detect_layout.addLayout(action_layout)

        self.control_layout.addWidget(detect_group)

    def _setup_visualization_controls(self):
        vis_group = QGroupBox("Visualization")
        vis_layout = QVBoxLayout(vis_group)

        self.show_detections_cb = QCheckBox("Show Detections")
        self.show_detections_cb.setChecked(True)
        self.show_tracks_cb = QCheckBox("Show Tracks")
        self.show_tracks_cb.setChecked(True)
        self.show_ids_cb = QCheckBox("Show IDs")
        self.show_ids_cb.setChecked(True)

        vis_layout.addWidget(self.show_detections_cb)
        vis_layout.addWidget(self.show_tracks_cb)
        vis_layout.addWidget(self.show_ids_cb)
        self.control_layout.addWidget(vis_group)

    def _setup_analysis_controls(self):
        analysis_group = QGroupBox("Analysis")
        analysis_layout = QVBoxLayout(analysis_group)

        # Track selection
        track_layout = QHBoxLayout()
        track_layout.addWidget(QLabel("Track ID:"))
        self.track_combo = QComboBox()
        self.track_combo.setEnabled(False)
        track_layout.addWidget(self.track_combo)

        # Interaction detection
        interaction_layout = QHBoxLayout()
        interaction_layout.addWidget(QLabel("Interaction Dist:"))
        self.interaction_spin = QSpinBox()
        self.interaction_spin.setRange(1, 200)
        self.interaction_spin.setValue(50)
        interaction_layout.addWidget(self.interaction_spin)

        # Analysis buttons
        self.analyze_btn = QPushButton("Analyze Current Frame")
        self.analyze_btn.setEnabled(False)
        self.analyze_all_btn = QPushButton("Analyze All Frames")
        self.analyze_all_btn.setEnabled(False)
        self.plot_intensity_btn = QPushButton("Plot Intensity")
        self.plot_intensity_btn.setEnabled(False)

        analysis_layout.addLayout(track_layout)
        analysis_layout.addLayout(interaction_layout)
        analysis_layout.addWidget(self.analyze_btn)
        analysis_layout.addWidget(self.analyze_all_btn)
        analysis_layout.addWidget(self.plot_intensity_btn)
        self.control_layout.addWidget(analysis_group)

    def _setup_display_area(self):
        # Video display label
        self.video_label = QLabel()
        self.video_label.setAlignment(Qt.AlignCenter)
        self.video_label.setMinimumSize(640, 480)
        self.video_label.setStyleSheet("background-color: black;")
        self.video_label.setText("No video loaded")

        # Results table
        self.results_table = QTableWidget()
        self.results_table.setColumnCount(10)
        self.results_table.setHorizontalHeaderLabels([
            "Frame", "Cell ID", "X", "Y", "Area", "Aspect Ratio",
            "Mean Int", "Max Int", "Min Int", "Std Int"
        ])
        self.results_table.setEditTriggers(QTableWidget.NoEditTriggers)

        # Tab widget for display options
        self.display_tabs = QTabWidget()
        self.display_tabs.addTab(self.video_label, "Video")
        self.display_tabs.addTab(self.results_table, "Results")

        self.display_layout.addWidget(self.display_tabs)

    def _create_actions(self):
        # File actions
        self.open_file_action = QAction(QIcon("icons/open_file.png"), "Open Image/Video", self)
        self.export_action = QAction(QIcon("icons/export.png"), "Export Results", self)
        self.exit_action = QAction("Exit", self)
        self.exit_action.setShortcut("Ctrl+Q")

        # View actions
        self.toggle_detections_action = QAction("Toggle Detections", self, checkable=True)
        self.toggle_detections_action.setChecked(True)
        self.toggle_tracks_action = QAction("Toggle Tracks", self, checkable=True)
        self.toggle_tracks_action.setChecked(True)

        # Tool actions
        self.play_action = QAction(QIcon("icons/play.png"), "Play/Pause", self)
        self.prev_action = QAction(QIcon("icons/prev.png"), "Previous", self)
        self.next_action = QAction(QIcon("icons/next.png"), "Next", self)
        self.detect_action = QAction(QIcon("icons/detect.png"), "Detect Current Frame", self)
        self.detect_all_action = QAction(QIcon("icons/detect_all.png"), "Detect All Frames", self)
        self.track_action = QAction(QIcon("icons/track.png"), "Track Cells", self)

        # Help actions
        self.about_action = QAction("About", self)

    def _create_menus(self):
        menubar = self.menuBar()

        # File menu
        file_menu = menubar.addMenu("File")
        file_menu.addAction(self.open_file_action)
        file_menu.addSeparator()
        file_menu.addAction(self.export_action)
        file_menu.addSeparator()
        file_menu.addAction(self.exit_action)

        # View menu
        view_menu = menubar.addMenu("View")
        view_menu.addAction(self.toggle_detections_action)
        view_menu.addAction(self.toggle_tracks_action)

        # Help menu
        help_menu = menubar.addMenu("Help")
        help_menu.addAction(self.about_action)

    def _create_toolbar(self):
        toolbar = QToolBar("Main Toolbar")
        toolbar.setIconSize(QSize(24, 24))
        self.addToolBar(toolbar)

        # Add actions to toolbar
        toolbar.addAction(self.open_file_action)
        toolbar.addSeparator()
        toolbar.addAction(self.play_action)
        toolbar.addAction(self.prev_action)
        toolbar.addAction(self.next_action)
        toolbar.addSeparator()
        toolbar.addAction(self.detect_action)
        toolbar.addAction(self.detect_all_action)
        toolbar.addAction(self.track_action)
        toolbar.addSeparator()
        toolbar.addAction(self.export_action)

    def _connect_signals(self):
        # File actions
        self.open_file_action.triggered.connect(self.load_file)
        self.load_file_btn.clicked.connect(self.load_file)
        self.export_action.triggered.connect(self.export_results)
        self.export_btn.clicked.connect(self.export_results)
        self.exit_action.triggered.connect(self.close)

        # Button connections
        self.play_btn.clicked.connect(self.toggle_play)
        self.prev_btn.clicked.connect(self.prev_frame)
        self.next_btn.clicked.connect(self.next_frame)
        self.detect_btn.clicked.connect(self.detect_cells)
        self.detect_all_btn.clicked.connect(self.detect_all_frames)
        self.track_btn.clicked.connect(self.track_cells)
        self.analyze_btn.clicked.connect(self.analyze_frame)
        self.analyze_all_btn.clicked.connect(self.analyze_all_frames)
        self.plot_intensity_btn.clicked.connect(self.plot_intensity)

        # Action connections
        self.play_action.triggered.connect(self.toggle_play)
        self.prev_action.triggered.connect(self.prev_frame)
        self.next_action.triggered.connect(self.next_frame)
        self.detect_action.triggered.connect(self.detect_cells)
        self.detect_all_action.triggered.connect(self.detect_all_frames)
        self.track_action.triggered.connect(self.track_cells)

        # Slider connection
        self.frame_slider.valueChanged.connect(self.slider_moved)

        # Checkbox connections
        self.show_detections_cb.stateChanged.connect(self.toggle_detections)
        self.show_tracks_cb.stateChanged.connect(self.toggle_tracks)
        self.contrast_cb.stateChanged.connect(self.toggle_contrast)

        # Detection/interaction parameter spinbox connections
        self.diameter_spin.valueChanged.connect(self.update_diameter)
        self.flow_thresh_spin.valueChanged.connect(self.update_flow_threshold)
        self.cellprob_thresh_spin.valueChanged.connect(self.update_cellprob_threshold)
        self.interaction_spin.valueChanged.connect(self.update_interaction_threshold)

        # Video handler signals
        self.video_handler.frame_updated.connect(self.update_frame_display)
        self.video_handler.loading_progress.connect(self.update_loading_progress)
        self.video_handler.finished.connect(self.video_loaded)

        # Cell detector signals
        self.cell_detector.signals.finished.connect(self.detection_finished)
        self.cell_detector.signals.progress.connect(self.update_progress)

        # Track manager signals
        self.track_manager.progress_updated.connect(self.update_progress)
        self.track_manager.finished.connect(self.tracking_finished)
        self.track_manager.tracks_updated.connect(self.update_track_display)

        # Intensity analyzer signals
        self.intensity_analyzer.progress_updated.connect(self.update_progress)
        self.intensity_analyzer.analysis_complete.connect(self.analysis_complete)

        # Data exporter signals
        self.data_exporter.export_complete.connect(self.export_complete)
        self.data_exporter.export_failed.connect(self.export_failed)

        # Interaction detector signals
        self.interaction_detector.interactions_detected.connect(self.show_interactions)

        # Timer connections
        self.play_timer.timeout.connect(self.next_frame)
        self.processing_timer.timeout.connect(self.processing_timeout)

    def _load_default_settings(self):
        """Load default settings from config"""
        self.diameter_spin.setValue(Config.CELLPOSE_DIAMETER)
        self.flow_thresh_spin.setValue(Config.CELLPOSE_FLOW_THRESHOLD)
        self.cellprob_thresh_spin.setValue(Config.CELLPOSE_CELLPROB_THRESHOLD)
        self.contrast_cb.setChecked(Config.USE_CONTRAST_ENHANCEMENT)
        self.interaction_spin.setValue(Config.TRACKING_RANGE)

    def _update_ui_state(self):
        """Update UI elements based on current state"""
        has_video = self.video_handler.total_frames > 0
        has_detections = len(self.cell_detector.frame_detections) > 0
        has_tracks = len(self.track_manager.tracks) > 0

        self.play_btn.setEnabled(has_video)
        self.prev_btn.setEnabled(has_video)
        self.next_btn.setEnabled(has_video)
        self.frame_slider.setEnabled(has_video)

        self.detect_btn.setEnabled(has_video)
        self.detect_all_btn.setEnabled(has_video)
        self.track_btn.setEnabled(has_detections)

        self.analyze_btn.setEnabled(has_detections)
        self.analyze_all_btn.setEnabled(has_video)
        self.plot_intensity_btn.setEnabled(self.current_track_id is not None)

        self.export_btn.setEnabled(has_detections or has_tracks)
        self.export_action.setEnabled(has_detections or has_tracks)

        self.track_combo.setEnabled(has_tracks)

        if has_tracks:
            self.update_track_combobox()

    def update_frame_display(self, frame_idx, frame):
        """Update the display with the current frame"""
        self.current_frame = frame
        self.current_frame_idx = frame_idx

        # Update frame info
        self.frame_label.setText(f"Frame: {frame_idx + 1}/{self.video_handler.total_frames}")
        self.frame_slider.setMaximum(self.video_handler.total_frames - 1)
        self.frame_slider.setValue(frame_idx)

        # Get detections and tracks for this frame
        cells = self.cell_detector.get_detections_for_frame(frame_idx)

        # Process frame for display
        display_frame = draw_frame_with_detections_and_tracks(
            frame, frame_idx, self.cell_detector, self.track_manager,
            self.show_detections, self.show_tracks
        )

        # Convert to QImage and display
        height, width, channel = display_frame.shape
        bytes_per_line = 3 * width
        q_img = QImage(display_frame.data, width, height, bytes_per_line, QImage.Format_RGB888)
        pixmap = QPixmap.fromImage(q_img)

        # Scale pixmap to fit label while maintaining aspect ratio
        scaled_pixmap = pixmap.scaled(
            self.video_label.size(),
            Qt.KeepAspectRatio,
            Qt.SmoothTransformation
        )
        self.video_label.setPixmap(scaled_pixmap)

        # Update results table with current frame detections
        self.update_results_table(cells)

    def update_results_table(self, cells):
        """Update the results table with current frame data"""
        self.results_table.setRowCount(0)

        if not cells:
            return

        for cell in cells:
            row = self.results_table.rowCount()
            self.results_table.insertRow(row)

            items = [
                str(cell["frame"]),
                str(cell["id"]),
                f"{cell['centroid'][0]:.1f}",
                f"{cell['centroid'][1]:.1f}",
                f"{cell['area']:.1f}",
                f"{cell['aspect_ratio']:.2f}",
                f"{cell['intensity_mean']:.1f}",
                f"{cell['intensity_max']:.1f}",
                f"{cell['intensity_min']:.1f}",
                f"{cell['intensity_std']:.1f}"
            ]

            for col, text in enumerate(items):
                item = QTableWidgetItem(text)
                item.setTextAlignment(Qt.AlignCenter)
                self.results_table.setItem(row, col, item)

        self.results_table.resizeColumnsToContents()

    def update_track_combobox(self):
        """Update the track selection combobox"""
        self.track_combo.clear()
        for track_id in sorted(self.track_manager.tracks.keys()):
            self.track_combo.addItem(str(track_id), track_id)

    def update_track_display(self):
        """Update display when tracks change"""
        self.update_track_combobox()
        self._update_ui_state()

    def update_progress(self, value):
        """Update progress bar"""
        self.progress_bar.setValue(value)

    def update_loading_progress(self, value):
        """Update loading progress"""
        self.progress_bar.setValue(value)
        if value == 100:
            self.progress_bar.setVisible(False)

    def slider_moved(self, value):
        """Handle frame slider movement"""
        if not self.is_playing:
            self.video_handler.seek(value)

    def toggle_play(self):
        """Toggle video playback"""
        self.is_playing = not self.is_playing
        if self.is_playing:
            self.play_btn.setText("Pause")
            self.play_action.setText("Pause")
            self.play_timer.start(int(1000 / self.video_handler.frame_rate))
        else:
            self.play_btn.setText("Play")
            self.play_action.setText("Play")
            self.play_timer.stop()

    def prev_frame(self):
        """Go to previous frame"""
        self.video_handler.prev_frame()

    def next_frame(self):
        """Go to next frame"""
        self.video_handler.next_frame()

    def toggle_detections(self):
        """Toggle detection display"""
        self.show_detections = self.show_detections_cb.isChecked()
        self.update_frame_display(self.current_frame_idx, self.current_frame)

    def toggle_tracks(self):
        """Toggle track display"""
        self.show_tracks = self.show_tracks_cb.isChecked()
        self.update_frame_display(self.current_frame_idx, self.current_frame)

    def toggle_contrast(self):
        """Toggle contrast enhancement"""
        Config.USE_CONTRAST_ENHANCEMENT = self.contrast_cb.isChecked()

    def update_diameter(self, value):
        """Update the Cellpose diameter parameter from the UI"""
        Config.CELLPOSE_DIAMETER = value

    def update_flow_threshold(self, value):
        """Update the Cellpose flow threshold parameter from the UI"""
        Config.CELLPOSE_FLOW_THRESHOLD = value

    def update_cellprob_threshold(self, value):
        """Update the Cellpose cellprob threshold parameter from the UI"""
        Config.CELLPOSE_CELLPROB_THRESHOLD = value

    def update_interaction_threshold(self, value):
        """Update the interaction detection distance threshold from the UI"""
        self.interaction_detector.update_threshold(value)

    def load_file(self):
        """Load an image or video file"""
        file_path, _ = QFileDialog.getOpenFileName(
            self, "Open Image/Video", "",
            "Media Files (*.png *.jpg *.jpeg *.tif *.tiff *.avi *.mp4 *.mov)"
        )

        if file_path:
            self.progress_bar.setVisible(True)
            self.video_label.setText("Loading media...")
            self.cell_detector.clear_detections()
            self.track_manager.reset()
            self.intensity_analyzer.reset()
            self.video_handler.load_video(file_path)

    def video_loaded(self, result):
        """Handle video loading completion"""
        status, data = result

        if status == 'success':
            self.video_info = data
            self.frame_slider.setMaximum(self.video_handler.total_frames - 1)
            self._update_ui_state()
            self.status_bar.showMessage(f"Loaded {data['message']}", 5000)

            # Show first frame
            self.video_handler.seek(0)
        else:
            QMessageBox.critical(self, "Error", data)

    def detect_cells(self):
        """Run cell detection on current frame"""
        if self.current_frame is None:
            return

        self.progress_bar.setVisible(True)
        self.cell_detector.detect_cells(self.current_frame, self.current_frame_idx)

    def detect_all_frames(self):
        """Run cell detection on all frames"""
        if not self.video_handler.total_frames:
            return

        self.batch_processing = True
        self.batch_frames_pending = 0
        self.progress_bar.setVisible(True)

        # Dispatch detection for all frames. detect_cells() runs each frame's
        # detection asynchronously on a background thread pool, so we track
        # how many are outstanding and only report completion once they've
        # all actually finished (see detection_finished below).
        for frame_idx in range(self.video_handler.total_frames):
            frame = self.video_handler.get_frame(frame_idx)
            if frame is None:
                continue

            self.cell_detector.detect_cells(frame, frame_idx)
            self.batch_frames_pending += 1

        if self.batch_frames_pending == 0:
            self.batch_processing = False

    def detection_finished(self, result):
        """Handle cell detection completion"""
        status, data = result

        if status == 'success':
            self.cells = data
            self.update_frame_display(self.current_frame_idx, self.current_frame)
            self._update_ui_state()

            if not self.batch_processing:
                self.status_bar.showMessage(f"Detected {len(self.cells)} cells in frame {self.current_frame_idx + 1}",
                                            5000)

            # Detect interactions
            interactions = self.interaction_detector.detect_interactions(self.cells)
            if interactions and not self.batch_processing:
                self.status_bar.showMessage(f"Found {len(interactions)} interactions", 5000)
        else:
            QMessageBox.critical(self, "Detection Error", data)

        if self.batch_processing:
            self.batch_frames_pending -= 1
            if self.batch_frames_pending <= 0:
                self.batch_processing = False
                self.status_bar.showMessage("Finished processing all frames", 5000)

    def track_cells(self):
        """Run cell tracking"""
        if not self.cell_detector.frame_detections:
            return

        self.progress_bar.setVisible(True)

        if not self.track_manager.tracks:  # First frame
            # Find first frame with detections
            first_frame = next(iter(sorted(self.cell_detector.frame_detections.keys())))
            cells = self.cell_detector.get_detections_for_frame(first_frame)
            self.track_manager.initialize(first_frame, cells)
            self.video_handler.seek(first_frame)
        else:
            # Track current frame
            cells = self.cell_detector.get_detections_for_frame(self.current_frame_idx)
            self.track_manager.update(self.current_frame_idx, cells)

    def tracking_finished(self, result):
        """Handle tracking completion"""
        status, message = result

        if status == 'success':
            self._update_ui_state()
            self.status_bar.showMessage(message, 5000)
        else:
            QMessageBox.critical(self, "Tracking Error", message)

    def analyze_frame(self):
        """Analyze current frame"""
        cells = self.cell_detector.get_detections_for_frame(self.current_frame_idx)
        if not cells:
            return

        self.progress_bar.setVisible(True)
        frame_results = self.intensity_analyzer.analyze_frame(
            self.current_frame_idx, cells)
        self.intensity_analyzer.update_results(frame_results)

    def analyze_all_frames(self):
        """Analyze all frames in the video"""
        if not self.video_handler.total_frames:
            return

        self.progress_bar.setVisible(True)

        # Process all frames with detections
        for frame_idx, cells in self.cell_detector.frame_detections.items():
            frame_results = self.intensity_analyzer.analyze_frame(frame_idx, cells)
            self.intensity_analyzer.update_results(frame_results)

        self.status_bar.showMessage("Finished analyzing all frames", 5000)

    def analysis_complete(self, results):
        """Handle analysis completion"""
        self._update_ui_state()
        self.status_bar.showMessage(f"Analyzed {len(results)} cells", 5000)

    def plot_intensity(self):
        """Plot intensity for selected track"""
        track_id = self.track_combo.currentData()
        if not track_id:
            return

        track_data = self.track_manager.get_track_data(track_id)
        if not track_data:
            return

        plot_img = create_intensity_plot(track_data)

        # Display in new window
        plot_window = QMainWindow(self)
        plot_window.setWindowTitle(f"Intensity Plot - Track {track_id}")

        scene = QGraphicsScene()
        view = QGraphicsView(scene)

        height, width, channel = plot_img.shape
        bytes_per_line = 3 * width
        q_img = QImage(plot_img.data, width, height, bytes_per_line, QImage.Format_RGB888)
        pixmap = QPixmap.fromImage(q_img)

        scene.addItem(QGraphicsPixmapItem(pixmap))
        plot_window.setCentralWidget(view)
        plot_window.show()

    def show_interactions(self, interactions):
        """Display detected interactions"""
        # Could implement visualization of interactions here
        pass

    def export_results(self):
        """Export analysis results"""
        if not self.intensity_analyzer.results.empty:
            file_path, _ = QFileDialog.getSaveFileName(
                self, "Export Results", "",
                "Excel Files (*.xlsx);;CSV Files (*.csv)"
            )

            if file_path:
                if file_path.endswith('.csv'):
                    self.data_exporter.export_data(
                        self.intensity_analyzer.results, file_path, 'csv')
                else:
                    self.data_exporter.export_data(
                        self.intensity_analyzer.results, file_path, 'excel')

    def export_complete(self, file_path):
        """Handle successful export"""
        QMessageBox.information(self, "Export Complete",
                                f"Results exported to {file_path}")

    def export_failed(self, message):
        """Handle failed export"""
        QMessageBox.critical(self, "Export Failed", message)

    def processing_timeout(self):
        """Handle processing timeout"""
        QMessageBox.warning(self, "Timeout",
                            "Processing took too long and was stopped")
        self.progress_bar.setVisible(False)

    def closeEvent(self, event):
        """Handle window close event"""
        self.play_timer.stop()
        self.video_handler.release()
        event.accept()


if __name__ == "__main__":
    app = QApplication(sys.argv)
    window = MainWindow()
    window.show()
    sys.exit(app.exec_())