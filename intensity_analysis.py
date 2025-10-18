import numpy as np
import pandas as pd
from PyQt5.QtCore import QObject, pyqtSignal
from config import Config
import logging

logger = logging.getLogger(__name__)


class IntensityAnalyzer(QObject):
    analysis_complete = pyqtSignal(object)
    progress_updated = pyqtSignal(int)

    def __init__(self):
        super().__init__()
        self.results = pd.DataFrame()
        self.current_analysis = None

    def analyze_frame(self, frame_idx, cells):
        """Analyze fluorescence intensity for a single frame"""
        try:
            frame_results = []

            for cell in cells:
                frame_results.append({
                    "Frame": frame_idx,
                    "Cell_ID": cell["id"],
                    "Centroid_X": cell["centroid"][0],
                    "Centroid_Y": cell["centroid"][1],
                    "Area": cell["area"],
                    "Aspect_Ratio": cell["aspect_ratio"],
                    "Intensity_Mean": cell["intensity_mean"],
                    "Intensity_Max": cell["intensity_max"],
                    "Intensity_Min": cell["intensity_min"],
                    "Intensity_Std": cell["intensity_std"]
                })

            # Update progress
            self.progress_updated.emit(100)

            return pd.DataFrame(frame_results)
        except Exception as e:
            logger.error(f"Intensity analysis error: {e}")
            return pd.DataFrame()

    def update_results(self, new_results):
        """Update the overall results with new frame data"""
        if new_results.empty:
            return

        if self.results.empty:
            self.results = new_results
        else:
            self.results = pd.concat([self.results, new_results], ignore_index=True)

        self.analysis_complete.emit(self.results)

    def save_to_excel(self, file_path):
        """Save results to Excel file"""
        try:
            if not self.results.empty:
                self.results.to_excel(file_path, index=False)
                return True
            return False
        except Exception as e:
            logger.error(f"Error saving to Excel: {e}")
            return False

    def reset(self):
        """Reset all analysis data"""
        self.results = pd.DataFrame()
        self.current_analysis = None