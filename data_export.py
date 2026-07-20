import pandas as pd
from PyQt5.QtCore import QObject, pyqtSignal
import logging
import os

logger = logging.getLogger(__name__)

class DataExporter(QObject):
    export_complete = pyqtSignal(str)
    export_failed = pyqtSignal(str)

    def __init__(self):
        super().__init__()

    def export_data(self, data, file_path, file_type='excel'):
        """Export data to specified file format"""
        try:
            if not isinstance(data, pd.DataFrame):
                self.export_failed.emit("Data must be a pandas DataFrame")
                return False

            file_dir = os.path.dirname(file_path)
            if file_dir:
                os.makedirs(file_dir, exist_ok=True)

            if file_type == 'excel':
                data.to_excel(file_path, index=False)
            elif file_type == 'csv':
                data.to_csv(file_path, index=False)
            else:
                self.export_failed.emit(f"Unsupported file type: {file_type}")
                return False

            self.export_complete.emit(file_path)
            return True
        except Exception as e:
            logger.error(f"Export failed: {e}")
            self.export_failed.emit(str(e))
            return False

    def export_tracks(self, track_manager, file_path):
        """Export track data to Excel"""
        try:
            track_data = []
            for track_id, track in track_manager.tracks.items():
                for entry in track:
                    track_data.append({
                        "Track_ID": track_id,
                        "Frame": entry["frame"],
                        "Cell_ID": entry["data"]["id"],
                        "X": entry["data"]["centroid"][0],
                        "Y": entry["data"]["centroid"][1],
                        "Area": entry["data"]["area"],
                        "Aspect_Ratio": entry["data"]["aspect_ratio"],
                        "Intensity_Mean": entry["data"]["intensity_mean"],
                        "Intensity_Max": entry["data"]["intensity_max"]
                    })

            df = pd.DataFrame(track_data)
            return self.export_data(df, file_path)
        except Exception as e:
            logger.error(f"Track export failed: {e}")
            return False