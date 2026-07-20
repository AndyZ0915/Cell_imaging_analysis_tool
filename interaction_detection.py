import numpy as np
from PyQt5.QtCore import QObject, pyqtSignal
from config import Config
import logging

logger = logging.getLogger(__name__)


class InteractionDetector(QObject):
    interactions_detected = pyqtSignal(object)

    def __init__(self):
        super().__init__()
        self.interaction_threshold = Config.TRACKING_RANGE  # pixels
        self.interaction_history = []

    def detect_interactions(self, cells):
        """Detect interactions between cells based on distance"""
        try:
            interactions = []
            num_cells = len(cells)

            if num_cells < 2:
                return interactions

            # Calculate pairwise distances
            for i in range(num_cells):
                for j in range(i + 1, num_cells):
                    cell1 = cells[i]
                    cell2 = cells[j]

                    dist = np.linalg.norm(
                        np.array(cell1["centroid"]) - np.array(cell2["centroid"]))

                    if dist < self.interaction_threshold:
                        interactions.append({
                            "cell1": cell1["id"],
                            "cell2": cell2["id"],
                            "distance": dist,
                            "centroid1": cell1["centroid"],
                            "centroid2": cell2["centroid"]
                        })

            if interactions:
                self.interactions_detected.emit(interactions)

            return interactions
        except Exception as e:
            logger.error(f"Interaction detection error: {e}")
            return []

    def update_threshold(self, new_threshold):
        """Update the interaction distance threshold"""
        self.interaction_threshold = new_threshold