"""Quantitative intensity and morphology export.

Intensity is measured from the original acquisition channel, not the contrast-
enhanced image used for segmentation. Interpolated tracking frames are marked
missing for mask-dependent intensity values rather than copying stale values.
"""
import pandas as pd

class IntensityAnalyzer:
    """Converts per-cell morphology and fluorescence measurements into a tabular format suitable for analysis and export."""

    @staticmethod
    def detections_to_dataframe(detections):
        """Convert per-frame cell measurements into a flat table for export and downstream analysis."""
        rows = []
        for frame, cells in sorted(detections.items()):
            for cell in cells:
                rows.append({
                    "Frame": frame, "Cell_ID": cell["id"], "Track_ID": cell.get("track_id"),
                    "X": cell["centroid"][0], "Y": cell["centroid"][1], "Area": cell["area"],
                    "Aspect_Ratio": cell.get("aspect_ratio"), "Circularity": cell.get("circularity"),
                    "Solidity": cell.get("solidity"), "Extent": cell.get("extent"),
                    "Shape_Score": cell.get("shape_score"), "Border_Touching": cell.get("border_touching"),
                    "Artifact_Candidate": cell.get("artifact_candidate"),
                    "Intensity_Mean": cell.get("intensity_mean"),
                    "Red_Mean": cell.get("red_mean"), "Green_Mean": cell.get("green_mean"), "Blue_Mean": cell.get("blue_mean"),
                    "Red_Corrected_Mean": cell.get("red_corrected_mean"), "Green_Corrected_Mean": cell.get("green_corrected_mean"), "Blue_Corrected_Mean": cell.get("blue_corrected_mean"),
                    "Red_Integrated": cell.get("red_integrated"), "Green_Integrated": cell.get("green_integrated"), "Blue_Integrated": cell.get("blue_integrated"),
                    "Fluorescence_Quality": cell.get("fluorescence_quality"),
                    "Intensity_Median": cell.get("intensity_median"),
                    "Intensity_Max": cell.get("intensity_max"),
                    "Intensity_Min": cell.get("intensity_min"),
                    "Intensity_Std": cell.get("intensity_std"),
                    "Background_Mean": cell.get("background_mean"),
                    "Background_Std": cell.get("background_std"),
                    "Intensity_Corrected_Mean": cell.get("intensity_corrected_mean"),
                    "Integrated_Intensity": cell.get("integrated_intensity"),
                    "Integrated_Intensity_Corrected": cell.get("integrated_intensity_corrected"),
                    "Intensity_SNR": cell.get("intensity_snr"),
                    "Intensity_Channel": cell.get("intensity_channel"),
                    "Intensity_Source": cell.get("intensity_source"),
                    "Source": cell.get("source", "detected"),
                    "Interpolated": bool(cell.get("interpolated", False)),
                })
        return pd.DataFrame(rows)
