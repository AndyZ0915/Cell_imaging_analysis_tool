"""Statistical summaries and plotting data for cell-imaging results.

These calculations intentionally return data rather than owning the GUI. That
keeps statistics reproducible and makes the same numbers available to plots,
CSV/Excel export, and future notebook workflows.
"""
import numpy as np
import pandas as pd

class StatisticsAnalyzer:
    """Build common population, motility, fluorescence, morphology, and fate summaries."""

    @staticmethod
    def msd(track_df, pixel_size_x_um=None, pixel_size_y_um=None, frame_interval_s=None):
        """Calculate mean squared displacement by lag, using only real observations."""
        if track_df is None or track_df.empty or frame_interval_s is None:
            return pd.DataFrame()
        px = float(pixel_size_x_um) if pixel_size_x_um else None
        py = float(pixel_size_y_um) if pixel_size_y_um else None
        rows=[]
        for tid, g in track_df.groupby("Track_ID"):
            g=g.sort_values("Frame")
            if len(g)<3: continue
            frames=g["Frame"].to_numpy(dtype=int)
            x=g["X"].to_numpy(float); y=g["Y"].to_numpy(float)
            interp=g.get("Interpolated", pd.Series(False,index=g.index)).to_numpy(bool)
            for lag in range(1, len(g)):
                vals=[]
                for i in range(len(g)-lag):
                    if interp[i] or interp[i+lag] or frames[i+lag]-frames[i] != lag: continue
                    dx=x[i+lag]-x[i]; dy=y[i+lag]-y[i]
                    if px and py: dx*=px; dy*=py
                    vals.append(dx*dx+dy*dy)
                if vals:
                    rows.append({"Lag_Frames":lag,"Lag_Seconds":lag*float(frame_interval_s),"MSD":float(np.mean(vals)),"N_Contributing":len(vals),"Track_ID":tid})
        raw=pd.DataFrame(rows)
        if raw.empty: return raw
        agg=raw.groupby(["Lag_Frames","Lag_Seconds"],as_index=False).agg(MSD=("MSD","mean"),N_Contributing=("N_Contributing","sum"),Track_Count=("Track_ID","nunique"))
        return agg

    @staticmethod
    def speed_distribution(track_summary):
        if track_summary is None or track_summary.empty: return pd.DataFrame()
        col="Mean_Speed_Um_Per_Min" if "Mean_Speed_Um_Per_Min" in track_summary else "Mean_Speed_Pixels_Per_Second"
        return track_summary[["Track_ID",col]].dropna().rename(columns={col:"Mean_Speed"})

    @staticmethod
    def fate_counts(track_summary):
        if track_summary is None or track_summary.empty: return pd.DataFrame(columns=["Fate","Count"])
        return track_summary["Fate"].fillna("unknown").value_counts().rename_axis("Fate").reset_index(name="Count")

    @staticmethod
    def interaction_counts(interaction_df):
        if interaction_df is None or interaction_df.empty: return pd.DataFrame(columns=["Frame","Interactions"])
        return interaction_df.groupby("Frame").size().reset_index(name="Interactions")
