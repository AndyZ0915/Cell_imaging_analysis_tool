"""CSV and Excel export."""
import os
import pandas as pd

class DataExporter:
    """Exports analysis tables to CSV files or a multi-sheet Excel workbook."""

    @staticmethod
    def export_data(data, path):
        """Write a single analysis table to CSV."""
        if not isinstance(data, pd.DataFrame):
            raise TypeError("data must be a pandas DataFrame")
        os.makedirs(os.path.dirname(os.path.abspath(path)), exist_ok=True)
        ext = os.path.splitext(path)[1].lower()
        if ext == ".csv":
            data.to_csv(path, index=False)
        elif ext in (".xlsx", ".xls"):
            data.to_excel(path, index=False)
        else:
            raise ValueError("Use a .csv or .xlsx file")
        return path

    @staticmethod
    def export_workbook(path, **tables):
        """Write multiple named analysis tables to one Excel workbook."""
        os.makedirs(os.path.dirname(os.path.abspath(path)), exist_ok=True)
        with pd.ExcelWriter(path, engine="openpyxl") as writer:
            for name, frame in tables.items():
                if isinstance(frame, pd.DataFrame):
                    frame.to_excel(writer, sheet_name=name[:31], index=False)
        return path
