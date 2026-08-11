"""Acquisition metadata and physical calibration helpers.

The analysis pipeline should never guess a biological scale. When metadata is
available, this module extracts it; otherwise the UI lets the user provide it.
Pixel measurements remain available even when no physical calibration exists.
"""
import os
import re
import xml.etree.ElementTree as ET

def _parse_float(value):
    try:
        return float(value)
    except (TypeError, ValueError):
        return None

def read_metadata(path):
    """Return best-effort spatial, temporal, channel, and dimension metadata."""
    result = {
        "path": path, "pixel_size_x_um": None, "pixel_size_y_um": None,
        "frame_interval_seconds": None, "channel_names": [], "frames": None,
        "width": None, "height": None, "z_slices": None, "source": "none",
    }
    ext = os.path.splitext(path)[1].lower()
    if ext not in (".tif", ".tiff"):
        return result
    try:
        import tifffile
        with tifffile.TiffFile(path) as tif:
            series = tif.series[0]
            shape = tuple(series.shape)
            axes = getattr(series, "axes", "")
            if axes:
                amap = {a: shape[i] for i, a in enumerate(axes)}
                result["frames"] = int(amap.get("T", amap.get("I", 1)))
                result["width"] = int(amap.get("X", shape[-1]))
                result["height"] = int(amap.get("Y", shape[-2]))
                result["z_slices"] = int(amap.get("Z", 1))
            else:
                result["frames"] = len(series.pages)
                result["height"], result["width"] = shape[-2], shape[-1]
            xml = tif.ome_metadata
            if xml:
                root = ET.fromstring(xml)
                pixels = next((e for e in root.iter() if e.tag.endswith("Pixels")), None)
                if pixels is not None:
                    result["pixel_size_x_um"] = _parse_float(pixels.attrib.get("PhysicalSizeX"))
                    result["pixel_size_y_um"] = _parse_float(pixels.attrib.get("PhysicalSizeY"))
                    result["frame_interval_seconds"] = _parse_float(pixels.attrib.get("TimeIncrement"))
                    names = []
                    for channel in root.iter():
                        if channel.tag.endswith("Channel") and channel.attrib.get("Name"):
                            names.append(channel.attrib["Name"])
                    result["channel_names"] = names
                    result["source"] = "OME-TIFF metadata"
            if result["source"] == "none":
                result["source"] = "TIFF"
    except Exception as exc:
        result["warning"] = str(exc)
    return result


def effective_frame_interval(fps, metadata_interval=None, manual_interval=None):
    """Choose manual interval first, then metadata, then the video's FPS."""
    for value in (manual_interval, metadata_interval):
        if value is not None and float(value) > 0:
            return float(value)
    return 1.0 / max(float(fps or 1.0), 1e-9)


class TiffSequenceReader:
    """Small sequential reader exposing multipage TIFF/OME-TIFF like OpenCV."""
    def __init__(self, path):
        import tifffile
        self.tiff = tifffile.TiffFile(path)
        self.pages = self.tiff.series[0].pages
        self.index = 0
    def get(self, prop):
        import cv2
        if prop == cv2.CAP_PROP_FRAME_COUNT: return len(self.pages)
        if prop == cv2.CAP_PROP_FRAME_WIDTH: return self.pages[0].shape[-1]
        if prop == cv2.CAP_PROP_FRAME_HEIGHT: return self.pages[0].shape[-2]
        return 0.0
    def read(self):
        if self.index >= len(self.pages): return False, None
        frame=self.pages[self.index].asarray(); self.index += 1
        return True, frame
    def set(self, prop, value):
        import cv2
        if prop == cv2.CAP_PROP_POS_FRAMES: self.index=max(0,min(int(value),len(self.pages)))
    def release(self): self.tiff.close()
