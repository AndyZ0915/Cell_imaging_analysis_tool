# Cell Imaging Analysis Tool

A desktop microscopy analysis tool that turns cell images and videos into quantitative, trackable data.

The normal workflow is intentionally data-driven. Open a recording, let the application inspect representative frames, review the automatic calibration, and then run the analysis. You do not have to start by guessing a Cellpose diameter, tracking radius, or interaction threshold.

## What the tool does

The application connects several stages that are often handled as separate scripts:

```text
Image / Video
     |
     v
Automatic calibration
     |
     v
Cellpose segmentation
     |
     v
Cell measurements
     |
     v
Cell tracking
     |
     +-------------------+-------------------+
     |                   |                   |
     v                   v                   v
Relative movement   Nearest neighbor    Spatial proximity
     |                   |                   |
     +-------------------+-------------------+
                         |
                         v
                    CSV / Excel
```

The main idea is that segmentation is only the beginning. Once cells can be found consistently, the interesting measurements come from how those cells move, change, and relate to one another over time.

## Automatic calibration

When a recording is opened, the software samples a small number of frames across the recording and estimates:

- Which image channel contains the most useful structure
- Whether adaptive contrast enhancement is helpful
- Approximate cell diameter
- Cellpose flow and cell-probability starting points
- Expected movement between frames
- Tracking range and allowed frame gaps
- A spatial interaction distance based on cell scale
- Basic image quality and shape information

The calibration is deliberately lightweight. It does not run a complete segmentation pass before the real analysis, and it does not store all sampled frames.

See [Automatic Calibration](docs/AUTO_TUNING.md) for the reasoning behind these choices.

## GPU support

The Compute panel provides Automatic, GPU, and CPU modes.

**Automatic** uses CUDA when the installed PyTorch build can see a compatible GPU. **GPU** requests CUDA explicitly. **CPU** avoids CUDA and runs Cellpose on the processor.

The GPU choice affects Cellpose segmentation. The calibration stage is kept lightweight and can run without GPU acceleration.

## Why the implementation is structured this way

### The whole video is not loaded into RAM

Microscopy recordings can become large very quickly. The viewer reads frames on demand and keeps a small cache. Full analysis reads the recording sequentially so memory use does not grow with video length.

### Cellpose is loaded once

Model initialization is expensive. The worker loads Cellpose once and reuses the model for the analysis rather than rebuilding it for every frame.

### Measurements are kept compact

The full segmentation mask is useful while a frame is being processed, but later stages mainly need compact information such as centroid, area, contour, intensity, and shape. The detector extracts those measurements immediately.

### Analysis happens in one streaming pass

The analysis does not first decode the recording to find Cellpose frames and then open it again for tracking. Each frame is decoded once. Cellpose provides scheduled anchor detections, while optical flow fills the trajectory between anchors. If tracking quality drops, the software forces an early Cellpose correction.

The current frame and recent track paths are also streamed to the viewer while the scan is running, so the application behaves like a live analysis instead of waiting for the whole recording to finish.

See [Live Tracking](docs/LIVE_TRACKING.md) and [Performance](docs/PERFORMANCE.md) for the design details.

### Spatial searches use a KD-tree

Nearest-neighbor and proximity calculations can become expensive when many cells are present. `scipy.spatial.cKDTree` makes these searches much more efficient than checking every possible pair manually.

## Relative-location analysis

This is the main spatial analysis feature.

Every track gets a local origin at its first observed position. If a cell begins at `(x0, y0)` and later appears at `(x, y)`, the analysis calculates:

```text
Relative_X = x - x0
Relative_Y = y - y0
Relative_Distance = sqrt(Relative_X^2 + Relative_Y^2)
```

This gives each cell its own coordinate frame. A cell that starts in the upper left and another that starts in the lower right can therefore be compared by their movement rather than by their absolute location in the microscope image.

The same analysis also records step distance, speed, normalized image coordinates, and nearest-neighbor distance.

## Tracking

Cellpose labels are local to individual frames, so a label such as Cell 12 does not automatically mean the same biological cell in the next frame.

The tracker creates persistent `Track_ID` values. It uses one-to-one assignment with the Hungarian algorithm so multiple tracks do not independently claim the same detection.

The automatic calibration estimates a reasonable tracking range from the observed cell scale and rough frame-to-frame motion. A small frame gap can also be tolerated when a cell briefly disappears from the segmentation result.

## Spatial interactions

Interaction analysis currently means spatial proximity. If two detected cells are within the configured distance, the pair is exported as an interaction candidate.

That is intentionally not described as proof of biological interaction. Whether two cells are actually interacting depends on the experiment and should be interpreted with the appropriate biological context.

## Measurements

The analysis includes:

- Cell centroid
- Area
- Bounding box
- Aspect ratio
- Mean, minimum, maximum, and standard-deviation intensity
- Persistent track ID
- Relative X and Y
- Relative displacement
- Frame-to-frame step distance
- Pixels per frame
- Pixels per second
- Normalized X and Y
- Nearest-neighbor distance
- Spatial proximity candidates

## Performance choices

The application is built to be practical on long recordings. Cellpose is the expensive operation, so the software does not automatically run it on every frame. Instead, calibration chooses anchor frames, Cellpose processes those anchors in small batches, and optical flow fills the frames between them. If flow quality becomes poor, Cellpose is triggered early for a correction.

The normal pipeline uses a bounded-memory two-pass design. The first pass finds and segments anchor frames. The second pass reads the video sequentially and builds continuous tracks. This is faster and more memory-safe than keeping the whole video or all anchor images in RAM.

- Lazy frame loading for the viewer
- Sequential video decoding
- One persistent Cellpose model
- Small Cellpose batches on GPU
- Automatic anchor spacing based on motion per video frame
- Adaptive re-segmentation when optical flow becomes unreliable
- Background processing so the GUI remains responsive
- Cancellation support
- Compact per-cell measurements
- KD-tree spatial queries
- No retained contours for optical-flow-only frames
- Maximum Accuracy mode for frame-by-frame Cellpose segmentation when required

See [Performance and Accuracy](docs/PERFORMANCE.md) for the reasoning behind these choices.

## Documentation

- [User Guide](docs/USER_GUIDE.md)
- [Automatic Calibration](docs/AUTO_TUNING.md)
- [Architecture](docs/ARCHITECTURE.md)
- [Analysis Reference](docs/ANALYSIS_REFERENCE.md)
- [Developer Guide](docs/DEVELOPER_GUIDE.md)
- [Windows Setup](docs/WINDOWS_SETUP.md)

## Installation

Create a virtual environment:

```bash
python -m venv .venv
```

Windows:

```bash
.venv\Scripts\activate
```

Install dependencies:

```bash
python -m pip install -r requirements.txt
```

Run the application:

```bash
python run.py
```

Cellpose may download model weights the first time a model is used.

## Output

Excel export contains separate sheets for:

- `detections`
- `tracking`
- `relative_location`
- `interactions`

CSV export uses the relative-location table as the primary per-track spatial output.

## Scientific note

This is an analysis tool, not a replacement for experimental validation. Segmentation quality directly affects tracking quality, and tracking quality directly affects movement and interaction measurements.

Before using results for a serious experiment, inspect representative frames and tracks, confirm the automatic calibration makes sense, and keep the final settings with the experiment record.

## Technology

- Python
- PyQt5
- Cellpose
- PyTorch
- OpenCV
- NumPy
- SciPy
- pandas
- scikit-image
- Matplotlib
- openpyxl

### Performance and accuracy modes

The default Balanced analysis does not run Cellpose on every frame. Automatic
calibration estimates a sensible anchor interval from observed cell size and
motion. Cellpose provides periodic high-confidence detections, while optical
flow tracks the cells between those anchors.

Use Fast for long recordings, Balanced for normal work, and Maximum Accuracy
when direct frame-by-frame Cellpose segmentation is required. The exported data
marks propagated positions as `optical_flow` so the optimization remains visible
and reviewable.

## Biological event handling

The tracker does not assume that a missing detection means a dead cell. It supports temporary disappearance and reappearance, conservative division detection, border-based likely-exit classification, and a possible-death flag when both recent intensity and area decrease support that interpretation. See `docs/BIOLOGICAL_EVENTS_AND_INTENSITY.md` for the reasoning and measurement definitions.

## Population and fluorescence analysis

The analysis now includes a population-level view in addition to individual trajectories. The Dashboard reports observed and active cells, new appearances, detected daughter cells, divisions, reappearances, likely exits, possible deaths, and cell proximity events.

Each persistent cell receives a `Track_ID`, while the original per-frame segmentation label remains as `Cell_ID`. This distinction is important because Cellpose labels are not persistent identities.

For fluorescence images, segmentation preprocessing is kept separate from measurement. The application measures the original acquisition values inside each cell mask, applies a local background correction, and records mean and integrated intensity. RGB recordings also receive per-channel measurements and within-cell Pearson channel correlations when enough pixel variation is available.

See `docs/POPULATION_AND_FLUORESCENCE.md` and `docs/WORKFLOW_REFERENCE.md` for the reasoning behind these measurements and the terminology used in the exported data.


## Physical calibration and statistics

The application now preserves source-image measurements and adds physical units when the acquisition provides or the user supplies pixel size and frame timing. OME-TIFF metadata is read when available. Statistics include population trends, mean-squared displacement, speed distributions, fate summaries, trajectory plots, and fluorescence-versus-morphology views. Physical units are never guessed: if calibration is unavailable, pixel-based values remain explicit.

## Author

**Andy Zhu**

This project was designed and developed as an independent software project, including the analysis pipeline, persistent cell tracking workflow, live visualization, biological event handling, fluorescence analysis, physical calibration, and performance architecture.

## License

Copyright © 2026 Andy Zhu. All rights reserved.

This repository is provided for portfolio and evaluation purposes. The original source code and project documentation may not be redistributed, repackaged, or presented as another person's work without permission. Third-party dependencies remain subject to their respective licenses.
