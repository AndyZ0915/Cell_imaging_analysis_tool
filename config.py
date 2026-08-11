"""Application defaults. Most values are replaced by automatic calibration."""

class Config:
    """Central configuration values used by detection, tracking, visualization, calibration, and performance controls."""
    CELLPOSE_MODEL = "cyto2"
    CELLPOSE_DIAMETER = 30
    CELLPOSE_FLOW_THRESHOLD = 0.4
    CELLPOSE_CELLPROB_THRESHOLD = 0.0
    USE_CONTRAST_ENHANCEMENT = True
    CONTRAST_CLIP_LIMIT = 0.03
    MAX_CELLS_PER_FRAME = 500
    # Artifact filtering is intentionally conservative. Border-touching and
    # elongated objects are flagged rather than automatically discarded.
    MAX_MASK_AREA_FRACTION = 0.20
    HARD_REJECT_MASK_AREA_FRACTION = 0.35
    MAX_MASK_ASPECT_RATIO = 14.0
    HARD_REJECT_MASK_ASPECT_RATIO = 22.0
    MIN_MASK_EXTENT = 0.04
    MIN_MASK_AREA_FOR_ARTIFACT = 1500

    # Tracking distances are measured in source-image pixels. Auto-tuning
    # normally replaces these defaults using the estimated cell scale.
    TRACKING_RANGE = 35.0
    MAX_FRAME_GAP = 2  # Maximum consecutive frames that may be bridged by flow.
    REAPPEARANCE_GAP = 15  # Frames a lost identity remains eligible for reattachment.
    MAX_TRACKS = 5000  # Safety cap to prevent pathological detections from exhausting memory.
    INTERACTION_DISTANCE = 50.0  # Pixel distance used for frame-level proximity events.

    # Acquisition calibration. A value of None means physical scale is unknown,
    # so the application keeps measurements in source-image pixels.
    PIXEL_SIZE_X_UM = None  # Micrometres per source-image pixel along X.
    PIXEL_SIZE_Y_UM = None  # Micrometres per source-image pixel along Y.
    FRAME_INTERVAL_SECONDS = None  # Seconds between frames; FPS is used when absent.

    MAX_CACHE_FRAMES = 8
    CALIBRATION_SAMPLE_FRAMES = 6
    CALIBRATION_MAX_SIDE = 960
    FLOW_MAX_SIDE = 1280
    CELLPOSE_BATCH_SIZE_GPU = 4
    CELLPOSE_BATCH_SIZE_CPU = 1
    UI_REFRESH_HZ = 8
    FLOW_MIN_VALID_FRACTION = 0.75
    FLOW_MAX_ERROR = 20.0
    MAX_ANCHOR_INTERVAL = 20
    DETECTION_COLOR = (0, 255, 0)
    TRACKING_COLOR = (0, 255, 255)
    TRACKED_CELL_COLOR = (0, 200, 255)  # Current cell outline when its position is flow-tracked between anchors.
    ID_COLOR = (255, 0, 0)
    BBOX_COLOR = (0, 0, 255)
    INTERACTION_COLOR = (255, 0, 255)
