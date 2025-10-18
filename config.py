class Config:
    # UI Parameters
    UI_COLOR = (53, 53, 53)
    MAX_IMAGE_SIZE = (1600, 1200)

    # Cellpose Parameters
    CELLPOSE_DIAMETER = 30
    CELLPOSE_FLOW_THRESHOLD = 0.4
    CELLPOSE_CELLPROB_THRESHOLD = 0.0
    USE_CONTRAST_ENHANCEMENT = True
    CONTRAST_CLIP_LIMIT = 0.03
    MAX_CELLS_PER_FRAME = 500

    # Tracking Parameters
    TRACKING_RANGE = 25  # Pixels
    MAX_FRAME_GAP = 3  # Frames
    MAX_TRACKS = 1000

    # Visualization
    DETECTION_COLOR = (0, 255, 0)  # Green
    TRACKING_COLOR = (0, 255, 255)  # Yellow
    ID_COLOR = (255, 0, 0)  # Blue
    BBOX_COLOR = (0, 0, 255)  # Red

    # Intensity Analysis
    MIN_INTENSITY_THRESHOLD = 0.0
    FLUORESCENCE_CHANNELS = ['GFP', 'TxRed']

    # System
    MAX_CACHE_FRAMES = 100
    PROCESSING_TIMEOUT_MS = 300000  # 5 minutes
    MAX_MEMORY_USAGE_MB = 2000