"""Shared calibration settings."""
PATTERN = (9, 6)          # inner corners (cols, rows)
SQUARE_MM = 23.75        # measured by user (print scaled ~95%; nominal 25)
LEFT_CAM, RIGHT_CAM = 1, 0   # with the 180 deg flip (matches the saved calibration; verified again after the remount)
IMG_SIZE = (1640, 1232)
DATA_DIR = "captures/calib"  # relative to ~/navigation
