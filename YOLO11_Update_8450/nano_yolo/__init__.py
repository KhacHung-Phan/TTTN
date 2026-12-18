"""YOLO11n with selective UIBLite and SCDown changes.

Keep this package beside train.py when loading a custom .pt checkpoint.
"""

__version__ = "1.1.0"


def check_version():
    import ultralytics

    expected = ("8.3.221", "8.4.50")
    if ultralytics.__version__ not in expected:
        raise RuntimeError(
            f"This kit supports Ultralytics {expected}; found "
            f"{ultralytics.__version__}. Check the compatibility notes before changing your environment."
        )
