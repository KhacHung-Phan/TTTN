"""YOLO11n with selective UIBLite and SCDown changes.

Keep this package beside train.py when loading a custom .pt checkpoint.
"""

__version__ = "1.0.0"


def check_version():
    import ultralytics

    expected = "8.3.221"
    if ultralytics.__version__ != expected:
        raise RuntimeError(
            f"This kit was tested with ultralytics=={expected}; found "
            f"{ultralytics.__version__}. Install requirements_train.txt first."
        )
