"""Portable image paths shared by the two SDXL generation stages."""
from pathlib import Path


def relative_image_path(value, data_root=None):
    path = Path(value)
    if path.is_absolute():
        if not data_root:
            raise ValueError("Absolute metadata image paths require --train_data_dir (DATA_DIR).")
        try:
            path = path.resolve().relative_to(Path(data_root).resolve())
        except ValueError as exc:
            raise ValueError("Metadata image is outside DATA_DIR: {}".format(value)) from exc
    if not path.parts or ".." in path.parts:
        raise ValueError("Expected an image path within DATA_DIR: {}".format(value))
    return path.as_posix()


def image_category(relative_path):
    parts = Path(relative_path).parts
    return parts[0] if len(parts) > 1 else ""
