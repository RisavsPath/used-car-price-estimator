from pathlib import Path


def get_app_root() -> Path:
    """Returns the absolute path to the price_prediction application root directory."""
    return Path(__file__).resolve().parent.parent
