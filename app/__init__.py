"""Early-stopping service."""

__all__ = ["EarlyStopStore", "Settings", "create_app"]


def __getattr__(name: str):
    if name == "create_app":
        from .main import create_app

        return create_app
    if name == "Settings":
        from .config import Settings

        return Settings
    if name == "EarlyStopStore":
        from .store import EarlyStopStore

        return EarlyStopStore
    raise AttributeError(name)
