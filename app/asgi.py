"""ASGI entry point used by the container (``uvicorn app.asgi:app``)."""

from .main import create_app

app = create_app()
