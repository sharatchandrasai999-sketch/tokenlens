"""FastAPI backend (Phase 5 is the full API + dashboard; Phase 1 ships
the app factory and /health).
"""

from .main import app, create_app

__all__ = ["app", "create_app"]
