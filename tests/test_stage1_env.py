"""Stage 1 smoke tests: verify local paths, config, and core imports."""

import os
from pathlib import Path
from src.config import PROJECT_ROOT, settings


def test_storage_paths_inside_project():
    """All storage and cache paths must resolve inside the project root."""
    for path in (
        settings.hf_home,
        settings.duckdb_path,
        settings.qdrant_path,
        settings.uploads_dir,
        settings.sample_data_dir,
        settings.reports_dir,
    ):
        assert Path(path).is_relative_to(PROJECT_ROOT), f"{path} is outside {PROJECT_ROOT}"


def test_directories_created_and_hf_home_pinned():
    """Required directories exist and HF_HOME is pinned locally."""
    assert settings.hf_home.exists()
    assert settings.duckdb_path.parent.exists()
    assert settings.qdrant_path.exists()
    assert settings.uploads_dir.exists()
    assert settings.sample_data_dir.exists()
    assert settings.reports_dir.exists()
    assert os.environ.get("HF_HOME") == str(settings.hf_home)


def test_core_packages_importable():
    """Core Stage 1 dependencies import cleanly."""
    import duckdb  # noqa: F401
    import langgraph  # noqa: F401
    import plotly  # noqa: F401
    import qdrant_client  # noqa: F401
    import streamlit  # noqa: F401
