import pytest


@pytest.fixture(autouse=True)
def _no_running_model_cache(tmp_path, monkeypatch):
    """Tests must not pick up a model cache the user has running (and have their own one)."""
    monkeypatch.setenv('MLGIDDETECT_CACHE_DIR', str(tmp_path / 'model_cache'))
