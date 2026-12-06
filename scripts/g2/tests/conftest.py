import pytest

from openpi.adapters.g2 import config as g2_config


@pytest.fixture(autouse=True)
def _isolate_local_config(monkeypatch, tmp_path):
    """Keep entry-point tests independent of any machine-local scripts/g2/configs/local.yaml."""
    monkeypatch.setattr(g2_config, "LOCAL_CONFIG", tmp_path / "__no_local__.yaml")
    monkeypatch.setenv("G2_LOCAL_CONFIG", "")
