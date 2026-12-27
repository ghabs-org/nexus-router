import os
import shutil
from pathlib import Path

_REPO_ROOT = Path(__file__).resolve().parent.parent
os.environ.setdefault("NEXUS_ROUTER_STATE_ROOT", str(_REPO_ROOT / ".test-state"))

import pytest

from src import correction_memory


@pytest.fixture(autouse=True, scope="session")
def _ensure_test_state_registry():
    """Keep tests isolated from ~/.local/state/nexus-router even when run standalone."""
    state_root = _REPO_ROOT / ".test-state"
    generated_root = state_root / "generated"
    generated_root.mkdir(parents=True, exist_ok=True)
    target = generated_root / "models.json"
    src_catalog = _REPO_ROOT / "catalog" / "raw" / "openclaw-models.json"
    committed_registry = _REPO_ROOT / "generated" / "models.json"
    if not src_catalog.exists() and not target.exists() and committed_registry.exists():
        shutil.copyfile(committed_registry, target)


@pytest.fixture(autouse=True)
def _correction_memory_off(monkeypatch):
    """Some route tests use the default database path: never let them read real feedback.

    Tests of the correction memory turn it back on against their own database.
    """
    monkeypatch.setenv("NEXUS_ROUTER_CORRECTION_MEMORY", "off")
    correction_memory.invalidate()
    yield
    correction_memory.invalidate()
