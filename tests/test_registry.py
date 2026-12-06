"""The dataset registry is documentation, not run state.

A machine without the licensed raw files must not relabel REAL sources as SYNTHETIC and
dirty the working tree every time the tests run.
"""

import pytest

from prey_sim.data.registry import DatasetEntry, register


def _entry():
    """Build a minimal provenance entry.

    Inputs:
        None.
    Outputs:
        A DatasetEntry.
    """
    return DatasetEntry("Example", "https://example.invalid", "MIT", "REAL", "test")


def test_register_does_not_write_by_default(tmp_path, monkeypatch):
    """A normal run leaves the tracked registry untouched.

    Inputs:
        tmp_path: Temporary directory.
        monkeypatch: Pytest environment patcher.
    Outputs:
        None.
    """
    monkeypatch.delenv("PREY_WRITE_DATASETS", raising=False)
    target = tmp_path / "DATASETS.md"
    register(_entry(), target)
    assert not target.exists()


@pytest.mark.parametrize("value", ["1", "true", "YES", "on"])
def test_register_writes_when_enabled(tmp_path, monkeypatch, value):
    """The explicit switch refreshes the file.

    Inputs:
        tmp_path: Temporary directory.
        monkeypatch: Pytest environment patcher.
        value: Accepted truthy spelling.
    Outputs:
        None.
    """
    monkeypatch.setenv("PREY_WRITE_DATASETS", value)
    target = tmp_path / "DATASETS.md"
    register(_entry(), target)
    assert target.exists()
    assert "## Example" in target.read_text(encoding="utf-8")
