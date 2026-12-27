"""Unit tests for Google Drive workspace helpers used by the Milestone 2 notebook."""

from __future__ import annotations

from pathlib import Path

import pytest

import src.colab_utils as cu


def test_check_dir_writable_true_and_false(tmp_path: Path) -> None:
    target = tmp_path / "nested" / "folder"
    target.parent.mkdir(parents=True)
    ok, message = cu.check_dir_writable(target)
    assert ok is True
    assert message == ""
    assert target.is_dir()

    ok_missing, message_missing = cu.check_dir_writable(tmp_path / "no_parent" / "child")
    assert ok_missing is False
    assert "parent directory does not exist" in message_missing


def test_select_writable_drive_project_dir_prefers_primary(tmp_path: Path) -> None:
    primary = tmp_path / "primary"
    fallback = tmp_path / "fallback"
    chosen, kind = cu.select_writable_drive_project_dir(primary, fallback)
    assert chosen == primary
    assert kind == "primary"
    assert not fallback.exists()


def test_select_writable_drive_project_dir_falls_back_when_primary_readonly(
    monkeypatch: pytest.MonkeyPatch, tmp_path: Path
) -> None:
    primary = tmp_path / "primary"
    fallback = tmp_path / "fallback"
    real_check = cu.check_dir_writable

    def fake_check(path: str | Path) -> tuple[bool, str]:
        if Path(path) == primary:
            return False, "OSError: [Errno 30] Read-only file system"
        return real_check(path)

    monkeypatch.setattr(cu, "check_dir_writable", fake_check)
    chosen, kind = cu.select_writable_drive_project_dir(primary, fallback)
    assert chosen == fallback
    assert kind == "fallback"
    assert fallback.is_dir()


def test_select_writable_drive_project_dir_raises_when_both_readonly(
    monkeypatch: pytest.MonkeyPatch, tmp_path: Path
) -> None:
    monkeypatch.setattr(cu, "check_dir_writable", lambda path: (False, "read-only"))
    with pytest.raises(PermissionError):
        cu.select_writable_drive_project_dir(tmp_path / "p", tmp_path / "f")


def test_sync_artifacts_continues_after_readonly_errors(
    monkeypatch: pytest.MonkeyPatch, tmp_path: Path
) -> None:
    repo = tmp_path / "repo"
    table_dir = repo / "results" / "tables"
    table_dir.mkdir(parents=True)
    (table_dir / "a.csv").write_text("a,b\n1,2\n", encoding="utf-8")
    drive = tmp_path / "drive" / "project"
    drive.mkdir(parents=True)

    def fail_copy(src: Path, dst: Path) -> None:
        raise OSError(30, "Read-only file system")

    monkeypatch.setattr(cu, "is_colab", lambda: True)
    monkeypatch.setattr(cu, "PROJECT_ROOT", repo)
    monkeypatch.setattr(cu, "_copy_file_plain", fail_copy)

    synced = cu.sync_artifacts_to_drive(drive_project_dir=drive, folders=("results",))
    assert synced == [drive / "results"]


def test_sync_artifacts_copies_files(monkeypatch: pytest.MonkeyPatch, tmp_path: Path) -> None:
    repo = tmp_path / "repo"
    table_dir = repo / "results" / "tables"
    table_dir.mkdir(parents=True)
    (table_dir / "a.csv").write_text("a,b\n1,2\n", encoding="utf-8")
    drive = tmp_path / "drive" / "project"
    drive.mkdir(parents=True)

    monkeypatch.setattr(cu, "is_colab", lambda: True)
    monkeypatch.setattr(cu, "PROJECT_ROOT", repo)

    synced = cu.sync_artifacts_to_drive(drive_project_dir=drive, folders=("results",))
    assert synced == [drive / "results"]
    assert (drive / "results" / "tables" / "a.csv").read_text(encoding="utf-8") == "a,b\n1,2\n"
