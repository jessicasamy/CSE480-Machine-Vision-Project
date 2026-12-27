"""Google Colab workspace setup and Google Drive persistence helpers."""

from __future__ import annotations

import os
import shutil
import sys
from pathlib import Path

from src.config import PROJECT_ROOT, load_config


def is_colab() -> bool:
    """Return True when executing inside a Google Colab kernel."""
    return "google.colab" in sys.modules


def ensure_repo_on_path() -> Path:
    """Ensure ``PROJECT_ROOT`` is at the front of ``sys.path`` and return it."""
    root_str = str(PROJECT_ROOT)
    if root_str in sys.path:
        sys.path.remove(root_str)
    sys.path.insert(0, root_str)
    return PROJECT_ROOT


def _resolve_drive_project_dir(drive_project_dir: str | Path | None = None) -> Path:
    if drive_project_dir is not None:
        return Path(drive_project_dir)
    cfg = load_config()
    return Path(cfg["colab"]["drive_project_dir"])


def check_dir_writable(directory: str | Path) -> tuple[bool, str]:
    """Return ``(writable, error_message)`` by writing and deleting a tiny probe file."""
    dir_path = Path(directory)
    if not dir_path.parent.exists():
        return False, f"parent directory does not exist: {dir_path.parent}"
    probe = dir_path / f".write_probe_{os.getpid()}"
    try:
        dir_path.mkdir(parents=True, exist_ok=True)
        probe.write_bytes(b"ok")
        probe.unlink()
        return True, ""
    except OSError as exc:
        return False, f"{type(exc).__name__}: {exc}"


def select_writable_drive_project_dir(
    primary_dir: str | Path,
    fallback_dir: str | Path | None = None,
) -> tuple[Path, str]:
    """Use the configured Drive project folder if writable, else an owned fallback folder.

    A Google Drive folder shared from another account with Viewer permission raises
    ``OSError: [Errno 30] Read-only file system`` even though ``MyDrive`` is writable.
    When ``fallback_dir`` is provided, artifacts are stored there instead of failing.
    """
    primary = Path(primary_dir)
    ok, reason = check_dir_writable(primary)
    if ok:
        print(f"Google Drive artifact folder is writable: {primary}")
        return primary, "primary"
    print(f"[WARN] Google Drive project folder is not writable: {primary} ({reason}).")
    if fallback_dir is None:
        raise PermissionError(f"Google Drive folder is not writable: {primary} ({reason})")
    fallback = Path(fallback_dir)
    fallback_ok, fallback_reason = check_dir_writable(fallback)
    if not fallback_ok:
        raise PermissionError(
            f"Neither Drive folder is writable: {primary} ({reason}); "
            f"{fallback} ({fallback_reason}). Ask the owner for Editor access or remount Drive."
        )
    print(
        "[WARN] The shared project folder is probably shared with you as Viewer. "
        f"Using your own writable Drive folder instead: {fallback}"
    )
    return fallback, "fallback"


def setup_colab_workspace(
    mount_drive: bool = True,
    drive_project_dir: str | Path | None = None,
    symlink_dirs: tuple[str, ...] = (),
) -> dict[str, Path]:
    """Prepare the Google Colab runtime and link/restore persistent Google Drive folders.

    Keeping ``data/raw`` and ``data/cache`` on Colab's fast local NVMe SSD (instead of
    symlinking onto Drive FUSE) avoids slow 15,000-file extraction bottlenecks. Completed
    ``data/cache/*.npy`` files are restored from Drive automatically once
    ``cache_manifest.json`` exists.
    """
    repo_root = ensure_repo_on_path()
    paths: dict[str, Path] = {"repo_root": repo_root}

    # Unlink any legacy data symlink so raw/cached datasets use fast local NVMe SSD
    legacy_data_link = repo_root / "data"
    if "data" not in symlink_dirs and legacy_data_link.is_symlink():
        legacy_data_link.unlink()
        print(f"Removed legacy symlink {legacy_data_link} to use fast local SSD.")

    # Ensure standard repository folders exist locally
    for rel in ("splits", "features", "results/tables", "results/figures", "report", "data/raw", "data/cache", "checkpoints"):
        p = repo_root / rel
        p.mkdir(parents=True, exist_ok=True)
        paths[rel.replace("/", "_")] = p

    if is_colab() and mount_drive:
        from google.colab import drive  # type: ignore[import-not-found]

        cfg = load_config()
        mount_point = cfg["colab"].get("drive_mount_point", "/content/drive")
        drive.mount(mount_point, force_remount=False)

        drive_root = _resolve_drive_project_dir(drive_project_dir)
        paths["drive_root"] = drive_root

        for rel in (
            "data/cache",
            "splits",
            "features",
            "results/tables",
            "results/figures",
            "checkpoints",
        ):
            try:
                (drive_root / rel).mkdir(parents=True, exist_ok=True)
            except OSError as exc:
                print(f"[WARN] Could not create Drive folder {drive_root / rel}: {exc}")

        for name in symlink_dirs:
            target = drive_root / name
            try:
                target.mkdir(parents=True, exist_ok=True)
            except OSError as exc:
                print(f"[WARN] Could not create Drive folder {target}: {exc}")
            link_path = repo_root / name
            if not link_path.exists() and not link_path.is_symlink():
                link_path.symlink_to(target, target_is_directory=True)
                print(f"Linked {link_path} -> {target}")
            elif link_path.is_symlink():
                print(f"Symlink already exists: {link_path} -> {link_path.resolve()}")
            else:
                print(f"Directory already exists locally (not symlinked): {link_path}")
            paths[f"link_{name}"] = link_path

        # Restore previously generated artifacts (and completed cache) from Drive
        restore_artifacts_from_drive(drive_project_dir=drive_root)

    return paths


def restore_artifacts_from_drive(
    drive_project_dir: str | Path | None = None,
    folders: tuple[str, ...] = ("splits", "features", "results"),
) -> list[Path]:
    """Copy persisted artifacts from Google Drive into the local repo when missing locally."""
    if not is_colab():
        return []

    drive_root = _resolve_drive_project_dir(drive_project_dir)
    if not drive_root.exists():
        return []

    folders_to_restore = list(folders)
    if (drive_root / "data" / "cache" / "cache_manifest.json").is_file():
        folders_to_restore.append("data/cache")

    restored: list[Path] = []
    for rel in folders_to_restore:
        src_dir = drive_root / rel
        if not src_dir.exists():
            continue
        dst_dir = PROJECT_ROOT / rel
        for src_file in src_dir.rglob("*"):
            if not src_file.is_file() or src_file.name == ".gitkeep":
                continue
            rel_sub = src_file.relative_to(src_dir)
            dst_file = dst_dir / rel_sub
            if not dst_file.exists():
                dst_file.parent.mkdir(parents=True, exist_ok=True)
                shutil.copy2(src_file, dst_file)
                restored.append(dst_file)

    if restored:
        print(f"Restored {len(restored)} artifact file(s) from Google Drive ({drive_root}).")
    return restored


def _copy_file_plain(src: Path, dst: Path) -> None:
    """Copy file bytes only (Google Drive FUSE rejects ``chmod``/``utime`` metadata calls)."""
    dst.parent.mkdir(parents=True, exist_ok=True)
    if dst.exists():
        try:
            dst.unlink()
        except OSError:
            pass
    shutil.copyfile(src, dst)


def sync_artifacts_to_drive(
    drive_project_dir: str | Path | None = None,
    folders: tuple[str, ...] = ("splits", "features", "results"),
) -> list[Path]:
    """Copy lightweight project artifacts (splits, features, results) to Google Drive.

    Files are copied byte-for-byte without metadata updates and per-file errors are
    reported without aborting the whole sync (a Drive mount can become read-only
    when its auth expires or the account quota is full; re-mount with
    ``drive.mount('/content/drive', force_remount=True)`` and call again).
    """
    if not is_colab():
        print("Not running in Google Colab; skipping Drive sync.")
        return []

    drive_root = _resolve_drive_project_dir(drive_project_dir)
    if not drive_root.parent.exists():
        raise RuntimeError(
            f"Google Drive path {drive_root.parent} is not mounted. "
            "Call setup_colab_workspace(mount_drive=True) first."
        )

    synced: list[Path] = []
    failures: list[tuple[Path, str]] = []
    for rel in folders:
        src_dir = PROJECT_ROOT / rel
        if not src_dir.exists():
            continue
        dst_dir = drive_root / rel
        n_copied = 0
        try:
            dst_dir.mkdir(parents=True, exist_ok=True)
        except OSError as exc:
            failures.append((dst_dir, str(exc)))
            print(f"[WARN] Could not create {dst_dir} on Google Drive: {exc}")
            continue
        for src_file in sorted(src_dir.rglob("*")):
            if not src_file.is_file() or src_file.name == ".gitkeep":
                continue
            dst_file = dst_dir / src_file.relative_to(src_dir)
            try:
                _copy_file_plain(src_file, dst_file)
                n_copied += 1
            except OSError as exc:
                failures.append((dst_file, str(exc)))
        synced.append(dst_dir)
        print(f"Synced {src_dir} -> {dst_dir} ({n_copied} files)")
    if failures:
        print(
            f"[WARN] {len(failures)} file(s) could not be synced to Google Drive. "
            f"First failure: {failures[0][0]} -> {failures[0][1]}"
        )
        print(
            "       The Drive mount may be read-only (expired auth or full quota). "
            "Re-run: from google.colab import drive; drive.mount('/content/drive', force_remount=True), then sync again."
        )
    return synced
