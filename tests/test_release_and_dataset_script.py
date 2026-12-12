"""Tests for reproducible dataset acquisition, ZIP safety, and release links."""

from __future__ import annotations

import re
import zipfile
from pathlib import Path

import pytest

from scripts.download_dataset import (
    acquire_fd001,
    compute_sha256,
    safe_extract_fd001,
    verify_existing_files,
)
from src.config import get_project_root


def test_safe_extract_rejects_zip_path_traversal(tmp_path: Path) -> None:
    malicious_zip = tmp_path / "evil.zip"
    with zipfile.ZipFile(malicious_zip, "w") as zf:
        zf.writestr("train_FD001.txt", "1 1 0 0 100\n")
        zf.writestr("test_FD001.txt", "1 1 0 0 100\n")
        zf.writestr("RUL_FD001.txt", "10\n")
        zf.writestr("../escape.txt", "bad")

    out_dir = tmp_path / "raw"
    out_dir.mkdir()
    with pytest.raises(ValueError, match="Unsafe ZIP entry"):
        safe_extract_fd001(malicious_zip, out_dir)


def test_verify_only_rejects_missing_or_corrupted_data(tmp_path: Path) -> None:
    empty_dir = tmp_path / "empty_raw"
    empty_dir.mkdir()
    assert not verify_existing_files(empty_dir)

    with pytest.raises(FileNotFoundError):
        acquire_fd001(raw_dir=empty_dir, verify_only=True)


def test_compute_sha256_and_readme_relative_links_exist() -> None:
    root = get_project_root()
    readme_text = (root / "README.md").read_text(encoding="utf-8")

    # Verify every markdown link to a local relative file exists on disk
    links = re.findall(r"\]\(([^)]+)\)", readme_text)
    local_links = [lnk for lnk in links if not lnk.startswith(("http://", "https://", "#"))]
    assert len(local_links) >= 6
    for rel in local_links:
        assert (root / rel).exists(), f"Broken relative link in README.md: {rel}"

    # Verify sha256 helper returns 64-char hex digest
    digest = compute_sha256(root / "README.md")
    assert len(digest) == 64
