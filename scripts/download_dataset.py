"""Reproducible downloader and integrity verifier for NASA C-MAPSS FD001."""

from __future__ import annotations

import argparse
import hashlib
import shutil
import socket
import sys
import zipfile
from pathlib import Path

import requests
import urllib3.util.connection as urllib3_cn
from requests.adapters import HTTPAdapter
from urllib3.util.retry import Retry

PROJECT_ROOT = Path(__file__).resolve().parent.parent
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from src.data_loader import load_fd001_datasets

OFFICIAL_LANDING_URL = "https://data.nasa.gov/dataset/cmapss-jet-engine-simulated-data"
OFFICIAL_ZIP_URL = "https://data.nasa.gov/docs/legacy/CMAPSSData.zip"
ARCHIVE_NAME = "CMAPSSData.zip"
ARCHIVE_SHA256 = "74bef434a34db25c7bf72e668ea4cd52afe5f2cf8e44367c55a82bfd91a5a34f"

REQUIRED_FILES_SHA256: dict[str, str] = {
    "train_FD001.txt": "963b5e22825b34d8b21c69e1aeb4af3e647050eb672ee8834ba4b5d91d2de0f8",
    "test_FD001.txt": "3cda7109ce17bafb5443f2ac926cfcf88154b941b8c4cf95eb55d1ddd6f52851",
    "RUL_FD001.txt": "a19c8ec94931949d0485bdc35118206e9c81c4547b422efb9cf86f4ceddbceca",
}
OPTIONAL_EXTRACT_FILES = ("readme.txt",)


def compute_sha256(path: Path) -> str:
    """Return lowercase SHA-256 hex digest of a file."""
    digest = hashlib.sha256()
    with path.open("rb") as fh:
        for chunk in iter(lambda: fh.read(65536), b""):
            digest.update(chunk)
    return digest.hexdigest()


def verify_existing_files(raw_dir: Path) -> bool:
    """Return True if all three FD001 files exist and match official SHA-256 checksums."""
    for fname, expected_sha in REQUIRED_FILES_SHA256.items():
        fpath = raw_dir / fname
        if not fpath.is_file():
            return False
        if compute_sha256(fpath) != expected_sha:
            return False
    return True


def safe_extract_fd001(zip_path: Path, raw_dir: Path) -> list[Path]:
    """Safely extract only required FD001 files and readme.txt from CMAPSSData.zip."""
    targets = set(REQUIRED_FILES_SHA256.keys()).union(OPTIONAL_EXTRACT_FILES)
    extracted: list[Path] = []
    dest_root = raw_dir.resolve()

    with zipfile.ZipFile(zip_path, "r") as zf:
        members = zf.namelist()
        for needed in REQUIRED_FILES_SHA256:
            if needed not in members:
                raise ValueError(f"Archive {zip_path.name} missing required entry: {needed}")

        for member in members:
            member_path = Path(member)
            if member_path.is_absolute() or ".." in member_path.parts:
                raise ValueError(f"Unsafe ZIP entry path rejected: {member}")
            if member not in targets:
                continue

            out_path = (dest_root / member_path.name).resolve()
            out_path.relative_to(dest_root)
            with zf.open(member, "r") as src_fh, out_path.open("wb") as dst_fh:
                shutil.copyfileobj(src_fh, dst_fh)
            extracted.append(out_path)

    return extracted


def _stream_to_file(url: str, dest_zip: Path, timeout_sec: int) -> None:
    tmp_zip = dest_zip.with_suffix(".zip.part")
    headers = {"User-Agent": "EngineSense-Dataset-Verifier/1.0"}
    retry = Retry(
        total=4,
        connect=4,
        read=3,
        backoff_factor=1.0,
        status_forcelist=[429, 500, 502, 503, 504],
    )
    session = requests.Session()
    session.mount("https://", HTTPAdapter(max_retries=retry))
    session.mount("http://", HTTPAdapter(max_retries=retry))
    try:
        with session.get(
            url, stream=True, timeout=(15, max(timeout_sec, 120)), headers=headers
        ) as resp:
            resp.raise_for_status()
            with tmp_zip.open("wb") as fh:
                for chunk in resp.iter_content(chunk_size=65536):
                    if chunk:
                        fh.write(chunk)
        tmp_zip.replace(dest_zip)
    except Exception:
        if tmp_zip.exists():
            tmp_zip.unlink()
        raise
    finally:
        session.close()


def download_archive(url: str, dest_zip: Path, timeout_sec: int = 30) -> None:
    """Download CMAPSSData.zip with streaming, IPv4 fallback on timeout, and HTTP checks."""
    dest_zip.parent.mkdir(parents=True, exist_ok=True)
    try:
        _stream_to_file(url, dest_zip, timeout_sec=timeout_sec)
    except (requests.exceptions.ConnectTimeout, requests.exceptions.ConnectionError):
        # Some networks hang on IPv6 routes to data.nasa.gov; retry over IPv4 explicitly.
        orig_gai_family = urllib3_cn.allowed_gai_family
        try:
            urllib3_cn.allowed_gai_family = lambda: socket.AF_INET
            _stream_to_file(url, dest_zip, timeout_sec=timeout_sec)
        finally:
            urllib3_cn.allowed_gai_family = orig_gai_family


def print_manual_fallback(raw_dir: Path) -> None:
    """Print clear manual download instructions without generating synthetic data."""
    print(
        "\nManual Download Fallback:\n"
        f"  1. Visit: {OFFICIAL_LANDING_URL}\n"
        f"  2. Download CMAPSSData.zip ({OFFICIAL_ZIP_URL})\n"
        f"  3. Extract train_FD001.txt, test_FD001.txt, and RUL_FD001.txt into: {raw_dir}\n"
        "  4. Re-run: python scripts/download_dataset.py --verify-only\n",
        file=sys.stderr,
    )


def acquire_fd001(
    raw_dir: Path | None = None,
    url: str = OFFICIAL_ZIP_URL,
    verify_only: bool = False,
    force: bool = False,
    timeout_sec: int = 20,
) -> Path:
    """Ensure valid NASA C-MAPSS FD001 files exist in raw_dir and pass schema validation."""
    target_dir = (raw_dir or (PROJECT_ROOT / "data" / "raw")).resolve()
    target_dir.mkdir(parents=True, exist_ok=True)

    if not force and verify_existing_files(target_dir):
        train_df, test_df, rul_df = load_fd001_datasets(raw_dir=target_dir, validate=True)
        print(
            f"[OK] Verified existing FD001 files in {target_dir} "
            f"(train={train_df.shape}, test={test_df.shape}, rul={rul_df.shape})."
        )
        return target_dir

    if verify_only:
        raise FileNotFoundError(
            f"Valid FD001 files with matching SHA-256 checksums not found in {target_dir}."
        )

    zip_path = target_dir / ARCHIVE_NAME
    if force or not (zip_path.is_file() and compute_sha256(zip_path) == ARCHIVE_SHA256):
        print(f"Downloading official NASA C-MAPSS archive from {url} ...")
        download_archive(url=url, dest_zip=zip_path, timeout_sec=timeout_sec)

    actual_zip_sha = compute_sha256(zip_path)
    if actual_zip_sha != ARCHIVE_SHA256:
        raise ValueError(
            f"Archive SHA-256 mismatch: expected {ARCHIVE_SHA256}, got {actual_zip_sha}."
        )

    safe_extract_fd001(zip_path=zip_path, raw_dir=target_dir)

    for fname, expected_sha in REQUIRED_FILES_SHA256.items():
        fpath = target_dir / fname
        actual_sha = compute_sha256(fpath)
        if actual_sha != expected_sha:
            raise ValueError(
                f"Checksum mismatch for {fname}: expected {expected_sha}, got {actual_sha}."
            )

    train_df, test_df, rul_df = load_fd001_datasets(raw_dir=target_dir, validate=True)
    print(
        f"[OK] Downloaded, checksum-verified, and schema-validated FD001 in {target_dir} "
        f"(train={train_df.shape}, test={test_df.shape}, rul={rul_df.shape})."
    )
    return target_dir


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(
        description="Download and validate official NASA C-MAPSS FD001 dataset."
    )
    parser.add_argument(
        "--raw-dir",
        type=Path,
        default=PROJECT_ROOT / "data" / "raw",
        help="Target directory for FD001 text files (default: data/raw).",
    )
    parser.add_argument(
        "--url",
        default=OFFICIAL_ZIP_URL,
        help="Official NASA CMAPSSData.zip download URL.",
    )
    parser.add_argument(
        "--verify-only",
        action="store_true",
        help="Verify existing local FD001 files and checksums without downloading.",
    )
    parser.add_argument(
        "--force",
        action="store_true",
        help="Re-download and re-extract even if valid files already exist.",
    )
    args = parser.parse_args(argv)

    try:
        acquire_fd001(
            raw_dir=args.raw_dir,
            url=args.url,
            verify_only=args.verify_only,
            force=args.force,
        )
        return 0
    except Exception as exc:
        print(f"[EngineSense Dataset Error] {exc}", file=sys.stderr)
        print_manual_fallback(args.raw_dir)
        return 1


if __name__ == "__main__":
    raise SystemExit(main())
