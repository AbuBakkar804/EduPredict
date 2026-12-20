"""
data_loader.py - getting the two UCI datasets into pandas.

How it works
------------
1. Look for the official UCI zip file in data/raw/.
2. If it is missing, download it from the UCI repository (needs internet once).
3. Extract the CSV(s). The Student Performance zip contains another zip
   (student.zip) inside it, so extraction is done recursively.
4. Read the CSVs (both use ';' as the separator) and return DataFrames.

The two datasets are kept completely separate - they describe different
students, in different countries/levels, with different columns and targets.
"""
from __future__ import annotations

import io
import urllib.request
import zipfile
from pathlib import Path

import pandas as pd

import config


class DatasetNotAvailableError(RuntimeError):
    """Raised when a dataset is neither on disk nor downloadable."""


# ----------------------------------------------------------------------------
# Download + extraction helpers
# ----------------------------------------------------------------------------
def _download(url: str, destination: Path, timeout: int = 60) -> Path:
    """Download a file to `destination`. Raises DatasetNotAvailableError on failure."""
    try:
        request = urllib.request.Request(url, headers={"User-Agent": "EduPredict/1.0"})
        with urllib.request.urlopen(request, timeout=timeout) as response:
            destination.write_bytes(response.read())
        return destination
    except Exception as exc:  # network down, firewall, HTTP error ...
        raise DatasetNotAvailableError(
            f"Could not download {url}.\nReason: {exc}\n"
            f"Download the zip manually from the UCI page and place it in {config.RAW_DIR}"
        ) from exc


def _extract_recursive(zip_path: Path, out_dir: Path) -> None:
    """Extract a zip, and any .zip files it contains, into out_dir."""
    with zipfile.ZipFile(zip_path) as zf:
        for member in zf.namelist():
            name = Path(member).name
            if not name or name.startswith("."):      # skip folders and hidden backup files
                continue
            data = zf.read(member)
            if name.lower().endswith(".zip"):
                with zipfile.ZipFile(io.BytesIO(data)) as inner:
                    for inner_member in inner.namelist():
                        inner_name = Path(inner_member).name
                        if inner_name and not inner_name.startswith("."):
                            (out_dir / inner_name).write_bytes(inner.read(inner_member))
            else:
                (out_dir / name).write_bytes(data)


def ensure_dropout_dataset(download: bool = True) -> Path:
    """Return the path of the extracted dropout CSV, downloading it if needed."""
    info = config.DROPOUT_DATASET
    csv_path = config.RAW_DIR / info["csv_name"]
    if csv_path.exists():
        return csv_path
    zip_path = config.RAW_DIR / info["zip_name"]
    if not zip_path.exists():
        if not download:
            raise DatasetNotAvailableError(f"{zip_path.name} not found in {config.RAW_DIR}")
        _download(info["download_url"], zip_path)
    _extract_recursive(zip_path, config.RAW_DIR)
    if not csv_path.exists():
        raise DatasetNotAvailableError(f"{info['csv_name']} was not found inside {zip_path.name}")
    return csv_path


def ensure_performance_dataset(download: bool = True) -> dict[str, Path]:
    """Return paths of student-mat.csv and student-por.csv, downloading if needed."""
    info = config.PERFORMANCE_DATASET
    paths = {k: config.RAW_DIR / v for k, v in info["csv_names"].items()}
    if all(p.exists() for p in paths.values()):
        return paths
    zip_path = config.RAW_DIR / info["zip_name"]
    if not zip_path.exists():
        if not download:
            raise DatasetNotAvailableError(f"{zip_path.name} not found in {config.RAW_DIR}")
        _download(info["download_url"], zip_path)
    _extract_recursive(zip_path, config.RAW_DIR)
    missing = [p.name for p in paths.values() if not p.exists()]
    if missing:
        raise DatasetNotAvailableError(f"Missing after extraction: {missing}")
    return paths


# ----------------------------------------------------------------------------
# Loaders
# ----------------------------------------------------------------------------
def load_dropout_raw(download: bool = True) -> pd.DataFrame:
    """Load the UCI dropout dataset exactly as published (4,424 rows x 37 columns)."""
    df = pd.read_csv(ensure_dropout_dataset(download), sep=";")
    # One original header ends with a tab character ('Daytime/evening attendance\t')
    df.columns = [c.strip() for c in df.columns]
    return df


def load_performance_raw(subject: str = "both", download: bool = True) -> pd.DataFrame:
    """
    Load the UCI Student Performance dataset.

    subject: 'mat' (Mathematics, 395 rows), 'por' (Portuguese, 649 rows) or 'both'.
    A 'subject' column is added. Note: some students appear in both files
    (the authors' merge script matches 382 of them), so rows are
    student-subject records, not unique students.
    """
    paths = ensure_performance_dataset(download)
    frames = []
    for key, path in paths.items():
        if subject in (key, "both"):
            part = pd.read_csv(path, sep=";")
            part.insert(0, "subject", "Mathematics" if key == "mat" else "Portuguese")
            frames.append(part)
    if not frames:
        raise ValueError("subject must be 'mat', 'por' or 'both'")
    return pd.concat(frames, ignore_index=True)


def read_uploaded_csv(file_or_buffer) -> pd.DataFrame:
    """
    Read a user-uploaded CSV. The separator (',' or ';') is detected automatically,
    and header whitespace is stripped.
    """
    raw = file_or_buffer.read() if hasattr(file_or_buffer, "read") else Path(file_or_buffer).read_bytes()
    if isinstance(raw, bytes):
        text = raw.decode("utf-8-sig", errors="replace")
    else:
        text = raw
    first_line = text.splitlines()[0] if text else ""
    sep = ";" if first_line.count(";") > first_line.count(",") else ","
    df = pd.read_csv(io.StringIO(text), sep=sep)
    df.columns = [str(c).strip() for c in df.columns]
    return df


def datasets_available() -> dict[str, bool]:
    """Check (without downloading) which datasets are ready on disk."""
    status = {}
    for key, fn in (("dropout", ensure_dropout_dataset), ("performance", ensure_performance_dataset)):
        try:
            fn(download=False)
            status[key] = True
        except DatasetNotAvailableError:
            status[key] = False
    return status
