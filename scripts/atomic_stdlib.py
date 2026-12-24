#!/usr/bin/env python3
"""Zero-dependency pure-stdlib statistical, CSV, and PNG hygiene primitives.

Shared atomic ``T2_LOW_LEVEL_KERNEL`` helpers deduplicated across
``demos/audio_trait_meter/render_trait_meter.py``, ``scripts/build_figures.py``,
and ``scripts/ingest_audited_results.py``.
"""
from __future__ import annotations

import csv
import math
import pathlib
import struct
import zlib
from typing import Dict, List, Sequence, Tuple

TEXT_PNG_CHUNKS = {b"tEXt", b"zTXt", b"iTXt"}


def load_csv_rows(path: pathlib.Path) -> List[Dict[str, str]]:
    """Read a UTF-8 CSV file into a list of row dictionaries.

    Args:
        path: Path to the CSV file.

    Returns:
        List of row dictionaries keyed by header column names.

    Raises:
        OSError: If ``path`` cannot be opened for reading.
    """
    with path.open(encoding="utf-8", newline="") as fh:
        return list(csv.DictReader(fh))


def rankdata(values: Sequence[float]) -> List[float]:
    """Compute 1-indexed average-tie ranks using Python's stable Timsort.

    Args:
        values: Input sequence of numeric observations.

    Returns:
        List of ``float`` average ranks matching ``values``.
    """
    arr = [float(v) for v in values]
    n = len(arr)
    order = sorted(range(n), key=arr.__getitem__)
    ranks = [0.0] * n
    i = 0
    while i < n:
        j = i
        vi = arr[order[i]]
        while j + 1 < n and arr[order[j + 1]] == vi:
            j += 1
        avg_rank = 0.5 * (i + j) + 1.0
        for k in range(i, j + 1):
            ranks[order[k]] = avg_rank
        i = j + 1
    return ranks


def spearman_r(x: Sequence[float], y: Sequence[float]) -> float:
    """Compute Spearman rank correlation between two equal-length sequences.

    Args:
        x: First numeric sequence.
        y: Second numeric sequence.

    Returns:
        Spearman rank correlation coefficient in ``[-1.0, 1.0]``, or ``0.0``
        when either sequence is empty or has zero variance.
    """
    n = len(x)
    if n == 0 or n != len(y):
        return 0.0
    rx = rankdata(x)
    ry = rankdata(y)
    mx = sum(rx) / n
    my = sum(ry) / n
    sxx = 0.0
    syy = 0.0
    sxy = 0.0
    for a, b in zip(rx, ry):
        da = a - mx
        db = b - my
        sxx += da * da
        syy += db * db
        sxy += da * db
    denom = math.sqrt(sxx * syy)
    if denom == 0.0:
        return 0.0
    return float(sxy / denom)


def rewrite_clean_png_300dpi_bytes(raw: bytes) -> Tuple[bytes, int, int]:
    """Strip PNG text chunks and inject a 300 DPI ``pHYs`` chunk into PNG bytes.

    Args:
        raw: Raw PNG byte payload.

    Returns:
        Tuple of ``(clean_png_bytes, width, height)``.

    Raises:
        ValueError: If ``raw`` does not start with a valid 8-byte PNG signature.
    """
    if raw[:8] != b"\x89PNG\r\n\x1a\n":
        raise ValueError("Invalid PNG signature")
    out = bytearray(b"\x89PNG\r\n\x1a\n")
    pos = 8
    phys_written = False
    phys_payload = struct.pack(">IIB", 11811, 11811, 1)
    phys_crc = zlib.crc32(b"pHYs" + phys_payload) & 0xFFFFFFFF
    phys_chunk = (
        struct.pack(">I", len(phys_payload))
        + b"pHYs"
        + phys_payload
        + struct.pack(">I", phys_crc)
    )
    width = 0
    height = 0
    while pos + 8 <= len(raw):
        length = struct.unpack(">I", raw[pos : pos + 4])[0]
        ctype = raw[pos + 4 : pos + 8]
        cdata = raw[pos + 8 : pos + 8 + length]
        pos += 12 + length
        if ctype in TEXT_PNG_CHUNKS or ctype == b"pHYs":
            continue
        if ctype == b"IHDR":
            width, height = struct.unpack(">II", cdata[:8])
        crc = zlib.crc32(ctype + cdata) & 0xFFFFFFFF
        out.extend(
            struct.pack(">I", length)
            + ctype
            + cdata
            + struct.pack(">I", crc)
        )
        if ctype == b"IHDR" and not phys_written:
            out.extend(phys_chunk)
            phys_written = True
    return bytes(out), width, height
