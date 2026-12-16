"""Extract daily station data from KSPCB monthly CAAQMS AQI PDFs into one CSV.

Each monthly PDF has one page per monitoring station (pages 3-13) with a table of daily
pollutant concentrations, weather readings and AQI. This script reads every PDF in a folder
and writes one long table: one row per (station, date).

Usage:
    .venv/Scripts/python scripts/extract_kspcb_aqi.py "../model 2 dataset" \
        --out data/processed/bengaluru_caaqms_daily.csv
"""
from __future__ import annotations

import argparse
import re
import sys
from pathlib import Path

import pandas as pd
import pdfplumber

DATE_RE = re.compile(r"^\d{2}-\d{2}-\d{4}$")
MISSING = {"", "-", "--", "*", "NA", "N/A", "nil", "Nil"}

# Header text (units stripped, whitespace removed, upper-cased) -> canonical column name.
COLUMN_MAP = {
    "PM10": "pm10", "PM2.5": "pm25", "SO2": "so2", "NO2": "no2", "CO": "co",
    "O3": "o3", "NH3": "nh3", "BENZENE": "benzene", "TEMP": "temp_c",
    "RH": "rh_pct", "HR": "rh_pct", "WS": "ws_ms", "WD": "wd_deg",
    "BP": "bp", "SR": "sr_wm2", "AQI": "aqi",
}

# Station title (as printed, normalised) -> short id.
STATIONS = {
    "majestic": "city_railway_station_majestic",
    "saneguruvanahalli": "nisarga_bhavan_saneguruvanahalli",
    "hebbal": "veterinary_college_hebbal",
    "jayanagar": "shalini_ground_jayanagar",
    "kavika": "kavika_mysore_road",
    "nimhans": "nimhans",
    "silkboard": "hsr_layout_silkboard",
    "kengeri": "rvce_kengeri",
    "jigani": "jigani_industrial_area",
    "kasturinagar": "rto_kasturinagar",
    "peenya": "nttf_peenya",
}


def norm_header(cell: str) -> str | None:
    """'PM\\n2.5\\nµg/m3' -> 'pm25'; returns None for unknown headers."""
    lines = [l for l in cell.split("\n") if l.strip()]
    # Drop unit lines (contain '/', '%', '°', 'degree', 'mmhg', 'mb', or a replacement char).
    keep = [l for l in lines if not re.search(r"[/%°�]|degree|mmhg|^mb$|^oc$", l, re.I)]
    key = re.sub(r"\s+", "", "".join(keep)).upper()
    return COLUMN_MAP.get(key)


def station_id(title: str) -> str | None:
    t = re.sub(r"[^a-z]", "", title.lower())
    for k, v in STATIONS.items():
        if k in t:
            return v
    return None


def to_float(s: str | None) -> float | None:
    if s is None:
        return None
    s = s.strip()
    if s in MISSING:
        return None
    try:
        return float(s)
    except ValueError:
        return None


def parse_page(page, source: str, warnings: list[str]) -> list[dict]:
    tables = page.extract_tables()
    if not tables:
        return []
    table = max(tables, key=len)
    rows = [[c if c is not None else "" for c in r] for r in table]
    text = page.extract_text() or ""
    title = next((r[0] for r in rows if r and r[0] and " - " in r[0].replace("–", " - ")), "")
    sid = station_id(title) or station_id(text.splitlines()[0] if text else "")
    if sid is None:
        return []

    header_idx = next((i for i, r in enumerate(rows) if any(c.strip() == "Date" for c in r)), None)
    if header_idx is None:
        warnings.append(f"{source} p{page.page_number}: no Date header")
        return []
    # Build column spans by cell position. A header cell covers its own index up to the next
    # header cell; a header repeated across merged cells ('Date','Date' / 'AQI','AQI') is one
    # span. Values are then read by position, so blank spacer cells never shift columns.
    # Some pages print data cells one position left of their header, so a span starts at the
    # midpoint between the previous header's last cell and this header's first cell.
    header = rows[header_idx]
    heads: list[list] = []  # [name, first_idx, last_idx]
    for i, cell in enumerate(header):
        if not cell.strip():
            continue
        name = "date" if cell.strip() == "Date" else norm_header(cell)
        if name is None:
            warnings.append(f"{source} p{page.page_number}: unknown header {cell!r}")
            name = f"unknown_{i}"
        if heads and heads[-1][0] == name:
            heads[-1][2] = i  # repeated merged header
            continue
        heads.append([name, i, i])
    width = max(len(r) for r in rows)
    spans: list[tuple[str, int, int]] = []  # (name, start, end_exclusive)
    for k, (name, first, _) in enumerate(heads):
        start = 0 if k == 0 else (heads[k - 1][2] + first + 1) // 2
        end = width if k == len(heads) - 1 else (heads[k][2] + heads[k + 1][1] + 1) // 2
        spans.append((name, start, end))

    out = []
    for r in rows[header_idx + 1:]:
        date_cell = next((c.strip() for c in r if c.strip()), "")
        if not DATE_RE.match(date_cell):
            continue
        rec = {"station": sid, "date": pd.to_datetime(date_cell, format="%d-%m-%Y")}
        for name, a, b in spans:
            if name == "date" or name.startswith("unknown_"):
                continue
            vals = [r[j] for j in range(a, min(b, len(r))) if r[j].strip()]
            if len(vals) > 1 and len({v.strip() for v in vals}) > 1:
                warnings.append(f"{source} p{page.page_number} {sid} {date_cell}: "
                                f"{name} has conflicting cells {vals}, using first")
            rec[name] = to_float(vals[0]) if vals else None
        rec["source_pdf"] = source
        out.append(rec)
    return out


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("folder", type=Path)
    ap.add_argument("--out", type=Path, default=Path("data/processed/bengaluru_caaqms_daily.csv"))
    args = ap.parse_args()

    records, warnings = [], []
    pdfs = sorted(args.folder.glob("*.pdf"))
    for pdf_path in pdfs:
        with pdfplumber.open(pdf_path) as pdf:
            n_before = len(records)
            for page in pdf.pages:
                records.extend(parse_page(page, pdf_path.name, warnings))
            print(f"{pdf_path.name}: {len(records) - n_before} station-days")

    df = pd.DataFrame(records)
    dup = df.duplicated(["station", "date"], keep=False)
    if dup.any():
        warnings.append(f"{dup.sum()} duplicated (station, date) rows; keeping first")
        df = df.drop_duplicates(["station", "date"], keep="first")
    order = ["station", "date", "pm10", "pm25", "so2", "no2", "co", "o3", "nh3", "benzene",
             "aqi", "temp_c", "rh_pct", "ws_ms", "wd_deg", "bp", "sr_wm2", "source_pdf"]
    df = df[[c for c in order if c in df.columns]].sort_values(["station", "date"])
    args.out.parent.mkdir(parents=True, exist_ok=True)
    df.to_csv(args.out, index=False)

    print(f"\nWrote {len(df)} rows, {df.station.nunique()} stations, "
          f"{df.date.min().date()} to {df.date.max().date()} -> {args.out}")
    if warnings:
        print(f"\n{len(warnings)} warnings:")
        for w in warnings:
            print("  " + w)
    return 0


if __name__ == "__main__":
    sys.exit(main())
