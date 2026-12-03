"""M1 Ingest: Load and validate raw Online Retail II CSV/XLSX files."""
import hashlib
from pathlib import Path
import pandas as pd

REQUIRED_COLUMNS = {
    "Invoice",
    "StockCode",
    "Description",
    "Quantity",
    "InvoiceDate",
    "Price",
    "Customer ID",
    "Country",
}

ALT_COLUMN_MAP = {
    "InvoiceNo": "Invoice",
    "UnitPrice": "Price",
    "CustomerID": "Customer ID",
}


def compute_sha256(file_path: Path) -> str:
    h = hashlib.sha256()
    with open(file_path, "rb") as f:
        for chunk in iter(lambda: f.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def load_raw_transactions(file_path: str) -> tuple[pd.DataFrame, dict]:
    path = Path(file_path)
    if not path.exists():
        raise FileNotFoundError(f"Raw transaction file not found: {file_path}")

    suffix = path.suffix.lower()
    if suffix == ".csv":
        df = pd.read_csv(path, low_memory=False)
    elif suffix in (".xlsx", ".xls"):
        # Online Retail II workbook has two sheets: 'Year 2009-2010' and 'Year 2010-2011'
        sheets = pd.read_excel(path, sheet_name=None, engine="openpyxl")
        df = pd.concat(sheets.values(), ignore_index=True)
    else:
        raise ValueError(f"Unsupported file format '{suffix}'. Expected .csv or .xlsx.")

    # Normalize known UCI column variants (Online Retail I vs II)
    df = df.rename(columns={k: v for k, v in ALT_COLUMN_MAP.items() if k in df.columns})

    missing = sorted(REQUIRED_COLUMNS - set(df.columns))
    if missing:
        raise ValueError(f"Missing required column(s): {', '.join(missing)}")

    meta = {
        "file_path": str(path),
        "file_size_bytes": path.stat().st_size,
        "sha256": compute_sha256(path),
        "raw_rows": int(len(df)),
    }
    return df, meta
