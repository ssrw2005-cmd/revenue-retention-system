"""M2 Clean: Apply documented data-cleaning rules R1-R8 and log record counts."""
import pandas as pd

RENAME_MAP = {
    "Invoice": "invoice_no",
    "StockCode": "stock_code",
    "Description": "description",
    "Quantity": "quantity",
    "InvoiceDate": "invoice_date",
    "Price": "unit_price",
    "Customer ID": "customer_id",
    "Country": "country",
}

DEFAULT_NON_PRODUCT = {
    "POST", "D", "AMAZONFEE", "M", "BANK CHARGES", "DOT", "CRUK", "S", "B", "ADJUST", "ADJUST2"
}

COUNTRY_NORM = {
    "EIRE": "Ireland",
    "RSA": "South Africa",
    "USA": "United States",
    "Unspecified": "Unknown",
}


def clean_transactions(
    raw: pd.DataFrame,
    non_product_codes: set[str] | None = None,
) -> tuple[pd.DataFrame, dict]:
    """Apply rules R1-R7 (R8 winsorisation is applied at feature stage)."""
    non_prod = {c.upper() for c in (non_product_codes or DEFAULT_NON_PRODUCT)}
    log = {"raw_rows": int(len(raw))}

    # R2: Standardise column names & types
    df = raw.rename(columns=RENAME_MAP).copy()

    # R1: Remove exact duplicates
    before = len(df)
    df = df.drop_duplicates().copy()
    log["r1_duplicates_removed"] = int(before - len(df))

    # R7: Trim whitespace, upper-case stock codes, normalise country names
    df["invoice_no"] = df["invoice_no"].astype(str).str.strip()
    df["stock_code"] = df["stock_code"].astype(str).str.strip().str.upper()
    df["description"] = df["description"].fillna("UNKNOWN").astype(str).str.strip()
    df["country"] = df["country"].fillna("Unknown").astype(str).str.strip().replace(COUNTRY_NORM)

    df["quantity"] = pd.to_numeric(df["quantity"], errors="coerce")
    df["unit_price"] = pd.to_numeric(df["unit_price"], errors="coerce")
    df["customer_id"] = pd.to_numeric(df["customer_id"], errors="coerce")
    df["invoice_date"] = pd.to_datetime(df["invoice_date"], errors="coerce")
    df = df.dropna(subset=["quantity", "unit_price", "invoice_date"]).copy()
    df["quantity"] = df["quantity"].astype(int)

    # R3: Flag cancellations (invoices starting with "C")
    df["is_cancellation"] = df["invoice_no"].str.upper().str.startswith("C").astype(int)
    log["r3_cancellations_flagged"] = int(df["is_cancellation"].sum())

    # R5: Remove non-product stock codes
    before = len(df)
    df = df[~df["stock_code"].isin(non_prod)].copy()
    log["r5_non_product_removed"] = int(before - len(df))

    # R4: Remove lines with non-positive price or zero quantity, enforce sign consistency
    before = len(df)
    valid = (df["unit_price"] > 0) & (df["quantity"] != 0)
    sales = df[valid & (df["is_cancellation"] == 0) & (df["quantity"] > 0)]
    cancels = df[valid & (df["is_cancellation"] == 1) & (df["quantity"] < 0)]
    fact = pd.concat([sales, cancels], ignore_index=True)
    log["r4_invalid_price_qty_removed"] = int(before - len(fact))

    # Derive net revenue (Eq. 3.1)
    fact["revenue"] = (fact["quantity"] * fact["unit_price"]).round(4)

    # R6: Log guest lines (missing customer_id) kept for revenue KPIs only
    log["r6_missing_customer_id_rows"] = int(fact["customer_id"].isna().sum())
    log["clean_rows"] = int(len(fact))
    log["clean_invoices"] = int(fact["invoice_no"].nunique())
    log["clean_customers"] = int(fact["customer_id"].dropna().nunique())
    log["clean_products"] = int(fact["stock_code"].nunique())
    log["clean_countries"] = int(fact["country"].nunique())
    log["net_revenue"] = float(fact["revenue"].sum())

    return fact, log
