"""Generate a realistic Online Retail II-compatible sample dataset (Dec 2009 - Dec 2011).

This allows the full pipeline and Streamlit dashboard to run immediately out-of-the-box
before or without downloading the ~45 MB UCI Online Retail II Excel workbook.
"""
from pathlib import Path
import numpy as np
import pandas as pd


PRODUCTS = [
    ("85048", "15CM CHRISTMAS GLASS BALL 20 LIGHTS", 6.95),
    ("79323P", "PINK CHERRY LIGHTS", 6.75),
    ("79323W", "WHITE CHERRY LIGHTS", 6.75),
    ("22350", "CAT BOWL", 2.55),
    ("48173C", "DOOR MAT BLACK FLOCK", 5.95),
    ("22087", "PAPER BUNTING WHITE LACE", 2.95),
    ("21754", "HOME BUILDING BLOCK WORD", 5.95),
    ("85123A", "WHITE HANGING HEART T-LIGHT HOLDER", 2.95),
    ("22423", "REGENCY CAKESTAND 3 TIER", 12.75),
    ("47566", "PARTY BUNTING", 4.95),
    ("84879", "ASSORTED COLOUR BIRD ORNAMENT", 1.69),
    ("22720", "SET OF 3 CAKE TINS PANTRY DESIGN", 4.95),
    ("22960", "JAM MAKING SET WITH JARS", 4.25),
    ("20725", "LUNCH BAG RED RETROSPOT", 1.65),
    ("22197", "POPCORN HOLDER", 0.85),
    ("23084", "RABBIT NIGHT LIGHT", 2.08),
    ("22470", "HEART OF WICKER LARGE", 2.95),
    ("21212", "PACK OF 72 RETROSPOT CAKE CASES", 0.55),
    ("22386", "JUMBO BAG PINK POLKADOT", 2.08),
    ("22633", "HAND WARMER UNION JACK", 2.10),
]

COUNTRIES = [
    ("United Kingdom", 0.86),
    ("Germany", 0.03),
    ("France", 0.03),
    ("EIRE", 0.025),
    ("Netherlands", 0.015),
    ("Spain", 0.015),
    ("Belgium", 0.01),
    ("Switzerland", 0.01),
    ("Australia", 0.005),
]


def generate_sample_online_retail(
    output_path: str = "data/raw/online_retail_II.csv",
    n_customers: int = 850,
    seed: int = 42,
) -> Path:
    rng = np.random.default_rng(seed)
    start_date = pd.Timestamp("2009-12-01")
    end_date = pd.Timestamp("2011-12-09")
    total_days = (end_date - start_date).days

    country_names = [c[0] for c in COUNTRIES]
    country_probs = [c[1] for c in COUNTRIES]

    rows = []
    invoice_counter = 489434

    # Assign latent customer profiles (VIP/Loyal/Regular/AtRisk/OneTime)
    archetypes = rng.choice(
        ["vip", "loyal", "regular", "lapsing", "onetime"],
        size=n_customers,
        p=[0.08, 0.22, 0.30, 0.22, 0.18],
    )

    for idx, arch in enumerate(archetypes):
        cust_id = 12346 + idx * 7
        country = rng.choice(country_names, p=country_probs)

        if arch == "vip":
            first_day = int(rng.integers(0, 120))
            mean_gap = rng.uniform(12, 28)
            qty_scale = rng.uniform(18, 55)
            churn_day = total_days + 90 if rng.random() > 0.15 else int(rng.integers(580, 670))
        elif arch == "loyal":
            first_day = int(rng.integers(0, 220))
            mean_gap = rng.uniform(22, 48)
            qty_scale = rng.uniform(8, 22)
            churn_day = total_days + 90 if rng.random() > 0.25 else int(rng.integers(550, 670))
        elif arch == "regular":
            first_day = int(rng.integers(0, 420))
            mean_gap = rng.uniform(35, 75)
            qty_scale = rng.uniform(4, 14)
            churn_day = total_days + 90 if rng.random() > 0.42 else int(rng.integers(480, 660))
        elif arch == "lapsing":
            first_day = int(rng.integers(30, 460))
            mean_gap = rng.uniform(30, 65)
            qty_scale = rng.uniform(5, 16)
            churn_day = int(rng.integers(480, 645))
        else:  # onetime
            first_day = int(rng.integers(0, total_days - 5))
            mean_gap = 999
            qty_scale = rng.uniform(2, 10)
            churn_day = first_day + 1

        cur_day = first_day
        while cur_day <= min(total_days, churn_day):
            inv_dt = start_date + pd.Timedelta(days=int(cur_day), hours=int(rng.integers(8, 19)), minutes=int(rng.integers(0, 60)))
            inv_no = str(invoice_counter)
            invoice_counter += 1

            # Q4 seasonality boost (Oct-Nov)
            season_mult = 1.45 if inv_dt.month in (10, 11) else (1.15 if inv_dt.month == 9 else 1.0)
            n_lines = int(rng.integers(2, 7))
            chosen_prods = rng.choice(len(PRODUCTS), size=n_lines, replace=False)

            for p_idx in chosen_prods:
                code, desc, price = PRODUCTS[p_idx]
                qty = max(1, int(rng.poisson(qty_scale * season_mult)))
                rows.append({
                    "Invoice": inv_no,
                    "StockCode": code,
                    "Description": desc,
                    "Quantity": qty,
                    "InvoiceDate": inv_dt.strftime("%Y-%m-%d %H:%M:%S"),
                    "Price": round(price * rng.uniform(0.95, 1.05), 2),
                    "Customer ID": float(cust_id),
                    "Country": country,
                })

            # Occasional cancellation (3.5%)
            if rng.random() < 0.035:
                c_inv = f"C{invoice_counter}"
                invoice_counter += 1
                code, desc, price = PRODUCTS[chosen_prods[0]]
                rows.append({
                    "Invoice": c_inv,
                    "StockCode": code,
                    "Description": desc,
                    "Quantity": -max(1, int(rng.integers(1, 8))),
                    "InvoiceDate": (inv_dt + pd.Timedelta(days=2)).strftime("%Y-%m-%d %H:%M:%S"),
                    "Price": price,
                    "Customer ID": float(cust_id),
                    "Country": country,
                })

            step = max(3, int(rng.exponential(mean_gap)))
            cur_day += step

    # Add guest checkouts (missing Customer ID - Rule R6)
    for _ in range(int(len(rows) * 0.08)):
        d_off = int(rng.integers(0, total_days))
        inv_dt = start_date + pd.Timedelta(days=d_off, hours=12)
        code, desc, price = PRODUCTS[int(rng.integers(0, len(PRODUCTS)))]
        rows.append({
            "Invoice": str(invoice_counter),
            "StockCode": code,
            "Description": desc,
            "Quantity": int(rng.integers(1, 10)),
            "InvoiceDate": inv_dt.strftime("%Y-%m-%d %H:%M:%S"),
            "Price": price,
            "Customer ID": np.nan,
            "Country": "United Kingdom",
        })
        invoice_counter += 1

    # Add non-product lines (Rule R5), invalid prices (Rule R4), and exact duplicates (Rule R1)
    rows.append({
        "Invoice": str(invoice_counter), "StockCode": "POST", "Description": "POSTAGE",
        "Quantity": 1, "InvoiceDate": "2010-05-12 10:44:00", "Price": 18.00,
        "Customer ID": 12346.0, "Country": "France",
    })
    rows.append({
        "Invoice": str(invoice_counter + 1), "StockCode": "22350", "Description": "CAT BOWL",
        "Quantity": 2, "InvoiceDate": "2010-06-12 10:44:00", "Price": 0.0,
        "Customer ID": 12346.0, "Country": "United Kingdom",
    })
    df = pd.DataFrame(rows)
    # Add 15 exact duplicates
    df = pd.concat([df, df.iloc[:15]], ignore_index=True)

    out = Path(output_path)
    out.parent.mkdir(parents=True, exist_ok=True)
    df.to_csv(out, index=False)
    return out
