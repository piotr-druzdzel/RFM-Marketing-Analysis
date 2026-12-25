"""Download, read and clean the Online Retail transactions.

The data are not part of the repository. They are downloaded once from the UCI Machine
Learning Repository, checked against a known SHA-256 checksum, and cached under ``data/``.
"""

from __future__ import annotations

import hashlib
import io
import urllib.request
import zipfile
from pathlib import Path

import pandas as pd

UCI_URL = "https://archive.ics.uci.edu/static/public/352/online+retail.zip"
UCI_SHA256 = "f5385cbb54bbebf7196389109c6b0621faab0c304e3702548165e71c84aede8b"

# Stock codes that are not goods: postage and carriage, fees, commissions, discounts,
# samples, manual corrections, bad-debt adjustments and gift vouchers.
NON_PRODUCT_CODES = frozenset(
    {"POST", "DOT", "C2", "M", "D", "S", "B", "BANK CHARGES", "AMAZONFEE", "CRUK"}
)
GIFT_VOUCHER_PREFIX = "GIFT_"


def sha256(path: Path) -> str:
    """SHA-256 checksum of a file, as a hexadecimal string."""
    digest = hashlib.sha256()
    with path.open("rb") as file:
        for block in iter(lambda: file.read(1 << 20), b""):
            digest.update(block)
    return digest.hexdigest()


def download(url: str, target: Path, expected_sha256: str) -> Path:
    """Download ``url`` to ``target`` unless a file with the expected checksum is already there.

    The file is written under a temporary name and only renamed once its checksum matches,
    so an interrupted or altered download never ends up in the cache.
    """
    if target.exists() and sha256(target) == expected_sha256:
        return target
    target.parent.mkdir(parents=True, exist_ok=True)
    partial = target.with_name(target.name + ".part")
    request = urllib.request.Request(url, headers={"User-Agent": "rfm-marketing-analysis"})
    with urllib.request.urlopen(request, timeout=120) as response, partial.open("wb") as file:
        while block := response.read(1 << 20):
            file.write(block)
    actual = sha256(partial)
    if actual != expected_sha256:
        partial.unlink()
        raise ValueError(f"checksum mismatch for {url}: expected {expected_sha256}, got {actual}")
    partial.replace(target)
    return target


def read_transactions(archive: Path) -> pd.DataFrame:
    """Read the spreadsheet inside the downloaded zip archive into one row per invoice line."""
    with zipfile.ZipFile(archive) as zipped:
        (name,) = [member for member in zipped.namelist() if member.endswith(".xlsx")]
        content = zipped.read(name)
    lines = pd.read_excel(io.BytesIO(content), engine="calamine")
    return lines.astype(
        {
            "InvoiceNo": "string",
            "StockCode": "string",
            "Description": "string",
            "Quantity": "int64",
            "UnitPrice": "float64",
            "CustomerID": "Int64",
            "Country": "string",
        }
    ).assign(InvoiceDate=lambda frame: pd.to_datetime(frame["InvoiceDate"]))


def is_cancellation(invoice: pd.Series) -> pd.Series:
    """Invoice numbers that start with "C" are cancellations of earlier orders."""
    return invoice.astype("string").str.upper().str.startswith("C").fillna(False).astype(bool)


def is_product(stock_code: pd.Series) -> pd.Series:
    """False for postage, fees, discounts, manual adjustments and gift vouchers."""
    code = stock_code.astype("string").str.strip().str.upper()
    other = code.isin(NON_PRODUCT_CODES) | code.str.startswith(GIFT_VOUCHER_PREFIX)
    return ~other.fillna(False).astype(bool)


def clean(lines: pd.DataFrame) -> tuple[pd.DataFrame, pd.DataFrame]:
    """Keep the invoice lines that describe goods bought or returned by a known customer.

    Returns the clean lines, with a ``Revenue`` (quantity x unit price) and a ``Cancelled``
    column, and a log with the number of rows each step removes. Cancellations are kept:
    they are returns that reduce a customer's net revenue, and are never counted as orders.
    """
    cancelled = is_cancellation(lines["InvoiceNo"])
    steps: list[tuple[str, pd.Series]] = [
        ("No customer ID", lines["CustomerID"].notna()),
        (
            "Negative quantity outside a cancellation",
            (lines["Quantity"] > 0) | cancelled,
        ),
        ("Postage, fees, discounts and manual adjustments", is_product(lines["StockCode"])),
        ("Unit price of zero or less", lines["UnitPrice"] > 0),
    ]
    log = []
    kept = lines
    for step, keep in steps:
        before = len(kept)
        kept = kept[keep.loc[kept.index]]
        log.append({"step": step, "rows removed": before - len(kept), "rows left": len(kept)})
    before = len(kept)
    kept = kept.drop_duplicates()
    removed = before - len(kept)
    log.append({"step": "Exact duplicate lines", "rows removed": removed, "rows left": len(kept)})
    kept = kept.assign(
        Revenue=kept["Quantity"] * kept["UnitPrice"],
        Cancelled=is_cancellation(kept["InvoiceNo"]),
    ).reset_index(drop=True)
    return kept, pd.DataFrame(log).set_index("step")
