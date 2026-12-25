from __future__ import annotations

import hashlib
import zipfile
from pathlib import Path

import pandas as pd
import pytest

from rfm import clean, download, read_transactions
from rfm.data import is_cancellation, is_product, sha256


def line(
    invoice: str, code: str, quantity: int, price: float, customer: int | None
) -> dict[str, object]:
    return {
        "InvoiceNo": invoice,
        "StockCode": code,
        "Description": "ITEM",
        "Quantity": quantity,
        "InvoiceDate": pd.Timestamp("2011-01-03 10:00"),
        "UnitPrice": price,
        "CustomerID": customer,
        "Country": "United Kingdom",
    }


def frame(*lines: dict[str, object]) -> pd.DataFrame:
    return pd.DataFrame(list(lines)).astype({"CustomerID": "Int64"})


def test_cancellations_are_invoices_starting_with_c() -> None:
    invoices = pd.Series(["536365", "C536379", "c536380", "A563185"])

    assert is_cancellation(invoices).tolist() == [False, True, True, False]


def test_postage_fees_adjustments_and_vouchers_are_not_products() -> None:
    codes = pd.Series(["85123A", "POST", "DOT", "m", "BANK CHARGES", "gift_0001_20", "DCGS0003"])

    assert is_product(codes).tolist() == [True, False, False, False, False, False, True]


def test_clean_logs_the_rows_each_step_removes() -> None:
    lines = frame(
        line("1", "85123A", 6, 2.55, 17850),
        line("1", "85123A", 6, 2.55, 17850),  # exact duplicate
        line("2", "85123A", 6, 2.55, None),  # no customer
        line("3", "85123A", -4, 2.55, None),  # stock adjustment, no customer either
        line("4", "22423", -2, 12.75, 13047),  # negative quantity, not a cancellation
        line("5", "POST", 1, 18.0, 12583),  # postage
        line("6", "22423", 1, 0.0, 12583),  # free
        line("C7", "85123A", -2, 2.55, 17850),  # cancellation: kept
    )

    kept, log = clean(lines)

    assert log["rows removed"].to_dict() == {
        "No customer ID": 2,
        "Negative quantity outside a cancellation": 1,
        "Postage, fees, discounts and manual adjustments": 1,
        "Unit price of zero or less": 1,
        "Exact duplicate lines": 1,
    }
    assert log["rows left"].iloc[-1] == len(kept) == 2
    assert kept["Cancelled"].tolist() == [False, True]
    assert kept["Revenue"].tolist() == pytest.approx([15.3, -5.1])


def test_download_keeps_a_file_only_if_its_checksum_matches(tmp_path: Path) -> None:
    source = tmp_path / "source.bin"
    source.write_bytes(b"transactions")
    good = hashlib.sha256(b"transactions").hexdigest()
    target = tmp_path / "cache" / "copy.bin"

    assert download(source.as_uri(), target, good).read_bytes() == b"transactions"
    assert sha256(target) == good

    with pytest.raises(ValueError, match="checksum mismatch"):
        download(source.as_uri(), tmp_path / "other.bin", "0" * 64)
    assert not (tmp_path / "other.bin").exists()
    assert not (tmp_path / "other.bin.part").exists()


def test_read_transactions_types_the_columns(tmp_path: Path) -> None:
    sheet = tmp_path / "Online Retail.xlsx"
    pd.DataFrame(
        {
            "InvoiceNo": [536365, "C536379"],
            "StockCode": ["85123A", 22423],
            "Description": ["HEART", "CAKESTAND"],
            "Quantity": [6, -1],
            "InvoiceDate": pd.to_datetime(["2010-12-01 08:26", "2010-12-01 09:41"]),
            "UnitPrice": [2.55, 12.75],
            "CustomerID": [17850.0, None],
            "Country": ["United Kingdom", "United Kingdom"],
        }
    ).to_excel(sheet, index=False)
    archive = tmp_path / "online_retail.zip"
    with zipfile.ZipFile(archive, "w") as zipped:
        zipped.write(sheet, sheet.name)

    lines = read_transactions(archive)

    assert lines["InvoiceNo"].tolist() == ["536365", "C536379"]
    assert lines["StockCode"].tolist() == ["85123A", "22423"]
    assert lines["CustomerID"].dtype == "Int64"
    assert lines["CustomerID"].isna().tolist() == [False, True]
    assert pd.api.types.is_datetime64_any_dtype(lines["InvoiceDate"])
