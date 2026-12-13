from __future__ import annotations
##################################################################################
# Database tables
##################################################################################
SCHEMA_SQL = """
CREATE TABLE IF NOT EXISTS members (
    member_id      INTEGER PRIMARY KEY
);

CREATE TABLE IF NOT EXISTS items (
    item_id        INTEGER PRIMARY KEY AUTOINCREMENT,
    item_name      TEXT NOT NULL UNIQUE
);

CREATE TABLE IF NOT EXISTS transactions (
    transaction_id TEXT PRIMARY KEY,         
    member_id      INTEGER NOT NULL,
    txn_date       TEXT NOT NULL,                 
    UNIQUE (member_id, txn_date),
    FOREIGN KEY (member_id) REFERENCES members(member_id) ON DELETE CASCADE
);

CREATE TABLE IF NOT EXISTS basket_items (
    basket_item_id INTEGER PRIMARY KEY AUTOINCREMENT,
    transaction_id TEXT NOT NULL,
    item_id        INTEGER NOT NULL,
    quantity       INTEGER NOT NULL DEFAULT 1 CHECK (quantity > 0),
    UNIQUE (transaction_id, item_id),
    FOREIGN KEY (transaction_id) REFERENCES transactions(transaction_id) ON DELETE CASCADE,
    FOREIGN KEY (item_id) REFERENCES items(item_id) ON DELETE RESTRICT
);

CREATE INDEX IF NOT EXISTS idx_txn_member ON transactions(member_id);
CREATE INDEX IF NOT EXISTS idx_txn_date   ON transactions(txn_date);
CREATE INDEX IF NOT EXISTS idx_bi_item    ON basket_items(item_id);
CREATE INDEX IF NOT EXISTS idx_bi_txn     ON basket_items(transaction_id);

-- Flat, analysis-friendly view used by searches, filters and exports
CREATE VIEW IF NOT EXISTS v_basket_lines AS
SELECT bi.basket_item_id, t.transaction_id, t.member_id, t.txn_date,
       i.item_name, bi.quantity
FROM basket_items bi
JOIN transactions t ON t.transaction_id = bi.transaction_id
JOIN items i        ON i.item_id        = bi.item_id;
"""

##################################################################################
# imports
##################################################################################

import argparse
import heapq
import json
import logging
import os
import re
import sqlite3
import sys
import unittest
from dataclasses import asdict, dataclass, field
from datetime import date, datetime
from itertools import combinations
from typing import Iterable

import pandas as pd

import matplotlib

matplotlib.use("Agg") # saving to files
import matplotlib.pyplot as plt


##################################################################################
# Configuration
##################################################################################
@dataclass
class AppConfig:

    data_path: str = "Supermarket_dataset_PAI.csv"
    db_path: str = "supermarket_basket.db"
    output_dir: str = "outputs"
    log_path: str = "activity.log"
    date_format: str = "%d-%m-%Y"
    top_n: int = 5
    min_pair_support: int = 40  # minimum co-occurrence count for graph edges in charts
    page_size: int = 20

    @classmethod
    def from_file(cls, path: str = "config.json") -> "AppConfig":
  
        cfg = cls()
        if path and os.path.exists(path):
            with open(path, encoding="utf-8") as fh:
                data = json.load(fh)
            for key, value in data.items():
                if hasattr(cfg, key):
                    setattr(cfg, key, value)
        return cfg

    def save(self, path: str = "config.json") -> None:
        with open(path, "w", encoding="utf-8") as fh:
            json.dump(asdict(self), fh, indent=4)


##################################################################################
# Activity logger
##################################################################################
class ActivityLogger:

    def __init__(self, log_path: str = "activity.log", name: str = "basket_system"):
        self._logger = logging.getLogger(name)
        self._logger.setLevel(logging.INFO)
        self._logger.propagate = False
        if not any(isinstance(h, logging.FileHandler) for h in self._logger.handlers):
            handler = logging.FileHandler(log_path, encoding="utf-8")
            handler.setFormatter(logging.Formatter("%(asctime)s | %(levelname)s | %(message)s"))
            self._logger.addHandler(handler)

    def info(self, message: str) -> None:
        self._logger.info(message)

    def warning(self, message: str) -> None:
        self._logger.warning(message)

    def error(self, message: str) -> None:
        self._logger.error(message)


##################################################################################
# Data loading - Loads the basket CSV and validates its structure.
##################################################################################
class DataLoader:

    def __init__(self, logger: ActivityLogger):
        self.logger = logger

    def load(self, path: str) -> pd.DataFrame:
        if not os.path.exists(path):
            raise FileNotFoundError(f"Dataset not found: {path}")
        
        df = pd.read_csv(path, dtype=str, keep_default_na=True)
        df.columns = [c.strip() for c in df.columns]
        
        self.validate_columns(df)
        self.logger.info(f"Loaded {len(df)} rows from {path}")
        return df

    @staticmethod
    def validate_columns(df: pd.DataFrame) -> None:
        missing = [c for c in ("Member_number", "Date", "itemDescription") if c not in df.columns]
        if missing:
            raise ValueError(f"Dataset is missing required column(s): {missing}")

##################################################################################
# Cleaning report
##################################################################################

@dataclass
class CleaningReport:
    rows_in: int = 0
    missing_values: dict = field(default_factory=dict)
    rows_dropped_missing: int = 0
    invalid_member_numbers: int = 0
    invalid_dates: int = 0
    names_trimmed: int = 0
    names_case_changed: int = 0
    item_variants_merged: dict = field(default_factory=dict)
    exact_duplicate_rows: int = 0
    rows_out: int = 0
    baskets: int = 0

    def as_text(self):
        lines = [
            "DATA CLEANING REPORT",
            "-" * 40,
            f"Rows loaded                     : {self.rows_in}",
            f"Missing values per column       : {self.missing_values}",
            f"Rows dropped (missing values)   : {self.rows_dropped_missing}",
            f"Rows dropped (invalid member no): {self.invalid_member_numbers}",
            f"Rows dropped (invalid dates)    : {self.invalid_dates}",
            f"Item names with extra spaces    : {self.names_trimmed}",
            f"Item names re-cased (lowercase) : {self.names_case_changed}",
            f"Item name variants merged       : {len(self.item_variants_merged)}",
            f"Exact duplicate rows found      : {self.exact_duplicate_rows}",
            f"Basket lines after cleaning     : {self.rows_out}",
            f"Baskets (member + date)         : {self.baskets}",
        ]
        if self.item_variants_merged:
            lines.append("Merged variants (raw -> clean)  :")
            for raw, clean in list(self.item_variants_merged.items())[:15]:
                lines.append(f"    '{raw}' -> '{clean}'")
        return "\n".join(lines)

##################################################################################
# Data cleaner
##################################################################################
class DataCleaner:

    def __init__(self, logger: ActivityLogger, date_format: str = "%d-%m-%Y"):
        self.logger = logger
        self.date_format = date_format
        self.report = CleaningReport()

    @staticmethod
    def standardise_item(name: str) -> str:
        return re.sub(r"\s+", " ", str(name)).strip().lower()

    def parse_dates(self, series: pd.Series) -> pd.Series:

        
        parsed = pd.to_datetime(series.str.strip(), format=self.date_format, errors="coerce")
        for format in ("%Y-%m-%d", "%d/%m/%Y", "%d.%m.%Y"):
            mask = parsed.isna() & series.notna()
            if not mask.any():
                break
            parsed.loc[mask] = pd.to_datetime(series[mask].str.strip(), format=format, errors="coerce")
        return parsed

    def clean(self, raw: pd.DataFrame) -> pd.DataFrame:
        rep = CleaningReport(rows_in=len(raw))
        df = raw[["Member_number", "Date", "itemDescription"]].copy()

        #Missing values (blank strings are treated as missing)
        df = df.replace(r"^\s*$", pd.NA, regex=True)
        rep.missing_values = {
            c: int(v) for c, v in df.isna().sum().items()
            }
        before = len(df)
        df = df.dropna()
        rep.rows_dropped_missing = before - len(df)

        #Member numbers must be positive integers
        members = pd.to_numeric(df["Member_number"].str.strip(), errors="coerce")
        valid = members.notna() & (members > 0) & (members % 1 == 0)
        rep.invalid_member_numbers = int((~valid).sum())
        df = df[valid].copy()
        df["Member_number"] = members[valid].astype(int)

        #invalid dates removed
        df["Date"] = self.parse_dates(df["Date"])
        rep.invalid_dates = int(df["Date"].isna().sum())
        df = df.dropna(subset=["Date"])

        #Item names: detect and fix inconsistent formatting
        raw_items = df["itemDescription"].astype(str)
        rep.names_trimmed = int((raw_items != raw_items.str.strip()).sum())
        rep.names_case_changed = int((raw_items.str.strip() != raw_items.str.strip().str.lower()).sum())
        clean_items = raw_items.map(self.standardise_item)
        rep.item_variants_merged = {r: c for r, c in zip(raw_items.unique(), map(self.standardise_item, raw_items.unique())) if r != c}
        df["itemDescription"] = clean_items

        #Repeat purchases: identical member + date + item rows are merged into
        key = ["Member_number", "Date", "itemDescription"]
        rep.exact_duplicate_rows = int(df.duplicated(subset=key).sum())
        df = df.groupby(key, as_index=False).size().rename(columns={"size": "quantity"})

        #Basket / transaction identifier = member + date
        df["transaction_id"] = df["Member_number"].astype(str) + "_" + df["Date"].dt.strftime("%Y%m%d")

        df = df.sort_values(["Date", "Member_number", "itemDescription"]).reset_index(drop=True)

        rep.rows_out = len(df)
        rep.baskets = df["transaction_id"].nunique()
        self.report = rep
        self.logger.info(f"Cleaning complete: {rep.rows_in} -> {rep.rows_out} rows, {rep.baskets} baskets")
        return df

    @staticmethod
    def group_baskets(df: pd.DataFrame) -> pd.Series:
        """Group items bought by the same member on the same date into a basket (set of items)."""
        return df.groupby("transaction_id")["itemDescription"].agg(lambda s: frozenset(s))

##################################################################################
# Database
##################################################################################
class DatabaseManager:

    def __init__(self, db_path: str, logger: ActivityLogger):
        self.db_path = db_path
        self.logger = logger
        self.conn = sqlite3.connect(db_path)
        self.conn.row_factory = sqlite3.Row
        self.conn.execute("PRAGMA foreign_keys = ON")

    def create_schema(self) -> None:
        self.conn.executescript(SCHEMA_SQL)
        self.conn.commit()

    def reset(self) -> None:
        self.conn.executescript(
            "DROP VIEW IF EXISTS v_basket_lines;"
            "DROP TABLE IF EXISTS basket_items;"
            "DROP TABLE IF EXISTS transactions;" 
            "DROP TABLE IF EXISTS items;"
            "DROP TABLE IF EXISTS members;"
        )
        self.create_schema()

    def is_populated(self) -> bool:
        try:
            return self.conn.execute("SELECT COUNT(*) FROM basket_items").fetchone()[0] > 0
        except sqlite3.OperationalError:
            return False

    def load_dataframe(self, df: pd.DataFrame) -> None:
        self.reset()
        cur = self.conn.cursor()
        try:
            cur.executemany("INSERT INTO members(member_id) VALUES (?)", [(int(m),) for m in sorted(df["Member_number"].unique())])
            cur.executemany("INSERT INTO items(item_name) VALUES (?)", [(i,) for i in sorted(df["itemDescription"].unique())])
            item_ids = {r["item_name"]: r["item_id"] for r in cur.execute("SELECT item_id, item_name FROM items")}
            trans = df[["transaction_id", "Member_number", "Date"]].drop_duplicates("transaction_id")
            cur.executemany(
                "INSERT INTO transactions(transaction_id, member_id, txn_date) VALUES (?,?,?)",
                [(t, int(m), d.strftime("%Y-%m-%d")) for t, m, d in trans.itertuples(index=False)],
            )
            cur.executemany(
                "INSERT INTO basket_items(transaction_id, item_id, quantity) VALUES (?,?,?)",
                [(t, item_ids[i], int(q)) for t, i, q in
                 df[["transaction_id", "itemDescription", "quantity"]].itertuples(index=False)],
            )
            self.conn.commit()
        except sqlite3.Error:
            self.conn.rollback()
            raise
        self.logger.info(f"Database loaded: {len(df)} basket lines into {self.db_path}")

    def query_df(self, sql: str, params: Iterable = ()) -> pd.DataFrame:
        return pd.read_sql_query(sql, self.conn, params=list(params))

    def run_read_only(self, sql: str) -> pd.DataFrame:
        """Run a user-supplied query, allowing only a single SELECT/WITH statement."""
        stripped = sql.strip().rstrip(";")
        if not re.match(r"^(select|with)\b", stripped, re.IGNORECASE) or ";" in stripped:
            raise ValueError("Only a single SELECT (or WITH ... SELECT) statement is allowed.")
        return self.query_df(stripped)

    def close(self) -> None:
        self.conn.close()

##################################################################################
# Basket repository - All create/read/update/delete operations and parameterised searches.
##################################################################################
class BasketRepository:

    def __init__(self, db: DatabaseManager, logger: ActivityLogger):
        self.db = db
        self.conn = db.conn
        self.logger = logger

    def _get_or_create_item(self, item_name: str) -> int:
        name = DataCleaner.standardise_item(item_name)
        row = self.conn.execute("SELECT item_id FROM items WHERE item_name = ?", (name,)).fetchone()
        if row:
            return row["item_id"]
        return self.conn.execute("INSERT INTO items(item_name) VALUES (?)", (name,)).lastrowid

    @staticmethod
    def make_transaction_id(member_id: int, txn_date: date) -> str:
        return f"{member_id}_{txn_date.strftime('%Y%m%d')}"

    def add_basket_item(self, member_id: int, txn_date: date, item_name: str, quantity: int = 1) -> str:
        if quantity < 1:
            raise ValueError("Quantity must be at least 1")
        txn_id = self.make_transaction_id(member_id, txn_date)
        with self.conn:
            self.conn.execute("INSERT OR IGNORE INTO members(member_id) VALUES (?)", (member_id,))
            self.conn.execute(
                "INSERT OR IGNORE INTO transactions(transaction_id, member_id, txn_date) VALUES (?,?,?)",
                (txn_id, member_id, txn_date.isoformat()))
            item_id = self._get_or_create_item(item_name)
            self.conn.execute(
                """INSERT INTO basket_items(transaction_id, item_id, quantity) VALUES (?,?,?)
                   ON CONFLICT(transaction_id, item_id) DO UPDATE SET quantity = quantity + excluded.quantity""",
                (txn_id, item_id, quantity))
        self.logger.info(f"CREATE basket item: {txn_id} + '{item_name}' x{quantity}")
        return txn_id

    def get_basket(self, transaction_id: str) -> pd.DataFrame:
        return self.db.query_df("SELECT * FROM v_basket_lines WHERE transaction_id = ? ORDER BY item_name",
                                (transaction_id,))

    def get_records(self, limit: int = 20, offset: int = 0) -> pd.DataFrame:
        return self.db.query_df(
            "SELECT * FROM v_basket_lines ORDER BY txn_date, member_id, item_name LIMIT ? OFFSET ?",
            (limit, offset))

    def search_by_member(self, member_id: int) -> pd.DataFrame:
        return self.filter(member_id=member_id)

    def search_by_item(self, item_name: str) -> pd.DataFrame:
        return self.filter(item=item_name)

    def search_by_date(self, d: date) -> pd.DataFrame:
        return self.filter(start_date=d, end_date=d)

    def search_by_date_range(self, start: date, end: date) -> pd.DataFrame:
        return self.filter(start_date=start, end_date=end)

    def filter(self, member_id: int | None = None, item: str | None = None,
               start_date: date | None = None, end_date: date | None = None,
               year: int | None = None, month: int | None = None,
               min_basket_size: int | None = None, max_basket_size: int | None = None,
               min_item_frequency: int | None = None, limit: int | None = None) -> pd.DataFrame:


        #injection prevention: cant be string concatted
        where, params = [], []
        if member_id is not None:
            where.append("v.member_id = ?"); params.append(member_id)
        if item:
            where.append("v.item_name LIKE ?"); params.append(f"%{DataCleaner.standardise_item(item)}%")
        if start_date:
            where.append("v.txn_date >= ?"); params.append(start_date.isoformat())
        if end_date:
            where.append("v.txn_date <= ?"); params.append(end_date.isoformat())
        if year:
            where.append("CAST(strftime('%Y', v.txn_date) AS INTEGER) = ?"); params.append(year)
        if month:
            where.append("CAST(strftime('%m', v.txn_date) AS INTEGER) = ?"); params.append(month)
        if min_basket_size is not None:
            where.append("bs.basket_size >= ?"); params.append(min_basket_size)
        if max_basket_size is not None:
            where.append("bs.basket_size <= ?"); params.append(max_basket_size)
        if min_item_frequency is not None:
            where.append("f.item_baskets >= ?"); params.append(min_item_frequency)
        sql = """
            WITH bs AS (SELECT transaction_id, COUNT(*) AS basket_size
                        FROM basket_items GROUP BY transaction_id),
                 f  AS (SELECT item_name, COUNT(*) AS item_baskets
                        FROM v_basket_lines GROUP BY item_name)
            SELECT v.basket_item_id, v.transaction_id, v.member_id, v.txn_date,
                   v.item_name, v.quantity, bs.basket_size, f.item_baskets
            FROM v_basket_lines v
            JOIN bs ON bs.transaction_id = v.transaction_id
            JOIN f  ON f.item_name = v.item_name
        """
        if where:
            sql += " WHERE " + " AND ".join(where)
        sql += " ORDER BY v.txn_date, v.member_id, v.item_name"
        if limit:
            sql += " LIMIT ?"; params.append(limit)
        return self.db.query_df(sql, params)

    #---------- UPDATE -----------
    def update_quantity(self, basket_item_id: int, quantity: int) -> bool:
        if quantity < 1:
            raise ValueError("Quantity must be at least 1 (use delete to remove an item)")
        with self.conn:
            cur = self.conn.execute("UPDATE basket_items SET quantity = ? WHERE basket_item_id = ?",
                                    (quantity, basket_item_id))
        self.logger.info(f"UPDATE quantity: basket_item {basket_item_id} -> {quantity}")
        return cur.rowcount == 1

    def update_item(self, basket_item_id: int, new_item_name: str) -> bool:
        """Correct the item on a basket line (e.g. a mis-keyed product)."""
        with self.conn:
            item_id = self._get_or_create_item(new_item_name)
            cur = self.conn.execute("UPDATE basket_items SET item_id = ? WHERE basket_item_id = ?",
                                    (item_id, basket_item_id))
        self.logger.info(f"UPDATE item: basket_item {basket_item_id} -> '{new_item_name}'")
        return cur.rowcount == 1

    def rename_item(self, old_name: str, new_name: str) -> bool:
        with self.conn:
            cur = self.conn.execute("UPDATE items SET item_name = ? WHERE item_name = ?",
                                    (DataCleaner.standardise_item(new_name), DataCleaner.standardise_item(old_name)))
        self.logger.info(f"UPDATE item name: '{old_name}' -> '{new_name}'")
        return cur.rowcount == 1

    def delete_basket_item(self, basket_item_id: int) -> bool:
        with self.conn:
            row = self.conn.execute("SELECT transaction_id FROM basket_items WHERE basket_item_id = ?",
                                    (basket_item_id,)).fetchone()
            if not row:
                return False
            self.conn.execute("DELETE FROM basket_items WHERE basket_item_id = ?", (basket_item_id,))
            # remove the basket header if it is now empty
            self.conn.execute("""DELETE FROM transactions WHERE transaction_id = ?
                                 AND NOT EXISTS (SELECT 1 FROM basket_items WHERE transaction_id = ?)""",
                              (row["transaction_id"], row["transaction_id"]))
        self.logger.info(f"DELETE basket item {basket_item_id}")
        return True

    def delete_transaction(self, transaction_id: str) -> bool:
        with self.conn:  # basket_items removed by ON DELETE CASCADE
            cur = self.conn.execute("DELETE FROM transactions WHERE transaction_id = ?", (transaction_id,))
        self.logger.info(f"DELETE transaction {transaction_id}")
        return cur.rowcount == 1

    def all_baskets(self) -> dict[str, frozenset]:
        """Return {transaction_id: frozenset(items)} - the input for the graph."""
        baskets: dict[str, set] = {}
        for t, i in self.conn.execute(
                "SELECT bi.transaction_id, i.item_name FROM basket_items bi JOIN items i USING(item_id)"):
            baskets.setdefault(t, set()).add(i)
        return {k: frozenset(v) for k, v in baskets.items()}

##################################################################################
# Analytics
##################################################################################
class BasketAnalytics:
    """Summary statistics and behavioural insights using SQL and pandas."""

    PROMPTS = {
        "Top 5 items by number of baskets": """
            SELECT i.item_name, COUNT(*) AS baskets, SUM(bi.quantity) AS units
            FROM basket_items bi JOIN items i USING(item_id)
            GROUP BY i.item_name ORDER BY baskets DESC LIMIT 5""",
        "Monthly baskets and unique members": """
            SELECT strftime('%Y-%m', txn_date) AS month, COUNT(*) AS baskets,
                   COUNT(DISTINCT member_id) AS active_members
            FROM transactions GROUP BY month ORDER BY month""",
        "Top 5 most active members": """
            SELECT t.member_id, COUNT(DISTINCT t.transaction_id) AS baskets,
                   SUM(bi.quantity) AS items_bought
            FROM transactions t JOIN basket_items bi USING(transaction_id)
            GROUP BY t.member_id ORDER BY baskets DESC, items_bought DESC LIMIT 5""",
        "Basket size distribution": """
            SELECT basket_size, COUNT(*) AS baskets FROM
              (SELECT transaction_id, COUNT(*) AS basket_size FROM basket_items GROUP BY transaction_id)
            GROUP BY basket_size ORDER BY basket_size""",
        "Top 5 item pairs bought together": """
            SELECT ia.item_name AS item_a, ib.item_name AS item_b, COUNT(*) AS together
            FROM basket_items a
            JOIN basket_items b ON a.transaction_id = b.transaction_id AND a.item_id < b.item_id
            JOIN items ia ON ia.item_id = a.item_id JOIN items ib ON ib.item_id = b.item_id
            GROUP BY a.item_id, b.item_id ORDER BY together DESC LIMIT 5""",
        "Day-of-week activity": """
            SELECT CASE strftime('%w', txn_date) WHEN '0' THEN 'Sun' WHEN '1' THEN 'Mon'
                   WHEN '2' THEN 'Tue' WHEN '3' THEN 'Wed' WHEN '4' THEN 'Thu'
                   WHEN '5' THEN 'Fri' ELSE 'Sat' END AS weekday, COUNT(*) AS baskets
            FROM transactions GROUP BY strftime('%w', txn_date) ORDER BY strftime('%w', txn_date)""",
    }

    def __init__(self, db: DatabaseManager):
        self.db = db

    def summary(self) -> dict:
        q = self.db.conn.execute
        return {
            "total_records (incl. repeats)": q("SELECT COALESCE(SUM(quantity),0) FROM basket_items").fetchone()[0],
            "basket_lines (unique member-date-item)": q("SELECT COUNT(*) FROM basket_items").fetchone()[0],
            "unique_members": q("SELECT COUNT(*) FROM members").fetchone()[0],
            "unique_items": q("SELECT COUNT(*) FROM items").fetchone()[0],
            "baskets/transactions": q("SELECT COUNT(*) FROM transactions").fetchone()[0],
            "first_date": q("SELECT MIN(txn_date) FROM transactions").fetchone()[0],
            "last_date": q("SELECT MAX(txn_date) FROM transactions").fetchone()[0],
        }

    def item_frequency(self, ascending: bool = False, n: int = 10) -> pd.DataFrame:
        order = "ASC" if ascending else "DESC"
        return self.db.query_df(f"""
            SELECT i.item_name, COUNT(*) AS baskets, SUM(bi.quantity) AS units,
                   ROUND(100.0 * COUNT(*) / (SELECT COUNT(*) FROM transactions), 2) AS support_pct
            FROM basket_items bi JOIN items i USING(item_id)
            GROUP BY i.item_name ORDER BY baskets {order}, i.item_name LIMIT ?""", (n,))

    def member_activity(self, n: int = 5) -> pd.DataFrame:
        return self.db.query_df(self.PROMPTS["Top 5 most active members"].replace("LIMIT 5", "LIMIT ?"), (n,))

    def purchases_per_member(self) -> pd.DataFrame:
        df = self.db.query_df("""
            SELECT t.member_id, COUNT(DISTINCT t.transaction_id) AS baskets, SUM(bi.quantity) AS items_bought
            FROM transactions t JOIN basket_items bi USING(transaction_id) GROUP BY t.member_id""")
        return df

    def activity_over_time(self, freq: str = "month") -> pd.DataFrame:
        fmt = {"day": "%Y-%m-%d", "month": "%Y-%m", "year": "%Y"}[freq]
        return self.db.query_df(f"""
            SELECT strftime('{fmt}', t.txn_date) AS period, COUNT(DISTINCT t.transaction_id) AS baskets,
                   SUM(bi.quantity) AS items, COUNT(DISTINCT t.member_id) AS active_members
            FROM transactions t JOIN basket_items bi USING(transaction_id)
            GROUP BY period ORDER BY period""")

    def basket_sizes(self) -> pd.Series:
        df = self.db.query_df("SELECT transaction_id, COUNT(*) AS size FROM basket_items GROUP BY transaction_id")
        return df["size"]

    def basket_size_stats(self) -> dict:
        s = self.basket_sizes()
        return {"mean": round(float(s.mean()), 2), "median": float(s.median()), "min": int(s.min()),
                "max": int(s.max()), "std": round(float(s.std()), 2),
                "share_of_baskets_with_2_items_%": round(100 * float((s == 2).mean()), 1)}

    def common_pairs(self, n: int = 5) -> pd.DataFrame:
        return self.db.query_df(self.PROMPTS["Top 5 item pairs bought together"].replace("LIMIT 5", "LIMIT ?"), (n,))

    def repeat_purchases(self, n: int = 5) -> pd.DataFrame:
        """Items most often re-bought by the same member on different dates."""
        return self.db.query_df("""
            SELECT item_name, COUNT(*) AS repeat_members, SUM(times) AS total_purchases FROM (
                SELECT v.member_id, v.item_name, COUNT(DISTINCT v.txn_date) AS times
                FROM v_basket_lines v GROUP BY v.member_id, v.item_name HAVING times > 1)
            GROUP BY item_name ORDER BY repeat_members DESC LIMIT ?""", (n,))

    def member_profile(self, member_id: int) -> dict:
        df = self.db.query_df("SELECT * FROM v_basket_lines WHERE member_id = ?", (member_id,))
        if df.empty:
            return {}
        return {
            "member_id": member_id,
            "baskets": df["transaction_id"].nunique(),
            "items_bought": int(df["quantity"].sum()),
            "distinct_items": df["item_name"].nunique(),
            "first_visit": df["txn_date"].min(),
            "last_visit": df["txn_date"].max(),
            "favourite_items": df.groupby("item_name")["quantity"].sum().nlargest(5).to_dict(),
        }

##################################################################################
# Co-occurance graph
##################################################################################
class ItemCoOccurrenceGraph:

    def __init__(self):
        self.adj: dict[str, dict[str, int]] = {}
        self.support: dict[str, int] = {}
        self.n_baskets = 0

    def add_basket(self, items: Iterable[str]) -> None:
        unique = sorted(set(items))
        if not unique:
            return
        self.n_baskets += 1
        for item in unique:
            self.support[item] = self.support.get(item, 0) + 1
            self.adj.setdefault(item, {})
        for a, b in combinations(unique, 2):
            self.adj[a][b] = self.adj[a].get(b, 0) + 1
            self.adj[b][a] = self.adj[b].get(a, 0) + 1

    @classmethod
    def from_baskets(cls, baskets: Iterable[Iterable[str]]) -> "ItemCoOccurrenceGraph":
        g = cls()
        for basket in baskets:
            g.add_basket(basket)
        return g

    # --- basic properties ---
    def num_nodes(self):
        return len(self.adj)


    def num_edges(self):
        return sum(len(n) for n in self.adj.values()) // 2

    def weight(self, a: str, b: str) -> int:
        return self.adj.get(a, {}).get(b, 0)

    def neighbours(self, item: str, min_weight: int = 1) -> dict[str, int]:
        return {n: w for n, w in self.adj.get(item, {}).items() if w >= min_weight}

    def degree(self, item: str) -> int:
        return len(self.adj.get(item, {}))

    def weighted_degree(self, item: str) -> int:
        return sum(self.adj.get(item, {}).values())

    def edges(self, min_weight: int = 1):
        for a, nbrs in self.adj.items():
            for b, w in nbrs.items():
                if a < b and w >= min_weight:
                    yield a, b, w


class AlgorithmService:

    def __init__(self, graph: ItemCoOccurrenceGraph):
        self.g = graph

    def recommend(self, item: str, k: int = 5, min_support: int = 2) -> pd.DataFrame:
        item = DataCleaner.standardise_item(item)
        if item not in self.g.adj:
            raise KeyError(f"Item '{item}' not found in graph")
        sup_a = self.g.support[item]
        n = self.g.n_baskets
        candidates = []
        for other, together in self.g.adj[item].items():
            if together < min_support:
                continue
            confidence = together / sup_a                  # P(other | item)
            lift = confidence / (self.g.support[other] / n)  # >1 means positive association
            candidates.append((together, round(confidence, 4), round(lift, 3), other))
        top = heapq.nlargest(k, candidates, key=lambda c: (c[0], c[2]))
        return pd.DataFrame([{"if_bought": item, "also_bought": o, "baskets_together": t,
                              "confidence": c, "lift": l} for t, c, l, o in top])

    def top_pairs(self, k: int = 10) -> pd.DataFrame:
        top = heapq.nlargest(k, ((w, a, b) for a, b, w in self.g.edges()))
        return pd.DataFrame([{"item_a": a, "item_b": b, "baskets_together": w} for w, a, b in top])

##################################################################################
# Visualisation service - Matplotlib charts AI USE HERE ~ David
##################################################################################
class VisualisationService:

    def __init__(self, output_dir: str, logger: ActivityLogger):
        self.output_dir = output_dir
        self.logger = logger
        os.makedirs(output_dir, exist_ok=True)

    def _save(self, fig, name: str) -> str:
        path = os.path.join(self.output_dir, name)
        fig.tight_layout()
        fig.savefig(path, dpi=150)
        plt.close(fig)
        self.logger.info(f"Chart saved: {path}")
        return path

    def top_items_bar(self, df: pd.DataFrame) -> str:
        fig, ax = plt.subplots(figsize=(9, 5))
        d = df.sort_values("baskets")
        ax.barh(d["item_name"], d["baskets"], color="#2a6f97")
        ax.set_xlabel("Number of baskets containing item")
        ax.set_title(f"Top {len(df)} most frequently purchased items")
        for y, v in enumerate(d["baskets"]):
            ax.text(v, y, f" {v:,}", va="center", fontsize=8)
        return self._save(fig, "01_top_items.png")

    def baskets_over_time(self, df: pd.DataFrame) -> str:
        fig, ax = plt.subplots(figsize=(10, 4.5))
        ax.plot(df["period"], df["baskets"], marker="o", color="#2a6f97", label="Baskets")
        ax.plot(df["period"], df["active_members"], marker="s", color="#e07a5f", label="Active members")
        ax.set_title("Monthly basket activity")
        ax.set_ylabel("Count")
        ax.legend()
        ax.grid(alpha=0.3)
        plt.setp(ax.get_xticklabels(), rotation=60, ha="right", fontsize=8)
        return self._save(fig, "02_monthly_baskets.png")

    def active_members_bar(self, df: pd.DataFrame) -> str:
        fig, ax = plt.subplots(figsize=(9, 5))
        labels = df["member_id"].astype(str)
        ax.bar(labels, df["baskets"], color="#3d9970")
        ax.set_xlabel("Member number")
        ax.set_ylabel("Number of baskets")
        ax.set_title(f"Top {len(df)} most active members")
        plt.setp(ax.get_xticklabels(), rotation=45)
        return self._save(fig, "03_active_members.png")

    def basket_size_hist(self, sizes: pd.Series) -> str:
        fig, ax = plt.subplots(figsize=(8, 4.5))
        bins = range(int(sizes.min()), int(sizes.max()) + 2)
        ax.hist(sizes, bins=bins, align="left", rwidth=0.85, color="#6c5b7b")
        ax.set_xticks(list(bins)[:-1])
        ax.set_xlabel("Distinct items in basket")
        ax.set_ylabel("Number of baskets")
        ax.set_title(f"Basket size distribution (mean {sizes.mean():.2f})")
        return self._save(fig, "04_basket_sizes.png")

    def cooccurrence_network(self, graph: ItemCoOccurrenceGraph, top_n_items: int = 15,
                             min_weight: int = 10) -> str:
        import math
        nodes = [i for _, i in heapq.nlargest(top_n_items, ((graph.support[i], i) for i in graph.adj))]
        pos = {n: (math.cos(2 * math.pi * k / len(nodes)), math.sin(2 * math.pi * k / len(nodes)))
               for k, n in enumerate(nodes)}
        edges = [(a, b, graph.weight(a, b)) for a, b in combinations(nodes, 2) if graph.weight(a, b) >= min_weight]
        max_w = max((w for *_, w in edges), default=1)
        fig, ax = plt.subplots(figsize=(10, 10))
        for a, b, w in edges:
            ax.plot([pos[a][0], pos[b][0]], [pos[a][1], pos[b][1]], color="#2a6f97",
                    alpha=0.15 + 0.7 * w / max_w, linewidth=0.5 + 5 * w / max_w, zorder=1)
        max_s = max(graph.support[n] for n in nodes)
        for n in nodes:
            x, y = pos[n]
            ax.scatter(x, y, s=300 + 2500 * graph.support[n] / max_s, color="#e07a5f", zorder=2, edgecolor="white")
            ax.text(x * 1.27, y * 1.22, n, ha="center", va="center", fontsize=9)
        ax.set_title(f"Item co-occurrence graph (top {len(nodes)} items, edges >= {min_weight} shared baskets)")
        ax.set_xlim(-1.5, 1.5); ax.set_ylim(-1.5, 1.5); ax.axis("off")
        return self._save(fig, "05_cooccurrence_graph.png")

    def weekday_bar(self, df: pd.DataFrame) -> str:
        fig, ax = plt.subplots(figsize=(7, 4))
        ax.bar(df["weekday"], df["baskets"], color="#f2a541")
        ax.set_title("Baskets by day of week"); ax.set_ylabel("Number of baskets")
        return self._save(fig, "06_weekday_activity.png")


##################################################################################
# Exporter - Exports data frames to CSV and multi-sheet Excel reports.
##################################################################################
class ReportExporter:

    def __init__(self, output_dir: str, logger: ActivityLogger):
        self.output_dir = output_dir
        self.logger = logger
        os.makedirs(output_dir, exist_ok=True)

    def to_csv(self, df: pd.DataFrame, filename: str) -> str:
        path = os.path.join(self.output_dir, filename)
        df.to_csv(path, index=False)
        self.logger.info(f"Exported {len(df)} rows to {path}")
        return path

    def to_excel(self, sheets: dict[str, pd.DataFrame], filename: str = "basket_report.xlsx") -> str:
        path = os.path.join(self.output_dir, filename)
        try:
            with pd.ExcelWriter(path, engine="openpyxl") as writer:
                for name, df in sheets.items():
                    df.to_excel(writer, sheet_name=name[:31], index=False)
        except ImportError:  # openpyxl not installed -> one CSV per sheet
            for name, df in sheets.items():
                self.to_csv(df, f"report_{re.sub(r'\\W+', '_', name)}.csv")
            return self.output_dir
        self.logger.info(f"Excel report written to {path}")
        return path


##################################################################################
# Input validation - Parses and validates user input; raises ValueError with a helpful message.
##################################################################################
class InputValidator:

    @staticmethod
    def parse_int(text: str, name: str = "value", minimum: int | None = None,
                  maximum: int | None = None) -> int:
        try:
            value = int(str(text).strip())
        except ValueError:
            raise ValueError(f"{name} must be a whole number") from None
        if minimum is not None and value < minimum:
            raise ValueError(f"{name} must be >= {minimum}")
        if maximum is not None and value > maximum:
            raise ValueError(f"{name} must be <= {maximum}")
        return value

    @staticmethod
    def parse_date(text: str) -> date:
        text = str(text).strip()
        for fmt in ("%Y-%m-%d", "%d-%m-%Y", "%d/%m/%Y"):
            try:
                return datetime.strptime(text, fmt).date()
            except ValueError:
                continue
        raise ValueError("Date must be in YYYY-MM-DD or DD-MM-YYYY format")

    @staticmethod
    def parse_item(text: str) -> str:
        item = DataCleaner.standardise_item(text)
        if not item or len(item) > 100:
            raise ValueError("Item description must be 1-100 characters")
        return item


##################################################################################
# Basket system - Wires all components together; used by the UI
##################################################################################
class BasketManager:

    def __init__(self, config: AppConfig):
        self.config = config
        os.makedirs(config.output_dir, exist_ok=True)
        self.logger = ActivityLogger(config.log_path)
        self.loader = DataLoader(self.logger)
        self.cleaner = DataCleaner(self.logger, config.date_format)
        self.db = DatabaseManager(config.db_path, self.logger)
        self.db.create_schema()
        self.repo = BasketRepository(self.db, self.logger)
        self.analytics = BasketAnalytics(self.db)
        self.visual = VisualisationService(config.output_dir, self.logger)
        self.exporter = ReportExporter(config.output_dir, self.logger)
        self._graph: ItemCoOccurrenceGraph | None = None
        self.clean_df: pd.DataFrame | None = None

    def load_dataset(self, path: str | None = None) -> CleaningReport:
        raw = self.loader.load(path or self.config.data_path)
        self.clean_df = self.cleaner.clean(raw)
        self.db.load_dataframe(self.clean_df)
        self._graph = None
        return self.cleaner.report

  
    def graph(self):
        if self._graph is None:
            self._graph = ItemCoOccurrenceGraph.from_baskets(self.repo.all_baskets().values())
            self.logger.info(f"Graph built: {self._graph.num_nodes()} nodes, {self._graph.num_edges()} edges")
        return self._graph

    def invalidate_graph(self) -> None:
        self._graph = None

    def algorithms(self):
        return AlgorithmService(self.graph())

    def generate_all_charts(self) -> list[str]:
        n = self.config.top_n
        return [
            self.visual.top_items_bar(self.analytics.item_frequency(n=n)),
            self.visual.baskets_over_time(self.analytics.activity_over_time("month")),
            self.visual.active_members_bar(self.analytics.member_activity(n)),
            self.visual.basket_size_hist(self.analytics.basket_sizes()),
            self.visual.cooccurrence_network(self.graph(), 15, self.config.min_pair_support),
            self.visual.weekday_bar(self.db.query_df(BasketAnalytics.PROMPTS["Day-of-week activity"])),
        ]

    def export_full_report(self) -> str:
        a, alg = self.analytics, self.algorithms()
        summary = pd.DataFrame(list(a.summary().items()), columns=["metric", "value"])
        sheets = {
            "Summary": summary,
            "Top items": a.item_frequency(n=20),
            "Least items": a.item_frequency(ascending=True, n=20),
            "Active members": a.member_activity(20),
            "Monthly activity": a.activity_over_time("month"),
            "Basket sizes": a.basket_sizes().value_counts().sort_index().rename_axis("size").reset_index(name="baskets"),
            "Item pairs": a.common_pairs(20),
            "Repeat purchases": a.repeat_purchases(20),
            "Strongest pairs": alg.top_pairs(20),
            "Also bought (milk)": alg.recommend("whole milk", 10),
        }
        return self.exporter.to_excel(sheets)

    def export_cleaned_dataset(self) -> str:
        df = self.db.query_df("SELECT * FROM v_basket_lines ORDER BY txn_date, member_id, item_name")
        return self.exporter.to_csv(df, "cleaned_basket_data.csv")

    def export_schema(self) -> str:
        path = os.path.join(self.config.output_dir, "schema.sql")
        with open(path, "w", encoding="utf-8") as fh:
            fh.write(SCHEMA_SQL.strip() + "\n")
        return path


##################################################################################
# UI layer - Menu-driven CLI. Every action is wrapped so invalid input never crashes the app.
##################################################################################
class UserInterface:

    MENU = """
================ Supermarket Basket Analytics ================
 1. Load / refresh dataset (clean + store in database)
 2. View cleaned records (paged)
 3. Dataset summary statistics
 4. Item popularity (most / least frequent)
 5. Member activity (most active / member profile)
 6. Basket activity over time & basket size analysis
 7. Common item combinations & repeat purchases
 8. Filter basket data (member, item, dates, month, year, size...)
 9. Run SQL query (examples or your own SELECT)
10. CRUD: add / update / delete basket records
11. Graph algorithm: 'Recommended since you bought X...'
12. Graph algorithm: strongest item pairs
13. Generate all charts
14. Export (filtered CSV, cleaned dataset, Excel report, schema)
 0. Exit
==============================================================="""

    def __init__(self, system: BasketManager):
        self.s = system
        self.v = InputValidator
        self.last_filtered: pd.DataFrame | None = None

    # ----- helpers -----
    @staticmethod
    def show(df: pd.DataFrame, max_rows: int = 30) -> None:
        if df is None or df.empty:
            print("(no results)")
            return
        with pd.option_context("display.max_rows", max_rows, "display.width", 140,
                               "display.max_columns", 20):
            print(df.head(max_rows).to_string(index=False))
            if len(df) > max_rows:
                print(f"... {len(df) - max_rows} more rows ({len(df)} total)")

    @staticmethod
    def ask(prompt: str, default: str = "") -> str:
        value = input(f"{prompt}{f' [{default}]' if default else ''}: ").strip()
        return value or default

    def ask_optional_int(self, prompt: str, **kw) -> int | None:
        text = self.ask(prompt + " (blank = any)")
        return self.v.parse_int(text, prompt, **kw) if text else None

    def ask_optional_date(self, prompt: str) -> date | None:
        text = self.ask(prompt + " (YYYY-MM-DD, blank = any)")
        return self.v.parse_date(text) if text else None

    def require_data(self) -> bool:
        if not self.s.db.is_populated():
            print("No data in the database yet - choose option 1 first.")
            return False
        return True

    # ----- actions -----
    def load(self):
        path = self.ask("CSV path", self.s.config.data_path)
        print(self.s.load_dataset(path).as_text())

    def view_records(self):
        page = 0
        size = self.s.config.page_size
        while True:
            self.show(self.s.repo.get_records(size, page * size))
            cmd = self.ask("[n]ext, [p]revious, [q]uit", "q").lower()
            if cmd == "n":
                page += 1
            elif cmd == "p":
                page = max(0, page - 1)
            else:
                break

    def summary(self):
        for k, v in self.s.analytics.summary().items():
            print(f"  {k:<40} {v}")

    def items(self):
        n = self.v.parse_int(self.ask("How many items, Default: ", str(self.s.config.top_n)), "n", 1, 500)
        print("\nMOST frequently purchased:"); self.show(self.s.analytics.item_frequency(n=n))
        print("\nLEAST frequently purchased:"); self.show(self.s.analytics.item_frequency(ascending=True, n=n))

    def members(self):
        choice = self.ask("[a] most active members, [p] profile of a member, Default: ", "a")
        if choice == "p":
            m = self.v.parse_int(self.ask("Member number, Default: ", "1"), "member", 1)
            profile = self.s.analytics.member_profile(m)
            print(json.dumps(profile, indent=2, default=str) if profile else "Member not found.")
        else:
            n = self.v.parse_int(self.ask("How many members, Default: ", "10"), "n", 1, 500)
            self.show(self.s.analytics.member_activity(n))
            ppm = self.s.analytics.purchases_per_member()
            print(f"\nBaskets per member: mean {ppm['baskets'].mean():.2f}, median {ppm['baskets'].median():.0f}, "
                  f"max {ppm['baskets'].max()}")

    def over_time(self):
        freq = self.ask("Granularity: day / month / year")
        if freq not in ("day", "month", "year"):
            raise ValueError("Choose day, month or year")
        self.show(self.s.analytics.activity_over_time(freq), 40)
        print("\nBasket size statistics:", self.s.analytics.basket_size_stats())

    def combos(self):
        print("Most common item pairs (SQL self-join):"); self.show(self.s.analytics.common_pairs(10))
        print("\nItems most often re-purchased by the same member:"); self.show(self.s.analytics.repeat_purchases(10))

    def filter(self):
        print("Leave any criterion blank to ignore it.")
        kwargs = dict(
            member_id=self.ask_optional_int("Member number, Default: ", minimum=1),
            item=self.ask("Item description contains (blank = any), Default: ", "") or None,
            start_date=self.ask_optional_date("Start date"),
            end_date=self.ask_optional_date("End date"),
            year=self.ask_optional_int("Year, Default: ", minimum=1900, maximum=2100),
            month=self.ask_optional_int("Month (1-12), Default: ", minimum=1, maximum=12),
            min_basket_size=self.ask_optional_int("Minimum basket size, Default: ", minimum=1),
            max_basket_size=self.ask_optional_int("Maximum basket size, Default: ", minimum=1),
            min_item_frequency=self.ask_optional_int("Minimum item frequency (baskets), Default: ", minimum=1),
        )
        if kwargs["start_date"] and kwargs["end_date"] and kwargs["start_date"] > kwargs["end_date"]:
            raise ValueError("Start date is after end date")
        self.last_filtered = self.s.repo.filter(**kwargs)
        self.s.logger.info(f"FILTER {{{', '.join(f'{k}={v}' for k, v in kwargs.items() if v is not None)}}} "
                           f"-> {len(self.last_filtered)} rows")
        self.show(self.last_filtered)
        if not self.last_filtered.empty and self.ask("Export these results to CSV? (y/n)", "n").lower() == "y":
            print("Saved:", self.s.exporter.to_csv(self.last_filtered, "filtered_results.csv"))

    def sql(self):
        names = list(BasketAnalytics.PROMPTS)
        for i, n in enumerate(names, 1):
            print(f"  {i}. {n}")
        print(f"  {len(names) + 1}. Write my own SELECT query")
        c = self.v.parse_int(self.ask("Choice"), "choice", 1, len(names) + 1)
        sql = BasketAnalytics.PROMPTS[names[c - 1]] if c <= len(names) else self.ask("SQL")
        print("\nSQL:", " ".join(sql.split()))
        self.s.logger.info(f"SQL query: {' '.join(sql.split())[:200]}")
        self.show(self.s.db.run_read_only(sql))

    def crud(self):
        op = self.ask("([a]dd item, [v]iew basket, [i]tem update, "
                      "[d]elete line, [x] delete whole basket", "v").lower()
        if op == "a":
            m = self.v.parse_int(self.ask("Member number, Default: ", "1"), "member", 1)
            d = self.v.parse_date(self.ask("Date (YYYY-MM-DD), Default: ", ""))
            it = self.v.parse_item(self.ask("Item description, Default: ", ""))
            q = self.v.parse_int(self.ask("Quantity, Default: ", "1"), "quantity", 1, 1000)
            txn = self.s.repo.add_basket_item(m, d, it, q)
            print(f"Added. Basket {txn}:"); self.show(self.s.repo.get_basket(txn))
        elif op == "v":
            self.show(self.s.repo.get_basket(self.ask("Transaction id (e.g. 1808_20150721), Default: ", "")))
            return
        elif op == "i":
            bid = self.v.parse_int(self.ask("basket_item_id, Default: ", "1"), "id", 1)
            it = self.v.parse_item(self.ask("Correct item description, Default: ", ""))
            print("Updated." if self.s.repo.update_item(bid, it) else "No such basket_item_id.")
        elif op == "d":
            bid = self.v.parse_int(self.ask("basket_item_id, Default: ", "1"), "id", 1)
            if self.ask("Confirm delete (y/n)", "n").lower() == "y":
                print("Deleted." if self.s.repo.delete_basket_item(bid) else "No such basket_item_id.")
        elif op == "x":
            t = self.ask("Transaction id, Default: ", "")
            if self.ask("Delete entire basket - confirm (y/n)", "n").lower() == "y":
                print("Deleted." if self.s.repo.delete_transaction(t) else "No such transaction.")
        else:
            raise ValueError("Unknown option")
        self.s.invalidate_graph()

    def recommend(self):
        item = self.v.parse_item(self.ask("Item, Default: ", "whole milk"))
        k = self.v.parse_int(self.ask("How many suggestions, Default:", "5"), "k", 1, 50)
        print(f"\nCustomers who bought '{item}' also bought (ranked by co-occurrence):")
        self.show(self.s.algorithms().recommend(item, k))

    def graph_algos(self):
        g, alg = self.s.graph(), self.s.algorithms()
        print(f"Graph: {g.num_nodes()} item nodes, {g.num_edges()} edges, built from {g.n_baskets} baskets")
        k = self.v.parse_int(self.ask("How many pairs, Default:", str(self.config_top())), "k", 1, 100)
        print(f"\nTop {k} item pairs bought together:")
        self.show(alg.top_pairs(k))

    def config_top(self) -> int:
        return self.s.config.top_n

    def charts(self):
        for p in self.s.generate_all_charts():
            print("Saved:", p)

    def export(self):
        c = self.ask("[f]iltered results CSV, [c]leaned dataset CSV, [e]xcel report, [s]chema SQL", "e")
        if c == "f":
            if self.last_filtered is None:
                print("Run a filter (option 8) first.")
            else:
                print("Saved:", self.s.exporter.to_csv(self.last_filtered, "filtered_results.csv"))
        elif c == "c":
            print("Saved:", self.s.export_cleaned_dataset())
        elif c == "e":
            print("Saved:", self.s.export_full_report())
        elif c == "s":
            print("Saved:", self.s.export_schema())

    def run(self):
        actions = {"1": self.load, "2": self.view_records, "3": self.summary, "4": self.items,
                   "5": self.members, "6": self.over_time, "7": self.combos, "8": self.filter,
                   "9": self.sql, "10": self.crud, "11": self.recommend, "12": self.graph_algos,
                   "13": self.charts, "14": self.export}
        needs_data = set(actions) - {"1"}
        self.s.logger.info("Session started")
        while True:
            print(self.MENU)
            choice = input("Select an option: ").strip()
            if choice == "0":
                self.s.logger.info("Session ended")
                print("Goodbye.")
                break
            action = actions.get(choice)
            if not action:
                print("Invalid option - enter a number from the menu.")
                continue
            if choice in needs_data and not self.require_data():
                continue
            self.s.logger.info(f"Menu option {choice}: {action.__name__}")
            try:
                action()
            except (ValueError, KeyError, FileNotFoundError, sqlite3.Error, pd.errors.DatabaseError) as exc:
                self.s.logger.warning(f"Option {choice} failed: {exc}")
                print(f"Error: {exc}")
            except (KeyboardInterrupt, EOFError):
                print("\nCancelled.")











##################################################################################
# Unit Tests
##################################################################################
class _TestBase(unittest.TestCase):
    SAMPLE = pd.DataFrame({
        "Member_number": ["1", "1", "1", "1", "2", "2", "3", "3", "", "4", "abc"],
        "Date": ["01-01-2015", "01-01-2015", "01-01-2015", "01-01-2015", "01-01-2015",
                 "01-01-2015", "05-02-2015", "05-02-2015", "05-02-2015", "31-02-2015", "01-01-2015"],
        "itemDescription": ["whole milk", "Whole Milk ", "yogurt", "rolls/buns", "whole milk",
                            "yogurt", "soda", "whole milk", "beef", "beef", "soda"],
    })

    def setUp(self):
        self.logger = ActivityLogger(os.devnull, name="test_logger")
        self.cleaner = DataCleaner(self.logger)
        self.clean = self.cleaner.clean(self.SAMPLE)
        self.db = DatabaseManager(":memory:", self.logger)
        self.db.create_schema()
        self.db.load_dataframe(self.clean)
        self.repo = BasketRepository(self.db, self.logger)

    def tearDown(self):
        self.db.close()

####################################################################################################################################
# loading and cleaning TESTING
####################################################################################################################################
class TestLoaderAndCleaner(_TestBase):
    def test_missing_column_detected(self):
        with self.assertRaises(ValueError):
            DataLoader.validate_columns(pd.DataFrame({"Member_number": [1], "Date": ["x"]}))

    def test_invalid_rows_removed(self):
        rep = self.cleaner.report
        self.assertEqual(rep.rows_dropped_missing, 1)      # blank member number
        self.assertEqual(rep.invalid_member_numbers, 1)    # 'abc'
        self.assertEqual(rep.invalid_dates, 1)             # 31-02-2015

    def test_item_standardisation_and_duplicates_become_quantity(self):
        milk = self.clean[(self.clean.Member_number == 1) & (self.clean.itemDescription == "whole milk")]
        self.assertEqual(len(milk), 1)
        self.assertEqual(int(milk.quantity.iloc[0]), 2)
        self.assertEqual(self.cleaner.report.exact_duplicate_rows, 1)

    def test_quantities_add_up_to_original_rows(self):
        # 8 valid rows in SAMPLE -> merging repeats must not lose any purchases
        self.assertEqual(int(self.clean.quantity.sum()), 8)

    def test_transaction_id_and_grouping(self):
        self.assertIn("1_20150101", set(self.clean.transaction_id))
        baskets = DataCleaner.group_baskets(self.clean)
        self.assertEqual(baskets["1_20150101"], frozenset({"whole milk", "yogurt", "rolls/buns"}))

####################################################################################################################################
# DATABASE TESTING
####################################################################################################################################
class TestDatabaseAndRepository(_TestBase):
    def test_counts(self):
        s = BasketAnalytics(self.db).summary()
        self.assertEqual(s["baskets/transactions"], 3)
        self.assertEqual(s["unique_members"], 3)
        self.assertEqual(s["total_records (incl. repeats)"], 8)

    def test_foreign_key_enforced(self):
        with self.assertRaises(sqlite3.IntegrityError):
            self.db.conn.execute("INSERT INTO basket_items(transaction_id, item_id) VALUES ('nope', 1)")

    def test_filters(self):
        self.assertEqual(len(self.repo.search_by_member(1)), 3)
        self.assertEqual(len(self.repo.search_by_item("whole milk")), 3)
        self.assertEqual(len(self.repo.filter(month=2, year=2015)), 2)
        self.assertEqual(len(self.repo.filter(min_basket_size=3)), 3)

    def test_crud_cycle(self):
        txn = self.repo.add_basket_item(10, date(2015, 3, 1), "Beef", 1)
        self.repo.add_basket_item(10, date(2015, 3, 1), "beef", 2)  # merges into quantity
        basket = self.repo.get_basket(txn)
        self.assertEqual(int(basket.quantity.iloc[0]), 3)
        bid = int(basket.basket_item_id.iloc[0])
        self.assertTrue(self.repo.update_item(bid, "pork"))
        self.assertEqual(self.repo.get_basket(txn).item_name.iloc[0], "pork")
        self.assertTrue(self.repo.delete_basket_item(bid))
        self.assertEqual(self.db.conn.execute(
            "SELECT COUNT(*) FROM transactions WHERE transaction_id=?", (txn,)).fetchone()[0], 0)

    def test_cascade_delete(self):
        self.assertTrue(self.repo.delete_transaction("1_20150101"))
        self.assertEqual(len(self.repo.get_basket("1_20150101")), 0)

    def test_read_only_sql_guard(self):
        with self.assertRaises(ValueError):
            self.db.run_read_only("DELETE FROM items")
        with self.assertRaises(ValueError):
            self.db.run_read_only("SELECT 1; DROP TABLE items")
        self.assertEqual(len(self.db.run_read_only("SELECT * FROM items")), 4)

##################################################################################
# TestGraphAndAlgorithms 
##################################################################################
class TestGraphAndAlgorithms(_TestBase):
    def setUp(self):
        super().setUp()
        self.g = ItemCoOccurrenceGraph.from_baskets(self.repo.all_baskets().values())
        self.alg = AlgorithmService(self.g)

    def test_structure(self):
        self.assertEqual(self.g.n_baskets, 3)
        self.assertEqual(self.g.weight("whole milk", "yogurt"), 2)
        self.assertEqual(self.g.weight("yogurt", "whole milk"), 2)  # undirected
        self.assertEqual(self.g.num_edges(), 4)

    def test_recommend(self):
        rec = self.alg.recommend("whole milk", k=1, min_support=1)
        self.assertEqual(rec.also_bought.iloc[0], "yogurt")
        self.assertAlmostEqual(rec.confidence.iloc[0], 2 / 3, places=3)

    def test_unknown_item(self):
        with self.assertRaises(KeyError):
            self.alg.recommend("caviar")

    def test_top_pairs(self):
        top = self.alg.top_pairs(1)
        self.assertEqual((top.item_a.iloc[0], top.item_b.iloc[0]), ("whole milk", "yogurt"))
        self.assertEqual(top.baskets_together.iloc[0], 2)

    def test_sql_and_graph_agree(self):
        sql_top = BasketAnalytics(self.db).common_pairs(1).together.iloc[0]
        self.assertEqual(sql_top, self.alg.top_pairs(1).baskets_together.iloc[0])

##################################################################################
# Test validator class
##################################################################################
class TestValidator(unittest.TestCase):
    def test_int(self):
        self.assertEqual(InputValidator.parse_int(" 5 "), 5)
        with self.assertRaises(ValueError):
            InputValidator.parse_int("five")
        with self.assertRaises(ValueError):
            InputValidator.parse_int("0", minimum=1)

    def test_date(self):
        self.assertEqual(InputValidator.parse_date("21-07-2015"), date(2015, 7, 21))
        self.assertEqual(InputValidator.parse_date("2015-07-21"), date(2015, 7, 21))
        with self.assertRaises(ValueError):
            InputValidator.parse_date("2015-13-01")


##################################################################################
# Main block
##################################################################################
def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description="Supermarket Basket Data Management and AI-Ready Analytics System")
    parser.add_argument("--config", default="config.json", help="JSON configuration file (optional)")
    parser.add_argument("--data", help="Path to the basket CSV (overrides config)")
    parser.add_argument("--db", help="SQLite database path (overrides config)")
    parser.add_argument("--test", action="store_true", help="Run the unit tests")
    parser.add_argument("--init-config", action="store_true", help="Write a default config.json and exit")
    args = parser.parse_args(argv)

    if args.test:
        suite = unittest.defaultTestLoader.loadTestsFromModule(sys.modules[__name__])
        result = unittest.TextTestRunner(verbosity=2).run(suite)
        return 0 if result.wasSuccessful() else 1

    if args.init_config:
        AppConfig().save(args.config)
        print(f"Default configuration written to {args.config}")
        return 0

    try:
        config = AppConfig.from_file(args.config)
    except (ValueError, json.JSONDecodeError) as exc:
        print(f"Invalid configuration file: {exc}")
        return 1
    if args.data:
        config.data_path = args.data
    if args.db:
        config.db_path = args.db

    system = BasketManager(config)
    try:
        if not system.db.is_populated() and os.path.exists(config.data_path):
            print("Database empty - loading dataset...")
            print(system.load_dataset().as_text())
        UserInterface(system).run()
    except FileNotFoundError as exc:
        print(f"Error: {exc}. Use --data to point to the CSV file.")
        return 1
    finally:
        system.db.close()
    return 0


if __name__ == "__main__":
    sys.exit(main())