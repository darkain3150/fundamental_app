import sqlite3
from pathlib import Path
from datetime import datetime

DB_PATH = Path("db/fundamental.db")

COLUMNS = [
    "currency",
    "currency_strength",
    "cpi",
    "policy_rate",
    "gdp",
    "unemployment_rate",
    "wages",
    "core_cpi",
    "pmi",
    "inflation_expectation",
    "current_stance",
    "theoretical_position",
    "future_outlook",
    "weekly_change_overall",
    "weekly_change_stance",
    "summary",
    "saved_at",
]

def get_connection():
    DB_PATH.parent.mkdir(exist_ok=True)
    return sqlite3.connect(DB_PATH)

def create_table():
    conn = get_connection()
    cur = conn.cursor()

    cur.execute("""
    CREATE TABLE IF NOT EXISTS fundamental_data (
        id INTEGER PRIMARY KEY AUTOINCREMENT,
        currency TEXT NOT NULL,
        currency_strength TEXT,
        cpi TEXT,
        policy_rate TEXT,
        gdp TEXT,
        unemployment_rate TEXT,
        wages TEXT,
        core_cpi TEXT,
        pmi TEXT,
        inflation_expectation TEXT,
        current_stance TEXT,
        theoretical_position TEXT,
        future_outlook TEXT,
        weekly_change_overall TEXT,
        weekly_change_stance TEXT,
        summary TEXT,
        saved_at TEXT NOT NULL
    )
    """)

    conn.commit()
    conn.close()

# -----------------------------
# データ保存
# -----------------------------
def insert_fundamental_data(data: dict):
    conn = get_connection()
    cur = conn.cursor()

    placeholders = ",".join("?" for _ in COLUMNS)
    columns = ",".join(COLUMNS)

    values = [data.get(col) for col in COLUMNS[:-1]]
    values.append(data.get("saved_at") or datetime.now().strftime("%Y-%m-%d"))

    cur.execute(
        f"INSERT INTO fundamental_data ({columns}) VALUES ({placeholders})",
        values
    )

    conn.commit()
    conn.close()

# -----------------------------
# 最新データ取得
# -----------------------------
def get_latest_data(currency: str):
    conn = get_connection()
    cur = conn.cursor()

    cur.execute("""
        SELECT * FROM fundamental_data
        WHERE currency = ?
        ORDER BY saved_at DESC, id DESC
        LIMIT 1
    """, (currency,))

    row = cur.fetchone()
    conn.close()
    return row

# -----------------------------
# 過去データ取得（offset指定）
# -----------------------------
def get_past_data(currency: str, offset: int):
    conn = get_connection()
    cur = conn.cursor()

    cur.execute("""
        SELECT * FROM fundamental_data
        WHERE currency = ?
        ORDER BY saved_at DESC, id DESC
        LIMIT 1 OFFSET ?
    """, (currency, offset))

    row = cur.fetchone()
    conn.close()
    return row

def get_data_count(currency: str):
    conn = get_connection()
    cur = conn.cursor()

    cur.execute("""
        SELECT COUNT(*) FROM fundamental_data
        WHERE currency = ?
    """, (currency,))

    count = cur.fetchone()[0]
    conn.close()
    return count

def create_cfd_table():
    conn = get_connection()
    cur = conn.cursor()

    cur.execute("""
    CREATE TABLE IF NOT EXISTS cfd_data (
        id INTEGER PRIMARY KEY AUTOINCREMENT,
        symbol TEXT NOT NULL,
        net_position TEXT,
        sentiment_extreme TEXT,
        fund_flow TEXT,
        risk_on_off TEXT,
        physical_supply TEXT,
        macro_correlation TEXT,
        market_condition TEXT,
        summary TEXT,
        saved_at TEXT NOT NULL
    )
    """)

    conn.commit()
    conn.close()

def get_latest_cfd(symbol: str):
    conn = get_connection()
    cur = conn.cursor()
    cur.execute("""
        SELECT * FROM cfd_data
        WHERE symbol = ?
        ORDER BY saved_at DESC, id DESC
        LIMIT 1
    """, (symbol,))
    row = cur.fetchone()
    conn.close()
    return row


def get_past_cfd(symbol: str, offset: int):
    conn = get_connection()
    cur = conn.cursor()
    cur.execute("""
        SELECT * FROM cfd_data
        WHERE symbol = ?
        ORDER BY saved_at DESC, id DESC
        LIMIT 1 OFFSET ?
    """, (symbol, offset))
    row = cur.fetchone()
    conn.close()
    return row

def get_cfd_count(symbol: str):
    conn = get_connection()
    cur = conn.cursor()

    cur.execute("""
        SELECT COUNT(*) FROM cfd_data
        WHERE symbol = ?
    """, (symbol,))
    
    count = cur.fetchone()[0]
    conn.close()
    return count

def insert_cfd_data(data: dict):
    conn = get_connection()
    cur = conn.cursor()

    cur.execute("""
        INSERT INTO cfd_data (
            symbol,
            net_position,
            sentiment_extreme,
            fund_flow,
            risk_on_off,
            physical_supply,
            macro_correlation,
            market_condition,
            summary,
            saved_at
        ) VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, datetime('now'))
    """, (
        data["symbol"],
        data["net_position"],
        data["sentiment_extreme"],
        data["fund_flow"],
        data["risk_on_off"],
        data["physical_supply"],
        data["macro_correlation"],
        data["market_condition"],
        data["summary"],
    ))

    conn.commit()
    conn.close()

import sqlite3
from pathlib import Path
from datetime import datetime

DB_PATH = Path("db/fundamental.db")

COLUMNS = [
    "currency",
    "currency_strength",
    "cpi",
    "policy_rate",
    "gdp",
    "unemployment_rate",
    "wages",
    "core_cpi",
    "pmi",
    "inflation_expectation",
    "current_stance",
    "theoretical_position",
    "future_outlook",
    "weekly_change_overall",
    "weekly_change_stance",
    "summary",
    "saved_at",
]

def get_connection():
    DB_PATH.parent.mkdir(exist_ok=True)
    return sqlite3.connect(DB_PATH)

def create_table():
    conn = get_connection()
    cur = conn.cursor()

    cur.execute("""
    CREATE TABLE IF NOT EXISTS fundamental_data (
        id INTEGER PRIMARY KEY AUTOINCREMENT,
        currency TEXT NOT NULL,
        currency_strength TEXT,
        cpi TEXT,
        policy_rate TEXT,
        gdp TEXT,
        unemployment_rate TEXT,
        wages TEXT,
        core_cpi TEXT,
        pmi TEXT,
        inflation_expectation TEXT,
        current_stance TEXT,
        theoretical_position TEXT,
        future_outlook TEXT,
        weekly_change_overall TEXT,
        weekly_change_stance TEXT,
        summary TEXT,
        saved_at TEXT NOT NULL
    )
    """)

    conn.commit()
    conn.close()

# -----------------------------
# データ保存
# -----------------------------
def insert_fundamental_data(data: dict):
    conn = get_connection()
    cur = conn.cursor()

    placeholders = ",".join("?" for _ in COLUMNS)
    columns = ",".join(COLUMNS)

    values = [data.get(col) for col in COLUMNS[:-1]]
    values.append(data.get("saved_at") or datetime.now().strftime("%Y-%m-%d"))

    cur.execute(
        f"INSERT INTO fundamental_data ({columns}) VALUES ({placeholders})",
        values
    )

    conn.commit()
    conn.close()

# -----------------------------
# 最新データ取得
# -----------------------------
def get_latest_data(currency: str):
    conn = get_connection()
    cur = conn.cursor()

    cur.execute("""
        SELECT * FROM fundamental_data
        WHERE currency = ?
        ORDER BY saved_at DESC, id DESC
        LIMIT 1
    """, (currency,))

    row = cur.fetchone()
    conn.close()
    return row

# -----------------------------
# 過去データ取得（offset指定）
# -----------------------------
def get_past_data(currency: str, offset: int):
    conn = get_connection()
    cur = conn.cursor()

    cur.execute("""
        SELECT * FROM fundamental_data
        WHERE currency = ?
        ORDER BY saved_at DESC, id DESC
        LIMIT 1 OFFSET ?
    """, (currency, offset))

    row = cur.fetchone()
    conn.close()
    return row

def get_data_count(currency: str):
    conn = get_connection()
    cur = conn.cursor()

    cur.execute("""
        SELECT COUNT(*) FROM fundamental_data
        WHERE currency = ?
    """, (currency,))

    count = cur.fetchone()[0]
    conn.close()
    return count

def create_cfd_table():
    conn = get_connection()
    cur = conn.cursor()

    cur.execute("""
    CREATE TABLE IF NOT EXISTS cfd_data (
        id INTEGER PRIMARY KEY AUTOINCREMENT,
        symbol TEXT NOT NULL,
        net_position TEXT,
        sentiment_extreme TEXT,
        fund_flow TEXT,
        risk_on_off TEXT,
        physical_supply TEXT,
        macro_correlation TEXT,
        market_condition TEXT,
        summary TEXT,
        saved_at TEXT NOT NULL
    )
    """)

    conn.commit()
    conn.close()

def get_latest_cfd(symbol: str):
    conn = get_connection()
    cur = conn.cursor()
    cur.execute("""
        SELECT * FROM cfd_data
        WHERE symbol = ?
        ORDER BY saved_at DESC, id DESC
        LIMIT 1
    """, (symbol,))
    row = cur.fetchone()
    conn.close()
    return row


def get_past_cfd(symbol: str, offset: int):
    conn = get_connection()
    cur = conn.cursor()
    cur.execute("""
        SELECT * FROM cfd_data
        WHERE symbol = ?
        ORDER BY saved_at DESC, id DESC
        LIMIT 1 OFFSET ?
    """, (symbol, offset))
    row = cur.fetchone()
    conn.close()
    return row

def get_cfd_count(symbol: str):
    conn = get_connection()
    cur = conn.cursor()

    cur.execute("""
        SELECT COUNT(*) FROM cfd_data
        WHERE symbol = ?
    """, (symbol,))
    
    count = cur.fetchone()[0]
    conn.close()
    return count

def insert_cfd_data(data: dict):
    conn = get_connection()
    cur = conn.cursor()

    cur.execute("""
        INSERT INTO cfd_data (
            symbol,
            net_position,
            sentiment_extreme,
            fund_flow,
            risk_on_off,
            physical_supply,
            macro_correlation,
            market_condition,
            summary,
            saved_at
        ) VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, datetime('now'))
    """, (
        data["symbol"],
        data["net_position"],
        data["sentiment_extreme"],
        data["fund_flow"],
        data["risk_on_off"],
        data["physical_supply"],
        data["macro_correlation"],
        data["market_condition"],
        data["summary"],
    ))

    conn.commit()
    conn.close()

def delete_fundamental_by_date(saved_date: str):
    conn = get_connection()
    cur = conn.cursor()

    cur.execute("""
        DELETE FROM fundamental_data
        WHERE DATE(saved_at) = ?
    """, (saved_date,))

    conn.commit()
    conn.close()


def delete_cfd_by_date(saved_date: str):
    conn = get_connection()
    cur = conn.cursor()

    cur.execute("""
        DELETE FROM cfd_data
        WHERE DATE(saved_at) = ?
    """, (saved_date,))

    conn.commit()
    conn.close()

def count_fundamental_by_date(saved_date: str) -> int:
    conn = get_connection()
    cur = conn.cursor()

    cur.execute("""
        SELECT COUNT(*)
        FROM fundamental_data
        WHERE DATE(saved_at) = ?
    """, (saved_date,))

    count = cur.fetchone()[0]
    conn.close()
    return count


def count_cfd_by_date(saved_date: str) -> int:
    conn = get_connection()
    cur = conn.cursor()

    cur.execute("""
        SELECT COUNT(*)
        FROM cfd_data
        WHERE DATE(saved_at) = ?
    """, (saved_date,))

    count = cur.fetchone()[0]
    conn.close()
    return count
