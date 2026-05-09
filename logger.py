"""SQLite trade journal — logs entries, exits, and P&L (optional same-day flag per row)."""

import logging
import os
import sqlite3
from datetime import datetime, timedelta
from typing import Any, Dict, List, Optional

logger = logging.getLogger(__name__)

DB_PATH = os.path.join(os.path.dirname(__file__), "data", "trades.db")

CREATE_TABLE_SQL = """
CREATE TABLE IF NOT EXISTS trades (
    id            INTEGER PRIMARY KEY AUTOINCREMENT,
    symbol        TEXT    NOT NULL,
    entry_time    TEXT    NOT NULL,
    entry_price   REAL    NOT NULL,
    qty           REAL    NOT NULL,
    side          TEXT    NOT NULL,
    stop          REAL,
    target        REAL,
    exit_time     TEXT,
    exit_price    REAL,
    pnl           REAL,
    trigger_signals TEXT,
    sentiment_score REAL,
    is_day_trade  INTEGER DEFAULT 0,
    status        TEXT    NOT NULL DEFAULT 'open'
);
"""


class TradeLogger:
    """Manages the SQLite trade journal for all entries, exits, and queries."""

    def __init__(self, db_path: str = DB_PATH) -> None:
        self.db_path = db_path
        os.makedirs(os.path.dirname(self.db_path), exist_ok=True)
        self._init_db()

    def _init_db(self) -> None:
        """Create the trades table if it doesn't exist."""
        try:
            with sqlite3.connect(self.db_path) as conn:
                conn.execute(CREATE_TABLE_SQL)
                conn.commit()
            logger.info("Trade journal initialised at %s", self.db_path)
        except sqlite3.Error as e:
            logger.error("Failed to initialise trade journal: %s", e)
            raise

    def _connect(self) -> sqlite3.Connection:
        """Return a new connection with row_factory set."""
        conn = sqlite3.connect(self.db_path)
        conn.row_factory = sqlite3.Row
        return conn

    def log_entry(
        self,
        symbol: str,
        entry_price: float,
        qty: float,
        side: str,
        stop: float,
        target: float,
        trigger_signals: str = "",
        sentiment_score: float = 0.0,
    ) -> int:
        """Log a new trade entry. Returns the row id."""
        entry_time = datetime.utcnow().isoformat()
        try:
            with self._connect() as conn:
                cursor = conn.execute(
                    """INSERT INTO trades
                       (symbol, entry_time, entry_price, qty, side, stop, target,
                        trigger_signals, sentiment_score, status)
                       VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, 'open')""",
                    (symbol, entry_time, entry_price, qty, side, stop, target,
                     trigger_signals, sentiment_score),
                )
                conn.commit()
                trade_id = cursor.lastrowid
                logger.info(
                    "Logged entry: %s %s %s @ %.2f | stop=%.2f target=%.2f | id=%d",
                    side, qty, symbol, entry_price, stop, target, trade_id,
                )
                return trade_id
        except sqlite3.Error as e:
            logger.error("Failed to log entry for %s: %s", symbol, e)
            raise

    def log_exit(
        self,
        trade_id: int,
        exit_price: float,
        pnl: float,
        is_day_trade: bool = True,
        status: str = "closed",
    ) -> None:
        """Update an existing trade with exit details."""
        exit_time = datetime.utcnow().isoformat()
        try:
            with self._connect() as conn:
                conn.execute(
                    """UPDATE trades
                       SET exit_time = ?, exit_price = ?, pnl = ?,
                           is_day_trade = ?, status = ?
                       WHERE id = ?""",
                    (exit_time, exit_price, pnl, int(is_day_trade), status, trade_id),
                )
                conn.commit()
                logger.info(
                    "Logged exit: trade_id=%d exit_price=%.2f pnl=%.2f status=%s",
                    trade_id, exit_price, pnl, status,
                )
        except sqlite3.Error as e:
            logger.error("Failed to log exit for trade %d: %s", trade_id, e)
            raise

    def get_trades_today(self) -> List[Dict[str, Any]]:
        """Return all trades opened today (UTC)."""
        today = datetime.utcnow().strftime("%Y-%m-%d")
        try:
            with self._connect() as conn:
                rows = conn.execute(
                    "SELECT * FROM trades WHERE entry_time LIKE ? ORDER BY entry_time DESC",
                    (f"{today}%",),
                ).fetchall()
                return [dict(r) for r in rows]
        except sqlite3.Error as e:
            logger.error("Failed to get trades today: %s", e)
            return []

    def get_daily_pnl(self) -> float:
        """Sum P&L of all closed trades today."""
        today = datetime.utcnow().strftime("%Y-%m-%d")
        try:
            with self._connect() as conn:
                row = conn.execute(
                    """SELECT COALESCE(SUM(pnl), 0) as total_pnl
                       FROM trades
                       WHERE exit_time LIKE ? AND status = 'closed'""",
                    (f"{today}%",),
                ).fetchone()
                return float(row["total_pnl"])
        except sqlite3.Error as e:
            logger.error("Failed to get daily P&L: %s", e)
            return 0.0

    def get_weekly_pnl(self) -> float:
        """Sum P&L for closed trades in the current UTC week (Monday start)."""
        now = datetime.utcnow()
        monday = (now - timedelta(days=now.weekday())).replace(hour=0, minute=0, second=0, microsecond=0)
        try:
            with self._connect() as conn:
                rows = conn.execute(
                    """SELECT pnl FROM trades
                       WHERE status = 'closed' AND pnl IS NOT NULL AND exit_time >= ?""",
                    (monday.isoformat(),),
                ).fetchall()
                return float(sum(float(r["pnl"]) for r in rows))
        except sqlite3.Error as e:
            logger.error("Failed to get weekly P&L: %s", e)
            return 0.0

    def get_consecutive_losses(self) -> int:
        """Count consecutive losses from the most recent closed trade backwards."""
        try:
            with self._connect() as conn:
                rows = conn.execute(
                    """SELECT pnl FROM trades
                       WHERE status = 'closed' AND pnl IS NOT NULL
                       ORDER BY exit_time DESC""",
                ).fetchall()
                count = 0
                for row in rows:
                    if row["pnl"] < 0:
                        count += 1
                    else:
                        break
                return count
        except sqlite3.Error as e:
            logger.error("Failed to get consecutive losses: %s", e)
            return 0

    def get_open_trade_by_symbol(self, symbol: str) -> Optional[Dict[str, Any]]:
        """Return the open trade for a symbol, if any."""
        try:
            with self._connect() as conn:
                row = conn.execute(
                    "SELECT * FROM trades WHERE symbol = ? AND status = 'open' LIMIT 1",
                    (symbol,),
                ).fetchone()
                return dict(row) if row else None
        except sqlite3.Error as e:
            logger.error("Failed to get open trade for %s: %s", symbol, e)
            return None

    def get_trades_summary_today(self) -> Dict[str, Any]:
        """Return summary stats for today's closed trades."""
        today = datetime.utcnow().strftime("%Y-%m-%d")
        try:
            with self._connect() as conn:
                rows = conn.execute(
                    """SELECT pnl FROM trades
                       WHERE exit_time LIKE ? AND status = 'closed'""",
                    (f"{today}%",),
                ).fetchall()
                pnls = [r["pnl"] for r in rows]
                wins = [p for p in pnls if p > 0]
                losses = [p for p in pnls if p <= 0]
                total_pnl = sum(pnls)
                win_rate = len(wins) / len(pnls) if pnls else 0.0
                day_trades = conn.execute(
                    """SELECT COUNT(*) as cnt FROM trades
                       WHERE entry_time LIKE ? AND is_day_trade = 1""",
                    (f"{today}%",),
                ).fetchone()
                return {
                    "trades": len(pnls),
                    "wins": len(wins),
                    "losses": len(losses),
                    "total_pnl": total_pnl,
                    "win_rate": win_rate,
                    "day_trades_opened": day_trades["cnt"],
                }
        except sqlite3.Error as e:
            logger.error("Failed to get trades summary: %s", e)
            return {
                "trades": 0,
                "wins": 0,
                "losses": 0,
                "total_pnl": 0.0,
                "win_rate": 0.0,
                "day_trades_opened": 0,
            }
