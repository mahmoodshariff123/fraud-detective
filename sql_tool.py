"""
sql_tool.py - Stage 3, step 1: the agent's magnifying glass.

The AI agent can't open the database itself. It asks this file to run a
SQL query for it, and reads the answer as text.

Three safety rules, because an AI writes these queries, not a person:
  1. Read-only.  The database is opened in read-only mode, so nothing
                 can be changed or deleted, even by a bad query.
  2. One SELECT. Only a single SELECT (or WITH ... SELECT) is allowed.
  3. Small.      At most MAX_ROWS rows come back, and a query that runs
                 longer than MAX_SECONDS is stopped.

The answer key is not in the database, so the agent can't cheat with SQL.

Run it with:   python sql_tool.py
"""

import sqlite3
import time
from pathlib import Path

DB_FILE = Path(__file__).parent / "bank.db"
MAX_ROWS = 50
MAX_SECONDS = 5

# The agent reads this, so it knows which tables and columns exist.
SCHEMA = """\
customers(customer_id, name, home_country, monthly_salary, employer, home_ip, device)
transactions(txn_id, time, customer_id, direction, amount, category, counterparty, channel, country, ip_address)
logins(time, customer_id, event, ip_address, country, device)

Notes:
- time is text like '2026-11-20 01:29:00'; data covers 2026-11-01 to 2026-11-30.
- direction is 'in' or 'out'. channel is card, online or bank_transfer.
- category is one of salary, rent, bills, groceries, fuel, restaurants,
  online, pharmacy, transfer, hotel.
- event is login_ok, login_failed or password_changed.
- Every customer lives in the US ('US')."""


class QueryRejected(ValueError):
    """Raised when a query breaks one of the safety rules."""


def check_query(query):
    """Make sure the query is one single SELECT. Raise QueryRejected if not."""
    cleaned = query.strip().rstrip(";").strip()
    if not cleaned:
        raise QueryRejected("The query is empty.")
    if ";" in cleaned:
        raise QueryRejected("Only one statement is allowed (remove the extra ';').")
    first_word = cleaned.split(None, 1)[0].upper()
    if first_word not in ("SELECT", "WITH"):
        raise QueryRejected("Only SELECT queries are allowed; this tool is read-only.")
    return cleaned


def run_sql(query, db_file=DB_FILE):
    """Run one read-only SELECT and return the result as a small text table."""
    cleaned = check_query(query)

    # mode=ro opens the file read-only: the database itself refuses writes.
    conn = sqlite3.connect(f"{Path(db_file).resolve().as_uri()}?mode=ro", uri=True)
    deadline = time.monotonic() + MAX_SECONDS
    # SQLite calls this every 10,000 steps; returning True stops the query.
    conn.set_progress_handler(lambda: time.monotonic() > deadline, 10_000)
    try:
        cursor = conn.execute(cleaned)
        columns = [c[0] for c in cursor.description]
        rows = cursor.fetchmany(MAX_ROWS + 1)
    except sqlite3.OperationalError as error:
        if "interrupted" in str(error):
            raise QueryRejected(f"The query took longer than {MAX_SECONDS} seconds.") from error
        raise
    finally:
        conn.close()

    too_many = len(rows) > MAX_ROWS
    rows = rows[:MAX_ROWS]
    lines = [" | ".join(columns)]
    lines += [" | ".join(str(value) for value in row) for row in rows]
    if not rows:
        lines.append("(no rows)")
    if too_many:
        lines.append(f"(only the first {MAX_ROWS} rows are shown: add a WHERE or LIMIT)")
    return "\n".join(lines)


def main():
    print("1) A normal question - C010's logins at night:\n")
    print(run_sql(
        "SELECT time, event, country, device FROM logins "
        "WHERE customer_id = 'C010' AND time LIKE '2026-11-20 0%'"
    ))

    print("\n2) A dangerous question - try to delete everything:\n")
    try:
        run_sql("DELETE FROM transactions")
    except QueryRejected as error:
        print(f"   Blocked: {error}")


if __name__ == "__main__":
    main()
