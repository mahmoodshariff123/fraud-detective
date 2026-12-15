"""
bank.py - Stage 1, part 1: a calm month at DemoBank, a made-up bank.

This script invents 200 customers and one month of their normal activity:
card payments, salaries, rent, bills and online-banking logins. It saves
everything in a small database file, bank.db, that you can query with SQL.

There is no fraud here yet. In part 2 we hide fraud cases inside this data.

All data is fake. Every IP address comes from ranges that are reserved for
documentation (198.51.100.x and 203.0.113.x), so none belong to a real computer.

Run it with:   python bank.py
"""

import random
import sqlite3
from datetime import datetime, timedelta

SEED = 42                       # same seed -> exactly the same "random" bank every run
NUM_CUSTOMERS = 200
START = datetime(2026, 11, 1)   # the month we simulate: November 2026
DAYS = 30
DB_FILE = "bank.db"

FIRST_NAMES = ["Aarav", "Maria", "John", "Fatima", "Wei", "Priya", "Carlos", "Aisha", "Liam", "Sofia",
               "Omar", "Emma", "Ravi", "Chen", "Grace", "Ali", "Nina", "David", "Meera", "Lucas"]
LAST_NAMES = ["Sharma", "Garcia", "Smith", "Khan", "Zhang", "Patel", "Lopez", "Ahmed", "Brown", "Rossi",
              "Wilson", "Iyer", "Li", "Kim", "Hassan", "Novak", "Miller", "Nair", "Silva", "Okafor"]
EMPLOYERS = ["Northfield Co", "Brightway Ltd", "Apex Systems", "City Hospital", "Riverside School"]
DEVICES = ["iPhone", "Android phone", "Windows laptop", "MacBook"]

# Where people spend with their card: shop names, and the usual amount range in USD.
MERCHANTS = {
    "groceries":   (["FreshMart", "GreenGrocer", "DailyBasket"], (15, 120)),
    "fuel":        (["FuelStop", "QuickGas"], (25, 70)),
    "restaurants": (["Pasta Place", "Curry House", "Burger Barn", "Sushi Go"], (10, 60)),
    "online":      (["ShopZone", "BookNook", "GadgetHub"], (8, 250)),
    "pharmacy":    (["HealthPlus Pharmacy"], (5, 80)),
}


# ---------------------------------------------------------------------------
# Small helpers
# ---------------------------------------------------------------------------

def random_time(rng, day, first_hour=8, last_hour=22):
    """A random moment on a given day of the month, between two hours."""
    return START + timedelta(days=day,
                             hours=rng.randint(first_hour, last_hour - 1),
                             minutes=rng.randint(0, 59),
                             seconds=rng.randint(0, 59))


def as_text(time):
    """Databases store times as text like '2026-11-03 14:05:09'."""
    return time.strftime("%Y-%m-%d %H:%M:%S")


def random_person(rng):
    return f"{rng.choice(FIRST_NAMES)} {rng.choice(LAST_NAMES)}"


# ---------------------------------------------------------------------------
# 1. Customers
# ---------------------------------------------------------------------------

def make_customers(rng):
    # Each customer gets their own home internet address (IP).
    home_ips = [f"198.51.100.{i}" for i in range(1, 255)] + [f"203.0.113.{i}" for i in range(1, 255)]
    rng.shuffle(home_ips)

    customers = []
    for n in range(1, NUM_CUSTOMERS + 1):
        customers.append({
            "customer_id": f"C{n:03d}",                        # C001, C002, ...
            "name": random_person(rng),
            "home_country": "US",
            "monthly_salary": rng.randrange(2500, 9001, 100),   # 2500, 2600, ... 9000
            "employer": rng.choice(EMPLOYERS),
            "home_ip": home_ips[n - 1],
            "device": rng.choice(DEVICES),
        })
    return customers


# ---------------------------------------------------------------------------
# 2. Transactions (money in and out)
# ---------------------------------------------------------------------------

def txn(time, customer, direction, amount, category, counterparty, channel):
    """One transaction, as a dictionary (one row of the transactions table)."""
    return {
        "time": as_text(time),
        "customer_id": customer["customer_id"],
        "direction": direction,          # "in" = money arrives, "out" = money leaves
        "amount": round(amount, 2),
        "category": category,
        "counterparty": counterparty,    # who the money came from or went to
        "channel": channel,              # "card", "online" or "bank_transfer"
        "country": "US",
        # Online payments come from the customer's home internet connection.
        "ip_address": customer["home_ip"] if channel == "online" else None,
    }


def make_transactions(rng, customers):
    rows = []
    for c in customers:
        for day in range(DAYS):
            # Salary arrives on the 1st and the 15th, half each time.
            if day in (0, 14):
                rows.append(txn(random_time(rng, day, 6, 8), c, "in", c["monthly_salary"] / 2,
                                "salary", c["employer"], "bank_transfer"))

            # Rent leaves on the 3rd: about 30% of salary.
            if day == 2:
                rows.append(txn(random_time(rng, day), c, "out", round(c["monthly_salary"] * 0.3, -1),
                                "rent", "Oak Apartments", "bank_transfer"))

            # Power and water bill on the 10th.
            if day == 9:
                rows.append(txn(random_time(rng, day), c, "out", rng.uniform(40, 150),
                                "bills", "City Power & Water", "bank_transfer"))

            # Everyday card spending: 0 to 3 purchases a day.
            for _ in range(rng.randint(0, 3)):
                category = rng.choice(list(MERCHANTS))
                shops, (low, high) = MERCHANTS[category]
                channel = "online" if category == "online" else "card"
                rows.append(txn(random_time(rng, day), c, "out", rng.uniform(low, high),
                                category, rng.choice(shops), channel))

            # Now and then, money sent to a friend or relative.
            if rng.random() < 0.05:
                rows.append(txn(random_time(rng, day), c, "out", rng.uniform(20, 300),
                                "transfer", random_person(rng), "online"))

    # Put everything in time order, then number it: T000001, T000002, ...
    rows.sort(key=lambda row: row["time"])
    for number, row in enumerate(rows, start=1):
        row["txn_id"] = f"T{number:06d}"
    return rows


# ---------------------------------------------------------------------------
# 3. Logins to online banking
# ---------------------------------------------------------------------------

def login(time, customer, event):
    return {
        "time": as_text(time),
        "customer_id": customer["customer_id"],
        "event": event,                  # "login_ok" or "login_failed"
        "ip_address": customer["home_ip"],
        "country": "US",
        "device": customer["device"],
    }


def make_logins(rng, customers):
    rows = []
    for c in customers:
        for day in range(DAYS):
            for _ in range(rng.randint(0, 2)):
                time = random_time(rng, day, 7, 23)
                # Sometimes people mistype their password first. Harmless noise,
                # but a fraud detector has to learn not to panic about it.
                if rng.random() < 0.05:
                    rows.append(login(time - timedelta(seconds=30), c, "login_failed"))
                rows.append(login(time, c, "login_ok"))
    rows.sort(key=lambda row: row["time"])
    return rows


# ---------------------------------------------------------------------------
# 4. Save to the database
# ---------------------------------------------------------------------------

def save(customers, transactions, logins, db_file=DB_FILE):
    db = sqlite3.connect(db_file)
    # Start fresh every run: delete old tables, then create empty ones.
    db.executescript("""
        DROP TABLE IF EXISTS customers;
        DROP TABLE IF EXISTS transactions;
        DROP TABLE IF EXISTS logins;

        CREATE TABLE customers (
            customer_id TEXT PRIMARY KEY, name TEXT, home_country TEXT,
            monthly_salary REAL, employer TEXT, home_ip TEXT, device TEXT);

        CREATE TABLE transactions (
            txn_id TEXT PRIMARY KEY, time TEXT, customer_id TEXT, direction TEXT,
            amount REAL, category TEXT, counterparty TEXT, channel TEXT,
            country TEXT, ip_address TEXT);

        CREATE TABLE logins (
            time TEXT, customer_id TEXT, event TEXT,
            ip_address TEXT, country TEXT, device TEXT);
    """)
    # ":name" in the SQL is filled in from the dictionary key with the same name.
    db.executemany("""INSERT INTO customers VALUES (:customer_id, :name, :home_country,
                      :monthly_salary, :employer, :home_ip, :device)""", customers)
    db.executemany("""INSERT INTO transactions VALUES (:txn_id, :time, :customer_id, :direction,
                      :amount, :category, :counterparty, :channel, :country, :ip_address)""", transactions)
    db.executemany("""INSERT INTO logins VALUES (:time, :customer_id, :event,
                      :ip_address, :country, :device)""", logins)
    db.commit()
    db.close()


# ---------------------------------------------------------------------------
# 5. Look at what we made, using SQL
# ---------------------------------------------------------------------------

def show_summary():
    db = sqlite3.connect(DB_FILE)

    def count(table):
        return db.execute(f"SELECT COUNT(*) FROM {table}").fetchone()[0]

    print(f"Saved {DB_FILE}")
    print(f"  customers     {count('customers'):>7,}")
    print(f"  transactions  {count('transactions'):>7,}")
    print(f"  logins        {count('logins'):>7,}")

    print("\nMoney out, by category")
    print("  SQL: SELECT category, COUNT(*), SUM(amount) FROM transactions")
    print("       WHERE direction = 'out' GROUP BY category")
    rows = db.execute("""
        SELECT category, COUNT(*), SUM(amount) FROM transactions
        WHERE direction = 'out'
        GROUP BY category
        ORDER BY SUM(amount) DESC""")
    for category, payments, total in rows:
        print(f"  {category:<12} {payments:>6,} payments   ${total:>12,.2f}")

    print("\nCustomer C001's first 8 transactions")
    print("  SQL: SELECT ... FROM transactions WHERE customer_id = 'C001' ORDER BY time LIMIT 8")
    rows = db.execute("""
        SELECT time, direction, amount, category, counterparty FROM transactions
        WHERE customer_id = 'C001'
        ORDER BY time
        LIMIT 8""")
    for time, direction, amount, category, counterparty in rows:
        print(f"  {time}  {direction:<3}  ${amount:>9,.2f}  {category:<11}  {counterparty}")

    print("\nCustomer C001's first 4 logins")
    rows = db.execute("""
        SELECT time, event, ip_address, country, device FROM logins
        WHERE customer_id = 'C001'
        ORDER BY time
        LIMIT 4""")
    for time, event, ip, country, device in rows:
        print(f"  {time}  {event:<12}  {ip:<15}  {country}  {device}")

    db.close()


def main():
    rng = random.Random(SEED)
    customers = make_customers(rng)
    transactions = make_transactions(rng, customers)
    logins = make_logins(rng, customers)
    save(customers, transactions, logins)
    show_summary()


if __name__ == "__main__":
    main()
