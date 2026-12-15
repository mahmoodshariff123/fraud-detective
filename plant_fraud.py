"""
plant_fraud.py - Stage 1, part 2: hide fraud inside the bank.

This script rebuilds the normal bank from bank.py, then secretly adds
"criminal" activity to a few customers: stolen accounts. It also adds
innocent customers who only LOOK strange: people on holiday abroad.

The secret list of who is fraud goes into answer_key.json, a separate file.
The database itself never says which rows are fraud. Detectors must work
that out on their own, and only the scoring step will read the answer key.

Two difficulty levels (used by experiments.py):
  easy  3 stolen accounts + 2 travellers. This is our main bank.db.
  hard  3 stolen accounts + 13 innocent look-alikes: travellers, people
        with a new device, night-shift workers and big family payments.

Run it with:   python plant_fraud.py
"""

import json
import random
from datetime import timedelta

import bank  # reuse the customers, helpers and save() from bank.py

ANSWER_KEY_FILE = "answer_key.json"

# How many of each kind of customer to plant. The innocent kinds only LOOK strange.
LEVELS = {
    "easy": {"stolen": 3, "travellers": 2, "new_devices": 0, "night_owls": 0, "big_payers": 0},
    "hard": {"stolen": 3, "travellers": 4, "new_devices": 3, "night_owls": 3, "big_payers": 3},
}

# Countries for foreign logins. Foreign internet addresses come from
# 192.0.2.x, another range reserved for documentation.
FOREIGN_COUNTRIES = ["FR", "DE", "BR", "JP", "CA", "AU"]


# ---------------------------------------------------------------------------
# Small helpers
# ---------------------------------------------------------------------------

def foreign_login(time, customer, event, ip, country, device):
    """A login row like bank.login(), but from somewhere else."""
    row = bank.login(time, customer, event)
    row.update(ip_address=ip, country=country, device=device)
    return row


def date_of(day):
    """Day number of the month -> '2026-11-20'."""
    return (bank.START + timedelta(days=day)).strftime("%Y-%m-%d")


# ---------------------------------------------------------------------------
# Fraud: a stolen account
# ---------------------------------------------------------------------------

def plant_stolen_account(rng, victim, transactions, logins):
    """A criminal has stolen this customer's password and empties the account."""
    day = rng.randint(5, 25)
    ip = f"192.0.2.{rng.randint(1, 254)}"
    country = rng.choice(FOREIGN_COUNTRIES)
    device = rng.choice([d for d in bank.DEVICES if d != victim["device"]])  # never the victim's own
    start = bank.random_time(rng, day, 1, 4)                                  # 1 to 4 in the morning

    # 1. The criminal tries the password, gets in, and changes it,
    #    so the real owner is locked out.
    new_logins = [
        foreign_login(start, victim, "login_failed", ip, country, device),
        foreign_login(start + timedelta(minutes=1), victim, "login_ok", ip, country, device),
        foreign_login(start + timedelta(minutes=3), victim, "password_changed", ip, country, device),
    ]
    # 2. Then sends a big amount to someone the victim never paid before.
    amount = round(victim["monthly_salary"] * rng.uniform(0.5, 0.9), -1)
    theft = bank.txn(start + timedelta(minutes=6), victim, "out", amount,
                     "transfer", bank.random_person(rng), "online")
    theft.update(ip_address=ip, country=country)

    # "_note" is only for the printout at the end. bank.save() never stores it.
    for row in new_logins + [theft]:
        row["_note"] = "<- planted FRAUD"
    logins.extend(new_logins)
    transactions.append(theft)

    # This goes on the secret list.
    return {
        "customer_id": victim["customer_id"],
        "fraud_type": "stolen_account",
        "date": date_of(day),
        "what_happened": f"At {start:%H:%M}, login from {country} on a new device ({device}), "
                         f"password changed, then ${amount:,.0f} sent to a new person.",
    }


# ---------------------------------------------------------------------------
# A trap: an innocent customer on holiday
# ---------------------------------------------------------------------------

def plant_traveller(rng, customer, transactions, logins):
    """An innocent customer on a 4-day trip abroad. Looks strange, but is NOT fraud."""
    first_day = rng.randint(5, 22)
    trip = [first_day + n for n in range(4)]
    ip = f"192.0.2.{rng.randint(1, 254)}"
    country = rng.choice(FOREIGN_COUNTRIES)

    # They are away, so delete their card and online activity at home on those days.
    # ([:] changes the list itself, instead of making a new one.)
    away = {date_of(day) for day in trip}
    def at_home_while_away(row):
        return row["customer_id"] == customer["customer_id"] and row["time"][:10] in away
    transactions[:] = [t for t in transactions if not (at_home_while_away(t) and t["channel"] != "bank_transfer")]
    logins[:] = [row for row in logins if not at_home_while_away(row)]

    # Abroad: logins at normal hours on THEIR OWN device, and meals paid by card.
    new_rows = []
    for day in trip:
        new_rows.append(foreign_login(bank.random_time(rng, day, 8, 22), customer,
                                      "login_ok", ip, country, customer["device"]))
        meal = bank.txn(bank.random_time(rng, day, 12, 22), customer, "out",
                        rng.uniform(15, 70), "restaurants", "Seaside Cafe", "card")
        new_rows.append(meal)
    hotel = bank.txn(bank.random_time(rng, trip[-1], 9, 12), customer, "out",
                     rng.uniform(300, 900), "hotel", "Harbour Hotel", "card")
    new_rows.append(hotel)

    for row in new_rows:
        row["country"] = country
        row["_note"] = "<- planted trap (innocent)"
        (logins if "event" in row else transactions).append(row)

    return {
        "customer_id": customer["customer_id"],
        "kind": "traveller",
        "why_innocent": f"On holiday in {country} from {date_of(trip[0])} to {date_of(trip[-1])}. "
                        f"Same device as always, normal hours, normal spending.",
    }


# ---------------------------------------------------------------------------
# More traps for the "hard" level: innocent customers who look strange
# ---------------------------------------------------------------------------

def plant_new_device(rng, customer, transactions, logins):
    """Gets a new phone or laptop, resets the password on it at home, and keeps using it."""
    day = rng.randint(5, 25)
    new_device = rng.choice([d for d in bank.DEVICES if d != customer["device"]])
    start = bank.random_time(rng, day, 9, 20)

    # From that day on, every login is on the new device (still from home, in the US).
    switch_time = bank.as_text(start)
    for row in logins:
        if row["customer_id"] == customer["customer_id"] and row["time"] >= switch_time:
            row["device"] = new_device
    new_rows = [bank.login(start, customer, "login_ok"),
                bank.login(start + timedelta(minutes=2), customer, "password_changed")]
    for row in new_rows:
        row["device"] = new_device
        row["_note"] = "<- planted trap (innocent)"
    logins.extend(new_rows)

    return {
        "customer_id": customer["customer_id"],
        "kind": "new_device",
        "why_innocent": f"Started using a new {new_device} on {date_of(day)} and reset the password "
                        f"on it at {start:%H:%M}, from home in the US. No foreign login, no big transfer.",
    }


def plant_night_owl(rng, customer, transactions, logins):
    """Works night shifts, so often logs in between midnight and 4 AM, from home."""
    nights = rng.sample(range(bank.DAYS), rng.randint(8, 14))
    for day in nights:
        row = bank.login(bank.random_time(rng, day, 0, 4), customer, "login_ok")
        row["_note"] = "<- planted trap (innocent)"
        logins.append(row)

    return {
        "customer_id": customer["customer_id"],
        "kind": "night_owl",
        "why_innocent": f"Works night shifts: logs in between midnight and 4 AM on {len(nights)} days, "
                        f"always on their own device, from home.",
    }


def plant_big_payer(rng, customer, transactions, logins):
    """Sends a large amount to a family member they have paid before."""
    relative = bank.random_person(rng)
    first_day, big_day = rng.randint(1, 8), rng.randint(12, 25)
    small = bank.txn(bank.random_time(rng, first_day), customer, "out",
                     rng.uniform(50, 200), "transfer", relative, "online")
    big_time = bank.random_time(rng, big_day, 10, 19)
    amount = round(customer["monthly_salary"] * rng.uniform(0.6, 0.9), -1)
    big = bank.txn(big_time, customer, "out", amount, "transfer", relative, "online")
    login = bank.login(big_time - timedelta(minutes=4), customer, "login_ok")
    for row in (small, big, login):
        row["_note"] = "<- planted trap (innocent)"
    transactions.extend([small, big])
    logins.append(login)

    return {
        "customer_id": customer["customer_id"],
        "kind": "big_payer",
        "why_innocent": f"Sent ${amount:,.0f} to {relative} on {date_of(big_day)}, a person they had "
                        f"already paid on {date_of(first_day)}. Daytime, own device, from home.",
    }


EXTRA_TRAPS = {"new_devices": plant_new_device, "night_owls": plant_night_owl, "big_payers": plant_big_payer}


# ---------------------------------------------------------------------------
# Print one customer's day, to see the planted rows among the normal ones
# ---------------------------------------------------------------------------

def show_day(customer_id, date, transactions, logins):
    rows = [row for row in transactions + logins
            if row["customer_id"] == customer_id and row["time"].startswith(date)]
    for row in sorted(rows, key=lambda r: r["time"]):
        note = "  " + row["_note"] if "_note" in row else ""
        if "event" in row:   # a login
            print(f"  {row['time'][11:]}  login    {row['event']:<16}  {row['ip_address']:<15} "
                  f"{row['country']}  {row['device']}{note}")
        else:                # a payment
            print(f"  {row['time'][11:]}  payment  {row['direction']:<3} ${row['amount']:>9,.2f}  "
                  f"{row['category']:<11} {row['counterparty']} ({row['country']}){note}")


def build_bank(seed=bank.SEED, level="easy", db_file=bank.DB_FILE, answer_key_file=ANSWER_KEY_FILE):
    """Build a whole bank with planted fraud and traps. Same seed + level = same bank."""
    counts = LEVELS[level]

    # 1. Build the normal bank, exactly as bank.py does.
    rng = random.Random(seed)
    customers = bank.make_customers(rng)
    transactions = bank.make_transactions(rng, customers)
    logins = bank.make_logins(rng, customers)

    # 2. Pick who gets robbed and who goes on holiday (all different customers).
    rng = random.Random(seed + 1)
    chosen = rng.sample(customers, counts["stolen"] + counts["travellers"])
    victims, travellers = chosen[:counts["stolen"]], chosen[counts["stolen"]:]

    answer_key = {
        "fraud": [plant_stolen_account(rng, v, transactions, logins) for v in victims],
        "innocent_but_strange": [plant_traveller(rng, t, transactions, logins) for t in travellers],
    }

    # 3. Harder banks get more innocent look-alikes, from customers not picked yet.
    extras = sum(counts[kind] for kind in EXTRA_TRAPS)
    if extras:
        untouched = [c for c in customers if c not in chosen]
        picked = iter(rng.sample(untouched, extras))
        for kind, plant in EXTRA_TRAPS.items():
            for _ in range(counts[kind]):
                answer_key["innocent_but_strange"].append(plant(rng, next(picked), transactions, logins))

    # 4. Hide our tracks. New rows were added at the END of the lists, so a detector
    #    could cheat by looking at the last rows or the highest IDs. Sort everything
    #    by time and renumber, so planted rows sit among normal ones like any other.
    transactions.sort(key=lambda row: row["time"])
    for number, row in enumerate(transactions, start=1):
        row["txn_id"] = f"T{number:06d}"
    logins.sort(key=lambda row: row["time"])

    # 5. Save the bank (no labels) and, separately, the secret list.
    bank.save(customers, transactions, logins, db_file)
    with open(answer_key_file, "w") as f:
        json.dump(answer_key, f, indent=2)
    return transactions, logins, answer_key


def main():
    transactions, logins, answer_key = build_bank()

    # Show what we did.
    case = answer_key["fraud"][0]
    print(f"FRAUD: {case['customer_id']}'s whole day on {case['date']}")
    show_day(case["customer_id"], case["date"], transactions, logins)

    trap = answer_key["innocent_but_strange"][0]
    trip_start = trap["why_innocent"].split(" from ")[1][:10]
    print(f"\nTRAP: {trap['customer_id']}'s first day of holiday, {trip_start}")
    show_day(trap["customer_id"], trip_start, transactions, logins)

    print("\nSECRET LIST (saved to answer_key.json; detectors never read it)")
    for case in answer_key["fraud"]:
        print(f"  fraud     {case['customer_id']}  {case['date']}  {case['what_happened']}")
    for trap in answer_key["innocent_but_strange"]:
        print(f"  innocent  {trap['customer_id']}  {trap['why_innocent']}")

    print(f"\nbank.db now has {len(transactions):,} transactions and {len(logins):,} logins. "
          f"Can you spot the fraud without the list?")


if __name__ == "__main__":
    main()
