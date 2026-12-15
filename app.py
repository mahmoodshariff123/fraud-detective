"""
app.py - Stage 6: the web demo.

Run it with:   python -m streamlit run app.py

The demo never calls the Claude API. It replays investigations that were
saved by agent.py (results/agent_run.json), so it costs nothing to host.
"""

import json
import os
import sqlite3
from pathlib import Path

import altair as alt
import pandas as pd
import streamlit as st

import isolation_forest
import neural_net
import plant_fraud
import score
from features import build_features
from policy_search import PolicySearch

HERE = Path(__file__).parent
DB_FILE = HERE / "bank.db"
AGENT_RUN_FILE = HERE / "results" / "agent_run.json"
EXPERIMENTS_FILE = HERE / "results" / "experiments.csv"
SUMMARY_FILE = HERE / "results" / "experiments_summary.md"
AGENT_EXPERIMENTS_FILE = HERE / "results" / "experiments_hard_2banks_agent.csv"

# Each detector keeps its own colour everywhere (validated palette, fixed order).
DETECTOR_COLOURS = {
    "Isolation Forest": "#257de0",
    "Autoencoder": "#f47230",
    "Isolation Forest + Claude agent": "#00b894",
}

st.set_page_config(page_title="Fraud Detective", page_icon="🔎", layout="wide")

def bank_is_complete():
    """True if bank.db exists and every table has rows."""
    try:
        with sqlite3.connect(f"{DB_FILE.resolve().as_uri()}?mode=ro", uri=True) as db:
            return all(db.execute(f"SELECT COUNT(*) FROM {table}").fetchone()[0] > 0
                       for table in ("customers", "transactions", "logins"))
    except sqlite3.Error:
        return False


@st.cache_resource(show_spinner="Building the bank for the first time...")
def ensure_bank():
    """On a fresh server (for example a cloud deployment) build the bank, exactly once.

    st.cache_resource lets only one visitor run this while the others wait. The bank is
    written to a temporary file and moved into place in one step, so no visitor can ever
    read a half-built database (that once cached an empty customer list for everyone).
    """
    if not bank_is_complete():
        building = DB_FILE.with_name("bank.building.db")
        building.unlink(missing_ok=True)
        plant_fraud.build_bank(db_file=str(building), answer_key_file=str(HERE / plant_fraud.ANSWER_KEY_FILE))
        os.replace(building, DB_FILE)
    return True


ensure_bank()


# ---------------------------------------------------------------------------
# Data, loaded once and cached
# ---------------------------------------------------------------------------

@st.cache_data
def load_table(name):
    with sqlite3.connect(f"{DB_FILE.resolve().as_uri()}?mode=ro", uri=True) as db:
        return pd.read_sql_query(f"SELECT * FROM {name}", db)


@st.cache_data
def load_rankings():
    forest = isolation_forest.rank_customers(str(DB_FILE))
    network = neural_net.rank_customers(str(DB_FILE))
    return forest, network


@st.cache_data
def load_features():
    return build_features(str(DB_FILE))


@st.cache_resource
def load_policy_search():
    return PolicySearch()


def load_agent_run():
    if not AGENT_RUN_FILE.exists():
        return {}
    return {r["customer_id"]: r for r in json.loads(AGENT_RUN_FILE.read_text(encoding="utf-8"))}


def pct(value):
    return "n/a" if value is None or pd.isna(value) else f"{value:.0%}"


# ---------------------------------------------------------------------------
# Page
# ---------------------------------------------------------------------------

st.title("🔎 Fraud Detective")
st.caption(
    "A synthetic bank with hidden fraud. Machine learning flags unusual customers; "
    "an AI agent (Claude) investigates them with SQL and the bank's policies. "
    "Every detector is scored against a secret answer key. All data is fake."
)

TAB_NAMES = ["Overview", "Scoreboard", "Investigate a customer", "Policy search", "About"]
# A link such as ?tab=scoreboard opens that tab, which is handy for sharing results.
opened_tab = {name.split()[0].lower(): name for name in TAB_NAMES}.get(st.query_params.get("tab", "").lower())
overview, scoreboard, investigate, policies_tab, about = st.tabs(TAB_NAMES, default=opened_tab)

# ---- Overview -------------------------------------------------------------
with overview:
    customers, transactions, logins = load_table("customers"), load_table("transactions"), load_table("logins")
    c1, c2, c3 = st.columns(3)
    c1.metric("Customers", f"{len(customers):,}")
    c2.metric("Transactions", f"{len(transactions):,}")
    c3.metric("Logins", f"{len(logins):,}")

    st.subheader("How it works")
    st.markdown(
        """
1. **A fake bank** (`bank.py`): 200 customers with a month of salaries, rent, card payments and logins.
2. **Planted fraud** (`plant_fraud.py`): a few accounts are stolen at night from abroad, and some
   innocent customers are made to *look* strange (travellers, new devices, night-shift workers,
   big family payments). Who is who goes into a secret answer key.
3. **Machine learning** (`isolation_forest.py`, `neural_net.py`): ranks customers by how unusual they are.
4. **The AI agent** (`agent.py`): Claude investigates the top suspects. It queries the database with
   read-only SQL, searches the bank's fraud policies (RAG), and submits a verdict with evidence.
5. **Scoring** (`score.py`, `experiments.py`): every detector is marked against the answer key,
   on the main bank and on 20 fresh banks.
"""
    )

    forest, network = load_rankings()
    answer_key = score.load_answer_key()
    st.subheader("Main bank: who each detector accuses")
    rows = []
    for name, ranking in [("Isolation Forest", forest), ("Autoencoder", network)]:
        accused = list(ranking.index[:5])
        m = score.metrics(accused, answer_key)
        rows.append({"Detector": name, "Accused (top 5)": ", ".join(accused),
                     "Criminals caught": f"{len(m['caught'])} of 3", "Precision": pct(m["precision"]),
                     "Recall": pct(m["recall"])})
    agent_run = load_agent_run()
    if agent_run:
        accused = [c for c, r in agent_run.items() if r["verdict"] == "fraud"]
        m = score.metrics(accused, answer_key)
        rows.append({"Detector": "Isolation Forest + Claude agent", "Accused (top 5)": ", ".join(accused) or "nobody",
                     "Criminals caught": f"{len(m['caught'])} of 3", "Precision": pct(m["precision"]),
                     "Recall": pct(m["recall"])})
    st.dataframe(pd.DataFrame(rows), hide_index=True)
    if not agent_run:
        st.info("The Claude agent hasn't investigated this bank yet. Its results appear here after `python agent.py`.")

# ---- Scoreboard -----------------------------------------------------------
with scoreboard:
    st.subheader("The Claude agent on hard banks")
    if not AGENT_EXPERIMENTS_FILE.exists():
        st.info("Not run yet: `python experiments.py --with-agent --levels hard --banks 2`.")
    else:
        agent_results = pd.read_csv(AGENT_EXPERIMENTS_FILE)
        alone = agent_results[agent_results.detector == "Isolation Forest"]
        helped = agent_results[agent_results.detector == "Isolation Forest + Claude agent"]
        st.markdown(
            f"On {len(helped)} fresh hard banks, Isolation Forest accused its top 5 customers. "
            "The agent instead investigated Isolation Forest's top 10 and accused only the ones the "
            "evidence supported, so the comparison uses the same banks and the same answer key.")
        t1, t2, t3, t4 = st.columns(4)
        versus = "vs Isolation Forest alone"
        precision_gain = round((helped.precision.mean() - alone.precision.mean()) * 100)
        recall_gain = round((helped.recall.mean() - alone.recall.mean()) * 100)
        fewer_innocents = helped.innocents_accused.mean() - alone.innocents_accused.mean()
        t1.metric("Precision with the agent", f"{helped.precision.mean():.0%}", border=True,
                  delta=f"{precision_gain:+d} points", delta_description=versus)
        t2.metric("Recall with the agent", f"{helped.recall.mean():.0%}", border=True,
                  delta=f"{recall_gain:+d} points" if recall_gain else "no criminals lost",
                  delta_description=versus if recall_gain else None,
                  delta_arrow="auto" if recall_gain else "off", delta_color="normal" if recall_gain else "off")
        t3.metric("Innocents accused per bank", f"{helped.innocents_accused.mean():.1f}", border=True,
                  delta=f"{fewer_innocents:+.1f}", delta_description=versus, delta_color="inverse")
        t4.metric("Cost per bank", f"${helped.cost_usd.mean():.2f}", border=True,
                  delta=f"10 investigations, ${helped.cost_usd.mean() / 10:.2f} each",
                  delta_arrow="off", delta_color="off")
        with st.expander("Every bank, one row each"):
            st.dataframe(agent_results, hide_index=True)

    st.divider()
    st.subheader("A fair test: 20 banks the detectors have never seen")
    if not EXPERIMENTS_FILE.exists():
        st.warning("No experiment results yet. Run `python experiments.py`.")
    else:
        results = pd.read_csv(EXPERIMENTS_FILE)
        averages = (
            results.groupby(["level", "detector"], sort=False)[["precision", "recall"]]
            .mean().reset_index()
            .melt(id_vars=["level", "detector"], var_name="metric", value_name="score")
        )
        averages["metric"] = averages["metric"].str.capitalize()
        averages["banks"] = averages.apply(
            lambda r: int(((results.level == r.level) & (results.detector == r.detector)).sum()), axis=1)

        present = [d for d in DETECTOR_COLOURS if d in set(averages["detector"])]
        chart = (
            alt.Chart(averages)
            .mark_bar(cornerRadiusTopLeft=4, cornerRadiusTopRight=4)
            .encode(
                x=alt.X("level:N", title="Bank difficulty", sort=["easy", "hard"],
                        scale=alt.Scale(paddingInner=0.35), axis=alt.Axis(labelAngle=0)),
                xOffset=alt.XOffset("detector:N", sort=present, scale=alt.Scale(paddingInner=2 / 26)),
                y=alt.Y("score:Q", title=None, scale=alt.Scale(domain=[0, 1]),
                        axis=alt.Axis(format="%", gridColor="#e5e5e5", gridWidth=1, domain=False, tickCount=5)),
                color=alt.Color("detector:N", title=None, sort=present,
                                scale=alt.Scale(domain=present, range=[DETECTOR_COLOURS[d] for d in present]),
                                legend=alt.Legend(orient="top")),
                tooltip=[alt.Tooltip("detector:N", title="Detector"), alt.Tooltip("level:N", title="Banks"),
                         alt.Tooltip("metric:N", title="Metric"), alt.Tooltip("score:Q", title="Average", format=".0%"),
                         alt.Tooltip("banks:Q", title="Number of banks")],
            )
            # About 26px per bar: a 24px bar plus a 2px gap; 35% of each group is air.
            .properties(width=round(2 * len(present) * 26 / 0.65), height=240)
            .facet(column=alt.Column("metric:N", title=None, sort=["Precision", "Recall"],
                                     header=alt.Header(labelFontSize=14, labelFontWeight="bold")))
            .configure_view(stroke=None)
        )
        st.altair_chart(chart, theme=None)
        st.caption("Precision: of everyone accused, how many were criminals. "
                   "Recall: of all criminals, how many were caught. Averages over 10 banks per level.")

        st.markdown("**The same numbers as a table** (mean ± spread over the banks):")
        if SUMMARY_FILE.exists():
            st.markdown(SUMMARY_FILE.read_text(encoding="utf-8"))
        with st.expander("Every bank, one row each"):
            st.dataframe(results, hide_index=True)


# ---- Investigate ----------------------------------------------------------
with investigate:
    forest, network = load_rankings()
    features = load_features()
    agent_run = load_agent_run()

    suspects = list(forest.index[:10])
    customer_id = st.selectbox(
        "Pick a customer (Isolation Forest's top 10, most unusual first)", suspects,
        format_func=lambda c: f"{c}   (oddness rank {suspects.index(c) + 1})",
    )
    profile = customers.set_index("customer_id").loc[customer_id]

    c1, c2, c3 = st.columns(3)
    c1.metric("Isolation Forest rank", f"#{list(forest.index).index(customer_id) + 1} of {len(forest)}")
    c2.metric("Autoencoder rank", f"#{list(network.index).index(customer_id) + 1} of {len(network)}")
    c3.metric("Usual device", profile["device"])

    st.markdown("**What the ML models see** (this customer vs. the typical customer)")
    compare = pd.DataFrame({"This customer": features.loc[customer_id], "Typical customer": features.median()})
    st.dataframe(compare.T, hide_index=False)

    st.markdown("**What a human analyst would look at:** unusual rows are marked")
    cust_logins = logins[logins.customer_id == customer_id].assign(kind="login")
    cust_txns = transactions[transactions.customer_id == customer_id].assign(kind="payment")
    salary = profile["monthly_salary"]

    def why_unusual(row):
        reasons = []
        if row["country"] != "US":
            reasons.append(f"abroad ({row['country']})")
        if int(row["time"][11:13]) < 5:
            reasons.append("night")
        if row["kind"] == "login" and row["device"] != profile["device"]:
            reasons.append("new device")
        if row.get("event") == "password_changed":
            reasons.append("password changed")
        if row["kind"] == "payment" and row["category"] == "transfer" and row["amount"] > salary / 2:
            reasons.append("large transfer")
        return ", ".join(reasons)

    timeline = pd.concat([cust_logins, cust_txns], ignore_index=True).sort_values("time")
    timeline["unusual"] = timeline.apply(why_unusual, axis=1)
    only_unusual = st.toggle("Show only unusual rows", value=True)
    shown = timeline[timeline.unusual != ""] if only_unusual else timeline
    columns = ["time", "kind", "unusual", "event", "direction", "amount", "category",
               "counterparty", "country", "device", "ip_address", "txn_id"]
    st.dataframe(shown[columns], hide_index=True)

    st.markdown("**Claude's investigation**")
    result = agent_run.get(customer_id)
    if not result:
        st.info("Claude hasn't investigated this customer yet. Saved investigations from "
                "`python agent.py` are replayed here, step by step.")
    elif result["error"]:
        st.error(f"No verdict: {result['error']}")
    else:
        verdict = result["details"]
        label = "🚨 FRAUD" if verdict["verdict"] == "fraud" else "✅ NOT FRAUD"
        with st.container(border=True):
            st.markdown(f"### {label}  ·  {verdict['confidence']} confidence")
            st.write(verdict["summary"])
            st.markdown("**Evidence**\n" + "\n".join(f"- {e}" for e in verdict["evidence"]))
            st.markdown(f"**Policies cited:** {', '.join(verdict['policies_cited']) or 'none'}")
            st.caption(f"{result['turns']} turns · about ${result['cost_usd']:.2f} · "
                       "a human fraud officer makes the final decision")
        with st.expander(f"Replay all {len(result['steps'])} steps"):
            for step in result["steps"]:
                st.markdown(f"**{step['kind']}**")
                if step["kind"] in ("run_sql", "result", "error"):
                    st.code(step["text"], language="sql" if step["kind"] == "run_sql" else None)
                else:
                    st.write(step["text"])

# ---- Policy search ----------------------------------------------------------
with policies_tab:
    st.subheader("Search the bank's fraud policies (the agent's RAG tool)")
    question = st.text_input("Ask a question", "Customer logged in from abroad on their own phone and paid for meals")
    if question.strip():
        for hit in load_policy_search().search(question):
            with st.container(border=True):
                st.markdown(f"**{hit['source']}**  ·  match {hit['score']:.2f}")
                st.write(hit["text"])

# ---- About ----------------------------------------------------------------
with about:
    st.subheader("Responsible AI")
    st.markdown(
        """
- **Fairness:** the agent decides only from behaviour (logins, devices, countries, times, money),
  never from a customer's name, employer or salary level.
- **Explainability:** every verdict comes with checkable evidence and the policy it relied on.
- **Human oversight:** the agent recommends; a human fraud officer decides before any account is frozen.
- **Safety:** the agent's SQL runs on a read-only connection, one SELECT at a time, with row and time limits.
- **Privacy:** all data is synthetic. No real customer data is used anywhere.
"""
    )
    st.subheader("Limitations")
    st.markdown(
        """
- The fraud and the traps are generated by rules I wrote, so real fraud will be more varied.
- 3 fraud cases per bank is a small number; that is why every result is averaged over 10 banks.
- Policy search uses TF-IDF, which matches words, not meaning.
"""
    )
