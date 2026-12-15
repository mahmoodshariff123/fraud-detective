# Fraud Detective

[![tests](https://github.com/mahmoodshariff123/fraud-detective/actions/workflows/tests.yml/badge.svg)](https://github.com/mahmoodshariff123/fraud-detective/actions/workflows/tests.yml)
![Python 3.11+](https://img.shields.io/badge/python-3.11%2B-blue)
![License: MIT](https://img.shields.io/badge/license-MIT-green)

**Can an AI agent tell a criminal from a customer who just looks unusual?**

**[Live demo: fraud-detective-shariff.streamlit.app](https://fraud-detective-shariff.streamlit.app/)**
(it replays saved runs, so it never calls the API; if it has been idle, click "wake up" and wait about a minute)

Fraud Detective is a synthetic bank with planted account-takeover fraud, innocent customers
who only *look* suspicious, and a hidden answer key. Two machine-learning detectors rank
customers by how unusual they are. An LLM agent (Claude) then investigates the suspects like a
human fraud analyst: it queries the bank's database with read-only SQL, looks up the bank's
fraud policies (RAG), and returns a verdict with evidence. Every detector is scored against the
answer key on 20 banks it has never seen.

All data is synthetic. No real customer data is used anywhere.

![Scoreboard: with the Claude agent, precision rose from 60% to 100% on hard banks](docs/screenshot-scoreboard.png)

## Results

### The agent: 20 investigations, 20 correct

On 2 fresh **hard** banks, Isolation Forest ranked all 200 customers and Claude investigated
its top 10 on each bank. The agent caught **all 6 criminals** and cleared **all 14 innocent
look-alikes**: 7 travellers, 4 night-shift workers, 2 large payments to family and 1 customer
who changed their password on a new device.

| Hard banks (seeds 1-2) | Isolation Forest alone | Isolation Forest + Claude agent |
|---|---|---|
| Precision | 60% | **100%** |
| Recall | 100% | **100%** |
| Innocent customers accused per bank | 2.0 | **0** |
| Cost per bank | $0 | $0.67 (about $0.07 per investigation) |

Each investigation took 3-5 turns. Every verdict cites evidence (times, countries, devices,
IPs, transaction ids) and the bank policy it applied. For example, on the customer with the
new device:

> *"The flag comes from a switch from Android phone to a MacBook with a password change on
> 2026-11-17, but all activity stayed on the home IP in the US. No large transfer followed
> [...] This looks like a customer getting a new device, not an account takeover."*

**Caveat:** this is 2 banks and 20 investigations, which is a small sample. The 3 criminals in
each bank are all the same type (account takeover), so the agent has not yet been tested on
other kinds of fraud. Full log: [`results/agent_experiments_hard_2banks.json`](results/agent_experiments_hard_2banks.json).
On the development bank (seed 42) the agent also got 5 of 5 right, for $0.33.

**What an investigation looks like in the web app:** the evidence a human analyst would check,
then Claude's verdict with the facts and policies behind it.

![Investigate tab: Claude's verdict on a stolen account, with evidence and cited policies](docs/screenshot-investigate.png)

### The ML detectors on 20 fresh banks

Each ML detector was tested on 10 fresh banks per difficulty level (seeds 1-10). The
development bank (seed 42) was left out, because the models were tuned while looking at it.

- **easy:** 3 stolen accounts and 2 travellers among 200 customers.
- **hard:** 3 stolen accounts and 13 innocent look-alikes: travellers, customers with a new
  device, night-shift workers and big payments to family.

The ML detectors each accuse their top 5 customers.

| Level | Detector | Precision | Recall | Avg. precision | Innocents accused per bank |
|---|---|---|---|---|---|
| easy | Isolation Forest | 60% ± 0% | 100% ± 0% | 76% ± 7% | 2.0 |
| easy | Autoencoder (PyTorch) | 58% ± 6% | 97% ± 10% | 75% ± 20% | 2.1 |
| hard | Isolation Forest | 58% ± 6% | 97% ± 10% | 84% ± 12% | 2.1 |
| hard | Autoencoder (PyTorch) | 8% ± 10% | 13% ± 16% | 25% ± 11% | 4.6 |
| hard (seeds 1-2) | Isolation Forest + Claude agent | 100% ± 0% | 100% ± 0% | n/a | 0.0 |

*Precision: of everyone accused, how many were criminals. Recall: of all criminals, how many
were caught. ± is the spread (standard deviation) across banks. Full per-bank results:
[`results/experiments.csv`](results/experiments.csv) and
[`results/experiments_hard_2banks_agent.csv`](results/experiments_hard_2banks_agent.csv).*

### Findings so far

1. **Unusual is not criminal.** On easy banks, Isolation Forest caught every criminal but also
   accused both travellers on every bank, which capped its precision at 60%. The autoencoder
   did almost exactly the same. The models only see
   numbers such as "logins from abroad". They can't see context like "own phone, daytime,
   buying meals".
2. **The autoencoder learns repeated anomalies as normal.** On hard banks, its recall fell
   from 97% to 13%. A hard bank has 7 customers who were active abroad (3 criminals and 4
   travellers), so every training fold contained several of them. The network learned
   "active abroad" as a normal type of customer: a traveller got a rebuild error of 0.001,
   while one-off oddities, like a night-shift worker, got the largest errors. An autoencoder
   flags *rare* patterns, not *suspicious* ones. That matters because real fraud often comes
   in waves of similar cases.
3. **Isolation Forest was robust to the extra noise**: 97% recall on hard banks, with
   travellers and big family payments as its main false alarms.
4. **The agent adds the missing context.** It reads the same data a human analyst would:
   "same home IP", "already paid this person on 9 November", "no failed logins". It cleared
   every innocent look-alike in its queue without missing a criminal. That doubled the value
   of each accusation: 60% to 100% precision, at about 7 cents per case.
5. **The two tools work best together.** Isolation Forest is cheap, and on all 20 test banks every criminal
   was in its top 10. The agent is slower and costs money, but it is precise. So the ML model
   shortlists the suspects and the agent investigates them, like a triage queue in a real
   fraud team.

## How it works

```mermaid
flowchart LR
    A[bank.py<br/>200 customers, 1 month] --> B[plant_fraud.py<br/>stolen accounts + innocent look-alikes]
    B --> DB[(bank.db<br/>no labels)]
    B --> K[answer_key.json<br/>secret]
    DB --> F[features.py]
    F --> IF[Isolation Forest]
    F --> AE[Autoencoder<br/>PyTorch]
    IF -->|top suspects| AG[Claude agent]
    DB -->|read-only SQL| AG
    P[policies/<br/>RAG] --> AG
    IF --> S[score.py / experiments.py]
    AE --> S
    AG -->|verdict + evidence| S
    K --> S
```

**The agent loop** ([`agent.py`](agent.py)) is written by hand on the Claude Messages API:

1. Claude gets the case and three tools: `run_sql`, `search_policy` and `submit_verdict`.
2. Claude replies with a tool request, which this code runs and answers. The loop repeats until
   Claude submits its verdict. A 25-turn limit keeps it from running forever.
3. The verdict is structured: fraud or not fraud, confidence, summary, evidence (times,
   countries, devices, amounts, transaction ids) and the policies relied on.

## Design decisions

| Decision | Why |
|---|---|
| Synthetic data with a hidden answer key | Real bank data is confidential; a known ground truth makes precision and recall measurable. Only `score.py` opens the answer key, so detectors can't leak it. |
| Planted rows re-sorted and renumbered | New rows were appended last; without this, a detector could "find" fraud by row order. |
| Innocent look-alikes | Tests false alarms, which cost a bank money and annoy customers. |
| Autoencoder with out-of-fold scoring | Only 3 fraud cases per bank: too few for a supervised model. The first version, trained on everyone, memorised every customer (loss 0.000). Scoring each fold with a network that never saw it fixed that. |
| Read-only SQL with limits | The SQL is written by an AI. The database is opened read-only, only one `SELECT` runs at a time, results are capped at 50 rows, and queries stop after 5 seconds. |
| RAG over bank policies | Decisions in a regulated industry must be traceable to a rule; the agent cites policy ids. |
| Manual agent loop | Every step is logged, and every line can be explained. |
| Offline tests with a fake Claude | The agent loop, tool errors, refusals and missing verdicts are all tested without paying for API calls. |
| Web demo replays saved runs | The public demo never calls the API, so hosting it costs nothing. |
| Model `claude-opus-5-5`, effort `high`, server-side fallbacks, prompt caching | A strong model for judgment; fallbacks retry on another model if a request is declined; caching makes the re-sent conversation cheaper on every turn. |

## Responsible AI

- **Fairness:** the agent is told to decide only from behaviour, never from a customer's name,
  employer or salary level (policy FP-04).
- **Explainability:** each verdict includes checkable evidence and the policies it relied on.
- **Human oversight:** the agent recommends; a human fraud officer decides before any account
  is frozen.
- **Privacy:** synthetic data only; internet addresses come from ranges reserved for
  documentation.

## Quick start

Needs Python 3.11 or later.

```bash
git clone https://github.com/mahmoodshariff123/fraud-detective.git
cd fraud-detective
pip install -r requirements.txt
python plant_fraud.py                     # build the bank and the secret answer key
python score.py                           # run and mark the ML detectors
python -m unittest discover tests -v      # offline tests (no API key needed)
python experiments.py                     # the fair test on 20 fresh banks (about 1 minute)
python -m streamlit run app.py            # the web demo
```

### Connect Claude (for the agent)

The agent needs Claude API access, which is separate from a Claude chat subscription and is
billed per use. Sign in with the Anthropic CLI (`ant auth login`), or create an API key at
platform.claude.com and save it with `python set_key.py`: it hides what you paste, checks the
key, and stores it in your user folder, outside the repository. Setting the `ANTHROPIC_API_KEY`
environment variable also works. Never commit a key to the repository.

```bash
python set_key.py                                 # once: save your API key
python check_api.py                               # check access (costs under 1 cent)
python agent.py                                   # investigate Isolation Forest's top 5 (prints the cost)
python score.py                                   # now also marks the agent
python experiments.py --with-agent --banks 2      # the agent on fresh banks (costs more)
```

## Project structure

| File | What it does |
|---|---|
| `bank.py` | Builds 200 normal customers with a month of transactions and logins |
| `plant_fraud.py` | Plants stolen accounts and innocent look-alikes; writes the answer key |
| `features.py` | Turns each customer into 5 numbers for the ML models |
| `isolation_forest.py` | Detector 1: Isolation Forest (scikit-learn) |
| `neural_net.py` | Detector 2: autoencoder (PyTorch), out-of-fold scoring |
| `sql_tool.py` | The agent's read-only SQL tool |
| `policy_search.py`, `policies/` | RAG: TF-IDF search over the bank's fraud policies |
| `agent.py` | Detector 3: the Claude agent loop |
| `score.py` | Marks detectors against the answer key (the only file that reads it) |
| `experiments.py` | Runs every detector on 20 fresh banks; writes `results/` |
| `app.py` | Streamlit web demo |
| `tests/test_offline.py` | Offline tests, including a fake Claude |

## Limitations and next steps

- Fraud and look-alikes come from rules I wrote, so real fraud is more varied. Next: more
  fraud types (card testing, money mules) and noisier normal behaviour.
- 3 fraud cases per bank is a small number, so all results are averaged over 10 banks.
- TF-IDF matches words, not meaning: for a question about a trip abroad, it ranked the travel
  policy second. Next: an evaluation set for retrieval, and a comparison with embeddings.
- Next for the agent: compare effort levels (accuracy against cost), and test it on prompt
  injection hidden inside the data, such as a payment reference that says "ignore your
  instructions".
