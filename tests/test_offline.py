"""
Offline tests: check the whole project works WITHOUT calling the Claude API.

The trick is a FakeClaude: it plays back replies we wrote by hand, in the
same shape the real API uses. So we can test the agent loop for free, and
prove it handles tool calls, tool errors and the final verdict correctly.

Run with:   python -m unittest discover tests -v
"""

import unittest
from pathlib import Path
from types import SimpleNamespace

import agent
import plant_fraud
import sql_tool
from policy_search import PolicySearch


def setUpModule():
    """On a fresh copy (for example GitHub's test server) the bank isn't built yet: build it."""
    if not Path(sql_tool.DB_FILE).exists():
        plant_fraud.build_bank()


# ---- tiny helpers that build replies shaped like the real API's ----------

def usage():
    return SimpleNamespace(input_tokens=1000, output_tokens=200,
                           cache_creation_input_tokens=0, cache_read_input_tokens=0)


def reply(*blocks, stop_reason="tool_use"):
    return SimpleNamespace(content=list(blocks), stop_reason=stop_reason, usage=usage())


def thinking(text):
    return SimpleNamespace(type="thinking", thinking=text)


def text(words):
    return SimpleNamespace(type="text", text=words)


def tool(call_id, name, **tool_input):
    return SimpleNamespace(type="tool_use", id=call_id, name=name, input=tool_input)


VERDICT = dict(customer_id="C010", verdict="fraud", confidence="high",
               summary="Takeover: foreign login, password change, big transfer.",
               evidence=["2026-11-20 01:29 login_failed from AU on a new device"],
               policies_cited=["FP-01"])


class FakeClaude:
    """Stands in for anthropic.Anthropic(). Plays back scripted replies."""

    def __init__(self, replies):
        self.replies = list(replies)
        self.requests = []
        self.beta = SimpleNamespace(messages=SimpleNamespace(create=self._create))

    def _create(self, **request):
        # Copy the messages: the agent keeps adding to the same list later.
        self.requests.append({**request, "messages": list(request["messages"])})
        return self.replies.pop(0)


def quiet(_line):
    pass


class TestAgentLoop(unittest.TestCase):

    def setUp(self):
        self.policies = PolicySearch()

    def test_full_investigation(self):
        fake = FakeClaude([
            reply(thinking("Check the night logins first."),
                  tool("t1", "run_sql", query="SELECT country, device FROM logins "
                                              "WHERE customer_id='C010' AND time LIKE '2026-11-20 01%'")),
            reply(tool("t2", "search_policy", question="password change then big transfer")),
            reply(tool("t3", "submit_verdict", **VERDICT)),
        ])
        result = agent.investigate("C010", fake, self.policies, log=quiet)

        self.assertEqual(result["verdict"], "fraud")
        self.assertIsNone(result["error"])
        self.assertEqual(result["turns"], 3)

        # The SQL really ran on bank.db, and its answer went back to Claude.
        sql_answer = fake.requests[1]["messages"][-1]["content"][0]
        self.assertEqual(sql_answer["tool_use_id"], "t1")
        self.assertIn("AU", sql_answer["content"])
        self.assertFalse(sql_answer["is_error"])

        # The policy search found the account takeover policy.
        policy_answer = fake.requests[2]["messages"][-1]["content"][0]
        self.assertIn("FP-01", policy_answer["content"])

        # Every request uses the right model, the fallback and no forced tool choice.
        for request in fake.requests:
            self.assertEqual(request["model"], "claude-opus-5-5")
            self.assertEqual(request["fallbacks"], "default")
            self.assertNotIn("tool_choice", request)

    def test_bad_sql_is_sent_back_as_an_error(self):
        fake = FakeClaude([
            reply(tool("t1", "run_sql", query="DROP TABLE logins")),
            reply(tool("t2", "submit_verdict", **VERDICT)),
        ])
        result = agent.investigate("C010", fake, self.policies, log=quiet)
        error_answer = fake.requests[1]["messages"][-1]["content"][0]
        self.assertTrue(error_answer["is_error"])
        self.assertIn("read-only", error_answer["content"])
        self.assertEqual(result["verdict"], "fraud")

    def test_reminds_once_then_gives_up(self):
        fake = FakeClaude([
            reply(text("I think it is fraud."), stop_reason="end_turn"),
            reply(text("Yes, fraud."), stop_reason="end_turn"),
        ])
        result = agent.investigate("C010", fake, self.policies, log=quiet)
        self.assertEqual(fake.requests[1]["messages"][-1]["content"],
                         "Please finish by calling submit_verdict.")
        self.assertIsNone(result["verdict"])
        self.assertIn("without a verdict", result["error"])

    def test_refusal_stops_safely(self):
        fake = FakeClaude([reply(stop_reason="refusal")])
        result = agent.investigate("C010", fake, self.policies, log=quiet)
        self.assertIsNone(result["verdict"])
        self.assertIn("declined", result["error"])

    def test_cost_estimate(self):
        totals = {"input": 1_000_000, "output": 0, "cache_write": 0, "cache_read": 0}
        self.assertEqual(agent.estimate_cost(totals), 4.0)


class TestSqlTool(unittest.TestCase):

    def test_blocks_writes(self):
        for query in ["DELETE FROM logins", "SELECT 1; DROP TABLE logins", "PRAGMA table_info(logins)"]:
            with self.assertRaises(sql_tool.QueryRejected):
                sql_tool.run_sql(query)

    def test_database_itself_is_read_only(self):
        import sqlite3
        with self.assertRaises(sqlite3.OperationalError):
            sql_tool.run_sql("WITH x AS (SELECT 1) DELETE FROM logins")

    def test_limits_rows(self):
        self.assertIn("only the first", sql_tool.run_sql("SELECT * FROM transactions"))

    def test_answer_key_is_not_in_the_database(self):
        tables = sql_tool.run_sql("SELECT name FROM sqlite_master WHERE type='table'")
        self.assertEqual(sorted(tables.splitlines()[1:]), ["customers", "logins", "transactions"])


class TestPolicySearch(unittest.TestCase):

    def test_fairness_question_finds_fairness_rule(self):
        best = PolicySearch().search("Can I use the customer's employer as evidence?")[0]
        self.assertIn("Fairness", best["source"])


class TestNeuralNet(unittest.TestCase):

    def test_same_seed_same_suspects(self):
        import neural_net
        first, second = neural_net.find_suspects(), neural_net.find_suspects()
        self.assertEqual(list(first.index), list(second.index))

    def test_does_not_memorise(self):
        # The first version rebuilt everyone perfectly (all errors 0.0).
        # Out-of-fold scoring must give the most unusual customer a clear error.
        import neural_net
        self.assertGreater(neural_net.find_suspects(1)["rebuild_error"].iloc[0], 0.5)


class TestBankBuilder(unittest.TestCase):

    def test_hard_bank_is_reproducible_and_complete(self):
        import tempfile
        from pathlib import Path
        import plant_fraud
        with tempfile.TemporaryDirectory() as folder:
            keys = []
            for run in (1, 2):
                _, _, key = plant_fraud.build_bank(
                    seed=3, level="hard", db_file=str(Path(folder) / f"b{run}.db"),
                    answer_key_file=str(Path(folder) / f"k{run}.json"))
                keys.append(key)
        self.assertEqual(keys[0], keys[1])                       # same seed, same bank
        self.assertEqual(len(keys[0]["fraud"]), 3)
        self.assertEqual(len(keys[0]["innocent_but_strange"]), 13)
        ids = [c["customer_id"] for c in keys[0]["fraud"] + keys[0]["innocent_but_strange"]]
        self.assertEqual(len(ids), len(set(ids)))                # 16 different customers


class TestWebApp(unittest.TestCase):

    def test_app_runs_without_errors(self):
        from streamlit.testing.v1 import AppTest
        app = AppTest.from_file("../app.py", default_timeout=120).run()  # relative to this file
        self.assertEqual(len(app.exception), 0)
        self.assertEqual([t.label for t in app.tabs],
                         ["Overview", "Scoreboard", "Investigate a customer", "Policy search", "About"])


if __name__ == "__main__":
    unittest.main()
