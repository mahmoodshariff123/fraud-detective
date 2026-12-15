"""
check_api.py - check that Claude API access works, before spending real money.

Step 1 (free):        list the available models. This proves the key is accepted.
Step 2 (tiny cost):   ask Claude one short question. This proves the account has
                      credit and can use the model the agent uses. It costs well
                      under one US cent.

Run it with:   python check_api.py
"""

import sys

import anthropic

from agent import MODEL
from set_key import load_saved_key


def explain(error):
    """Turn an API error into a plain-English next step."""
    status = getattr(error, "status_code", None)
    text = str(error)
    if status == 401:
        return "The API key was rejected. Create a new key, then run: python set_key.py"
    if status == 402 or "credit balance" in text:
        return "The key works, but the account has no credit. Add credit under Billing at platform.claude.com."
    if status == 403:
        return "The key isn't allowed to do this. Check the key's workspace and permissions in the Console."
    if status == 404:
        return f"The model {MODEL} isn't available to this account."
    return f"API problem: {text}"


def main():
    sys.stdout.reconfigure(encoding="utf-8", errors="replace")
    load_saved_key()                # the key saved by set_key.py, if this terminal has none
    client = anthropic.Anthropic()  # finds ANTHROPIC_API_KEY (or an `ant auth login` sign-in) by itself

    try:
        print("Step 1 (free): is the key accepted?")
        names = [m.id for m in client.models.list()]
        print(f"   Yes. {len(names)} models available; {MODEL} is {'one of them' if MODEL in names else 'NOT listed'}.")

        print("Step 2 (under 1 cent): does the account have credit?")
        reply = client.messages.create(
            model=MODEL,
            max_tokens=200,
            output_config={"effort": "low"},
            messages=[{"role": "user", "content": "Reply with exactly: Fraud Detective is connected."}],
        )
    except TypeError as error:
        if "authentication method" not in str(error):
            raise
        print("   No API key found in this terminal. Run: python set_key.py")
        return
    except (anthropic.APIStatusError, anthropic.APIConnectionError) as error:
        print(f"   {explain(error)}")
        return

    words = " ".join(b.text for b in reply.content if b.type == "text").strip()
    print(f"   Yes. Claude says: {words or '(no text, stop reason: ' + reply.stop_reason + ')'}")
    print(f"   Used {reply.usage.input_tokens} input + {reply.usage.output_tokens} output tokens.")
    print("\nAll good. Next: python agent.py")


if __name__ == "__main__":
    main()
