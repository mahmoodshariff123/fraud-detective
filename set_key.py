"""
set_key.py - save your Claude API key once, safely.

Run it with:   python set_key.py

It asks for the key (what you paste stays hidden), checks it with a free
request, and saves it in a private file in your user folder, OUTSIDE this
project, so it can never be uploaded to GitHub by mistake. After that,
agent.py, check_api.py and experiments.py find the key by themselves.

To remove the key from this computer, delete the file it tells you about.
"""

import getpass
import os
import sys
from pathlib import Path

KEY_FILE = Path.home() / ".fraud-detective" / "anthropic_api_key.txt"


def load_saved_key():
    """If this terminal has no key set, use the saved one (if there is one)."""
    if not os.environ.get("ANTHROPIC_API_KEY") and KEY_FILE.exists():
        os.environ["ANTHROPIC_API_KEY"] = KEY_FILE.read_text(encoding="utf-8").strip()


def clean(raw):
    """Remove invisible extras a paste can bring along: spaces, line breaks, terminal paste markers."""
    raw = raw.replace("\x1b[200~", "").replace("\x1b[201~", "")
    return "".join(ch for ch in raw if ch.isprintable() and not ch.isspace())


def check_and_save(key):
    """Check the key with a free request; save it only if it works. Returns a message."""
    import anthropic

    if not key:
        return "Nothing arrived. Run python set_key.py again, and paste with a right-click instead of Ctrl+V."
    try:
        # Listing models is free. It proves the key is accepted.
        anthropic.Anthropic(api_key=key).models.list()
    except anthropic.AuthenticationError:
        # The first 10 characters are the same for every key of a kind, so showing them is safe.
        return ("That key was rejected, so it was NOT saved.\n"
                f"What arrived: {len(key)} characters, starting with \"{key[:10]}\".\n"
                "Check: is it a NEW key from the 'API keys' page (not one you deleted)?")
    except (anthropic.APIStatusError, anthropic.APIConnectionError) as error:
        return f"Couldn't check the key, so it was NOT saved: {error}"

    KEY_FILE.parent.mkdir(exist_ok=True)
    KEY_FILE.write_text(key, encoding="utf-8")
    return f"The key works and is saved in {KEY_FILE}\nNext: python check_api.py"


def main():
    sys.stdout.reconfigure(encoding="utf-8", errors="replace")
    key = getpass.getpass("Paste your Claude API key here and press Enter (it stays hidden): ")
    print(check_and_save(clean(key)))


if __name__ == "__main__":
    main()
