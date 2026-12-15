"""
policy_search.py - Stage 4: RAG, so the agent follows the bank's rules.

RAG means Retrieval-Augmented Generation:
  1. Retrieval:  find the few paragraphs of the bank's policy documents
                 that match a question.
  2. Generation: the AI reads those paragraphs before it answers, so its
                 decision follows the bank's rules and can quote them.

How the search works:
  - Every policy file in policies/ is cut into chunks, one per "## " section.
  - TF-IDF turns each chunk into numbers: words that are frequent in a chunk
    but rare in the others (like "device" or "password") count the most.
  - The question is turned into numbers the same way, and the chunks whose
    numbers are closest to the question's (cosine similarity) win.

TF-IDF needs no internet and no API key. Later we can swap in embeddings
and measure which retrieval works better.

Run it with:   python policy_search.py
"""

from pathlib import Path

from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.metrics.pairwise import cosine_similarity

POLICY_DIR = Path(__file__).parent / "policies"


def load_chunks(policy_dir=POLICY_DIR):
    """Cut every policy file into one chunk per '## ' section."""
    chunks = []
    for path in sorted(policy_dir.glob("*.md")):
        lines = path.read_text(encoding="utf-8").splitlines()
        title = lines[0].lstrip("# ").strip()  # e.g. "Policy FP-01: Account takeover"
        section, body = "Overview", []
        for line in lines[1:] + ["## (end)"]:
            if line.startswith("## "):
                text = " ".join(body).strip()
                if text:
                    chunks.append({"source": f"{title} > {section}", "text": text})
                section, body = line[3:].strip(), []
            elif line.strip():
                body.append(line.strip())
    return chunks


class PolicySearch:
    """Builds the TF-IDF index once, then answers many questions quickly."""

    def __init__(self, policy_dir=POLICY_DIR):
        self.chunks = load_chunks(policy_dir)
        self.vectorizer = TfidfVectorizer(stop_words="english", ngram_range=(1, 2), sublinear_tf=True)
        # Each chunk's title words count too, so "travel" finds the travel policy.
        self.matrix = self.vectorizer.fit_transform(
            [f"{c['source']} {c['text']}" for c in self.chunks]
        )

    def search(self, question, how_many=3):
        """Return the best-matching chunks, best first, with a 0-1 score."""
        scores = cosine_similarity(self.vectorizer.transform([question]), self.matrix)[0]
        best = scores.argsort()[::-1][:how_many]
        return [{**self.chunks[i], "score": round(float(scores[i]), 3)} for i in best if scores[i] > 0]

    def search_as_text(self, question, how_many=3):
        """The same search, written as text for the agent to read."""
        results = self.search(question, how_many)
        if not results:
            return "No policy matched. Try other words."
        return "\n\n".join(f"[{r['source']}]\n{r['text']}" for r in results)


def main():
    search = PolicySearch()
    print(f"Loaded {len(search.chunks)} chunks from {POLICY_DIR.name}/\n")
    questions = [
        "Customer logged in from Canada on their own phone and paid for meals and a hotel",
        "Password changed at night, then a big transfer to a new person",
        "Can I use the customer's employer as evidence?",
    ]
    for question in questions:
        print(f"Q: {question}")
        for r in search.search(question):
            print(f"   {r['score']:.3f}  {r['source']}")
        print()


if __name__ == "__main__":
    main()
