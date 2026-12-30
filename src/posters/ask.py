"""Ask a question about the whole collection. The answer cites the posters it uses.

    python -m posters.ask "How did posters ask women to help the war effort?"
    python -m posters.ask --examples          # the example questions shown in the demo

The model only sees the posters that search returned. Any citation of a poster
it was not shown is removed and counted, so made-up sources do not get through.
"""

from __future__ import annotations

import argparse
import re

from posters import config
from posters.io import append_jsonl, read_jsonl, write_jsonl
from posters.llm import LLM, add_provider_args, default_llm
from posters.schema import Answer
from posters.search import Index, load_index

EXAMPLES = [
    "How did posters ask women to help the war effort?",
    "What did posters tell people to do with food?",
    "How are Germans shown on these posters?",
    "Which posters ask people to buy bonds, and what do they promise in return?",
    "What did posters ask children and young people to do?",
]

SYSTEM = (
    "You answer questions about a collection of World War I posters. Use only the posters given. "
    "Cite every poster you use by its id in square brackets, like [2002712001]. "
    "If the posters do not answer the question, say so plainly."
)


def context(index: Index, ids: list[str]) -> str:
    blocks = []
    for i in ids:
        r = index.records[i]
        head = ", ".join(str(x) for x in (r.get("year"), r.get("country"), r.get("poster_type")) if x)
        blocks.append(
            f"[{i}] {r.get('title', '')} ({head})\nText: {r.get('english_translation', '')[:1200]}\n"
            f"Summary: {r.get('summary', '')}"
        )
    return "\n\n".join(blocks)


def split_citations(text: str) -> str:
    """'[a, b; c]' -> '[a] [b] [c]', so every source is its own link."""
    return re.sub(
        r"\[(\w+(?:\s*[,;]\s*\w+)+)\]", lambda m: " ".join(f"[{x}]" for x in re.split(r"\s*[,;]\s*", m.group(1))), text
    )


def ask(question: str, index: Index, llm: LLM, k: int = 8) -> dict:
    hits = index.search(question, k)
    shown = [h.id for h in hits]
    if not shown:
        return {
            "question": question,
            "answer": "No posters matched this question.",
            "cited_ids": [],
            "dropped_ids": [],
            "retrieved": [],
        }
    prompt = f"Posters:\n\n{context(index, shown)}\n\nQuestion: {question}"
    out = llm.json(prompt, Answer, system=SYSTEM, step="ask", ref=question[:60])

    answer = split_citations(out.answer)
    cited = set(out.cited_ids) | set(re.findall(r"\[(\w+)\]", answer))
    dropped = sorted(c for c in cited if c not in shown)
    text = answer
    for d in dropped:
        text = text.replace(f"[{d}]", "")
    text = re.sub(r"\s{2,}", " ", text)
    text = re.sub(r"\s*(,\s*)?\b(and|or)\s*([.;])", r"\3", text)  # "see [a] and [b]." with [b] removed
    text = re.sub(r"\s+([.,;])", r"\1", text).strip()
    return {
        "question": question,
        "answer": text,
        "cited_ids": sorted(c for c in cited if c in shown),
        "dropped_ids": dropped,
        "retrieved": shown,
    }


def main(argv: list[str] | None = None) -> None:
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("question", nargs="?")
    p.add_argument("--examples", action="store_true", help="answer the demo questions and save them")
    p.add_argument("--embeddings", action="store_true")
    add_provider_args(p)
    a = p.parse_args(argv)
    index, llm = load_index(a.embeddings), default_llm(a.provider, a.model)
    if a.examples:
        rows = [ask(q, index, llm) for q in EXAMPLES]
        write_jsonl(config.QA_FILE, rows)
        for r in rows:
            print(f"\nQ: {r['question']}\nA: {r['answer']}\n   cites {len(r['cited_ids'])}, removed {r['dropped_ids']}")
        return
    if not a.question:
        p.error("give a question or --examples")
    r = ask(a.question, index, llm)
    old = [x for x in read_jsonl(config.QA_FILE) if x["question"] != r["question"]]
    write_jsonl(config.QA_FILE, old)
    append_jsonl(config.QA_FILE, r)
    print(r["answer"])
    if r["dropped_ids"]:
        print(f"(removed citations to posters the model was not shown: {r['dropped_ids']})")


if __name__ == "__main__":
    main()
