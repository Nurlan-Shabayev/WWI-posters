"""Two people from the time talk about a poster. A third agent checks their facts.

    python -m posters.roleplay --id 2002712001
    python -m posters.roleplay --id 2002712001 --first "a German soldier" --second "a Belgian citizen"
    python -m posters.roleplay --sample 10        # ten random posters, then a summary

1. Personas: by default the model picks someone the poster speaks to and someone
   at the same time with a different view. You can describe them yourself.
2. Conversation: the two take turns. Each turn is a separate call that sees only
   the poster, its own character and what has been said.
3. Fact check: a checker agent lists every factual claim about the poster and
   marks it supported, not on the poster, or contradicting it. Opinions are fine,
   invented facts are what we want to catch.
"""

from __future__ import annotations

import argparse
import json
import random

from posters import config
from posters.extract import load_records
from posters.llm import LLM, add_provider_args, llm_from_args
from posters.schema import FactCheck, Persona, Personas

RULES = (
    "Speak in plain everyday words, one to three sentences. You live in {year} and know nothing that happened "
    "later. Say what you think and feel. When you mention what the poster says, stick to what is printed on it. "
    "People of the time could hold harsh views, but do not use slurs or hateful language."
)


def poster_facts(rec: dict) -> str:
    return (
        f"Poster title: {rec.get('title', '')}\n"
        f"Printed text in English: {rec.get('english_translation', '')[:1500]}\n"
        f"What it asks: {rec.get('call_to_action') or rec.get('summary', '')}\n"
        f"Country: {rec.get('country') or 'unknown'}. Year: {rec.get('year') or 'unknown'}."
    )


def make_personas(llm: LLM, pid: str, rec: dict, first: str | None, second: str | None) -> Personas:
    want = (
        f"First person: {first}. Second person: {second}."
        if first and second
        else "First person: an ordinary person the poster speaks to, at that time and place. "
        "Second person: someone at the same time with a different view of its message, for example from "
        "another country, a different class, or someone who doubts it."
    )
    prompt = (
        f"{poster_facts(rec)}\n\nCreate two realistic people from {rec.get('year') or 'the war years'} "
        f"who look at this poster together. {want} Give each a first name."
    )
    return llm.json(prompt, Personas, step="personas", ref=pid)


def turn_prompt(me: Persona, other: Persona, rec: dict, history: list[dict]) -> str:
    said = "\n".join(f"{t['speaker']}: {t['text']}" for t in history) or "(nobody has spoken yet)"
    return (
        f"You are {me.name}, {me.age}, {me.role} in {me.country}. {me.viewpoint}\n"
        f"You are looking at this poster with {other.name}, {other.age}, {other.role} from {other.country}.\n\n"
        f"{poster_facts(rec)}\n\n{RULES.format(year=rec.get('year') or 1917)}\n\n"
        f"Conversation so far:\n{said}\n\nWrite only what {me.name} says next."
    )


def check_prompt(rec: dict, turns: list[dict]) -> str:
    talk = "\n".join(f"{t['speaker']}: {t['text']}" for t in turns)
    return (
        f"Poster transcription:\n{rec.get('transcription', '')[:2000]}\n\nEnglish:\n"
        f"{rec.get('english_translation', '')[:2000]}\n\nConversation:\n{talk}\n\n"
        "List every factual claim the speakers make about what the poster says or shows. Skip opinions and "
        "feelings. For each, say if the poster supports it, does not mention it, or contradicts it."
    )


def roleplay(
    llm: LLM, pid: str, rec: dict, turns: int = 6, first: str | None = None, second: str | None = None
) -> dict:
    people = make_personas(llm, pid, rec, first, second)
    a, b = people.first, people.second
    history: list[dict] = []
    for t in range(turns):
        me, other = (a, b) if t % 2 == 0 else (b, a)
        text = llm.text(turn_prompt(me, other, rec, history), step="turn", ref=pid).strip()
        text = text.removeprefix(f"{me.name}:").strip().strip('"')
        history.append({"speaker": me.name, "text": text})
    check = llm.json(check_prompt(rec, history), FactCheck, step="factcheck", ref=pid)
    claims = [c.model_dump() for c in check.claims]
    supported = sum(c["verdict"] == "supported" for c in claims)
    return {
        "id": pid,
        "personas": [a.model_dump(), b.model_dump()],
        "turns": history,
        "fact_check": claims,
        "claims": len(claims),
        "supported_share": supported / len(claims) if claims else None,
        "flagged": len(claims) - supported,
    }


def save(result: dict) -> None:
    config.ROLEPLAY_DIR.mkdir(parents=True, exist_ok=True)
    (config.ROLEPLAY_DIR / f"{result['id']}.json").write_text(
        json.dumps(result, indent=2, ensure_ascii=False), encoding="utf-8"
    )


def summarise() -> dict:
    rows = [json.loads(p.read_text(encoding="utf-8")) for p in sorted(config.ROLEPLAY_DIR.glob("*.json"))]
    claims = sum(r["claims"] for r in rows)
    flagged = sum(r["flagged"] for r in rows)
    out = {
        "conversations": len(rows),
        "claims": claims,
        "flagged": flagged,
        "supported_share": (claims - flagged) / claims if claims else None,
    }
    config.REPORT_DIR.mkdir(parents=True, exist_ok=True)
    text = (
        f"# Role-play fact check\n\n{out['conversations']} conversations, {claims} factual claims about the "
        f"posters. The checker marked {flagged} as not on the poster or contradicting it"
        + (f" ({100 * flagged / claims:.0f}%)." if claims else ".")
        + "\n"
    )
    (config.REPORT_DIR / "roleplay.md").write_text(text, encoding="utf-8")
    return out


def print_result(r: dict) -> None:
    for p in r["personas"]:
        print(f"{p['name']}, {p['age']}, {p['role']}, {p['country']}: {p['viewpoint']}")
    print()
    for t in r["turns"]:
        print(f"{t['speaker']}: {t['text']}\n")
    for c in r["fact_check"]:
        mark = {"supported": "ok", "not_in_poster": "NOT ON POSTER", "contradicts": "CONTRADICTS"}[c["verdict"]]
        print(f"  [{mark}] {c['speaker']}: {c['claim']} ({c['note']})")


def main(argv: list[str] | None = None) -> None:
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--id", help="poster id")
    p.add_argument("--sample", type=int, help="run on this many random posters")
    p.add_argument("--first", help='describe the first person, e.g. "a German soldier"')
    p.add_argument("--second", help='describe the second person, e.g. "a Belgian citizen"')
    p.add_argument("--turns", type=int, default=6)
    p.add_argument("--redo", action="store_true", help="redo conversations that are already saved")
    add_provider_args(p)
    a = p.parse_args(argv)
    recs = load_records()
    llm = llm_from_args(a)
    if a.sample:
        ids = sorted(recs)
        random.Random(config.RANDOM_STATE).shuffle(ids)
        for pid in ids[: a.sample]:
            if (config.ROLEPLAY_DIR / f"{pid}.json").exists() and not a.redo:
                print(f"  already done {pid}")
                continue
            save(roleplay(llm, pid, recs[pid], a.turns, a.first, a.second))
            print(f"  done {pid}")
        print(json.dumps(summarise(), indent=1))
        return
    if not a.id or a.id not in recs:
        p.error("give --id of an extracted poster, or --sample N")
    r = roleplay(llm, a.id, recs[a.id], a.turns, a.first, a.second)
    save(r)
    summarise()
    print_result(r)


if __name__ == "__main__":
    main()
