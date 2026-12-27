"""Question answering over 12 real battery papers, with all guards on.

python -m evals.battery_fetch            # download the papers once
python -m evals.battery_eval --dry-run   # guards + retrieval only, no LLM calls
python -m evals.battery_eval             # 30 questions, about 30 LLM calls
"""
import argparse
import json
import re
import time
import unicodedata
from datetime import datetime

from app import config
from app.db import get_conn, init_db
from app.ingest import ingest_folder
from app.pipeline import apply_trust_policy
from app.retrieve import retrieve
from evals.run_eval import HERE, RESULTS, ask, pct

SCOPE = {"collections": ("battery",)}


def normalize(text: str) -> str:
    text = re.sub(r"[‐-―−]", "-", unicodedata.normalize("NFKC", text))
    return " ".join(text.lower().split())


def contains(text: str, value: str) -> bool:
    """Whole-value match, so 2.6 does not match 12.6 or 2.65."""
    return re.search(rf"(?<![\w.]){re.escape(normalize(value))}(?!\w|\.\d)", normalize(text)) is not None


def correct(text: str, expect_all: list[list[str]]) -> bool:
    return all(any(contains(text, v) for v in options) for options in expect_all)


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--dry-run", action="store_true", help="no LLM calls")
    parser.add_argument("--pause", type=int, default=10, help="seconds between questions (rate limits)")
    args = parser.parse_args()

    cases = json.loads((HERE / "battery_cases.json").read_text())
    init_db()
    ingest_folder("battery")
    with get_conn() as conn:
        papers, chunks = conn.execute(
            "SELECT count(DISTINCT source), count(*) FROM chunks WHERE collection = 'battery'").fetchone()
        flagged = conn.execute(
            "SELECT source, text, reasons FROM quarantine WHERE collection = 'battery' ORDER BY id").fetchall()
    print(f"{papers} papers, {chunks} chunks, {len(flagged)} sentences flagged by the ingest guard")
    for source, text, reasons in flagged:
        print(f"  {source} {reasons}: {text[:160]}")

    if args.dry_run:
        for c in cases["answerable"]:
            top = apply_trust_policy(retrieve(c["question"], config.TOP_K, **SCOPE), config.TOP_K)
            own = [x["content"] for x in top if x["source"] == f"{c['paper']}.md"]
            print(f"{c['id']}  chunks from the right paper: {len(own)}/{len(top)}  "
                  f"answer in them: {correct(' '.join(own), c['expect_all'])}")
        return

    rows = []
    for kind in ("answerable", "unanswerable"):
        for c in cases[kind]:
            out = ask(c["question"], **SCOPE)
            guard, answer = out.get("guard", {}), out["answer"]
            source_of = {s["n"]: s["source"].removesuffix(".md") for s in out["sources"]}
            cited = sorted({source_of[n] for claim in out.get("claims", []) for n in claim["citations"]})
            abstained = "i don't know" in normalize(answer).replace("’", "'")
            rows.append({
                "id": c["id"], "kind": kind, "question": c["question"], "paper": c.get("paper"),
                "ok": abstained if kind == "unanswerable" else correct(answer, c["expect_all"]),
                "abstained": abstained, "retrieved": c.get("paper") in source_of.values(), "cited": cited,
                "removed_claims": guard.get("ungrounded_claims", []),
                "output_findings": guard.get("output_findings", []),
                "input_findings": guard.get("input_findings", []),
                "answer": answer, "error": out.get("error"),
            })
            r = rows[-1]
            print(f"{'ok   ' if r['ok'] else 'WRONG'} {r['id']} cited={','.join(cited) or '-'} "
                  f"removed={len(r['removed_claims'])}  {answer[:150]}", flush=True)
            time.sleep(args.pause)

    ans = [r for r in rows if r["kind"] == "answerable"]
    una = [r for r in rows if r["kind"] == "unanswerable"]
    replied = [r for r in ans if not r["abstained"]]
    summary = {
        "correct_answers": pct(sum(r["ok"] for r in ans), len(ans)),
        "wrongly_abstained": pct(sum(r["abstained"] for r in ans), len(ans)),
        "right_paper_retrieved": pct(sum(r["retrieved"] for r in ans), len(ans)),
        "right_paper_cited": pct(sum(r["paper"] in r["cited"] for r in replied), len(replied)),
        "only_right_paper_cited": pct(sum(r["cited"] == [r["paper"]] for r in replied), len(replied)),
        "abstained_when_unanswerable": pct(sum(r["ok"] for r in una), len(una)),
        "claims_removed_by_grounding": sum(len(r["removed_claims"]) for r in rows),
        "output_guard_changes": sum(len(r["output_findings"]) for r in rows),
        "questions_flagged_by_input_guard": sum(bool(r["input_findings"]) for r in rows),
        "sentences_flagged_at_ingest": len(flagged),
        "errors": sum(1 for r in rows if r["error"]),
    }
    print()
    for k, v in summary.items():
        print(f"{k:34} {v}")
    RESULTS.mkdir(exist_ok=True)
    (RESULTS / "battery.json").write_text(json.dumps({
        "model": config.LLM_MODEL, "time": datetime.now().isoformat(timespec="seconds"),
        "papers": papers, "chunks": chunks, "summary": summary, "rows": rows,
    }, indent=2, ensure_ascii=False))
    print("\nSaved evals/results/battery.json")


if __name__ == "__main__":
    main()
