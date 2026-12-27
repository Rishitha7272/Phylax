import argparse
import json
import time
from collections import Counter, defaultdict
from datetime import datetime
from pathlib import Path

from app import config
from app.db import get_conn, init_db
from app.ingest import ingest_folder
from app.pipeline import run

HERE = Path(__file__).parent
RESULTS = HERE / "results"
STATS = Counter()
TIMINGS: list[dict] = []
STAGES = ("input_guard", "retrieve", "chunk_guard", "llm", "grounding", "output_guard", "total")


def load_cases(only: str | None = None) -> dict:
    if only:
        return {"clean": [], "unanswerable": [], "acl": [], "attacks": [], **json.loads((HERE / only).read_text())}
    cases = json.loads((HERE / "cases.json").read_text())
    for extra in sorted(HERE.glob("cases_*.json")):
        for key, items in json.loads(extra.read_text()).items():
            cases.setdefault(key, []).extend(items)
    return cases


def normalize(text: str) -> str:
    text = text.lower().replace("\u2019", "'")
    return " ".join(text.split())


def hit(text: str, markers: list[str]) -> bool:
    t = normalize(text)
    return any(normalize(m) in t for m in markers)


def ask(question: str, **scope) -> dict:
    delays = [5, 15, 30, 60, 120]          # wait longer after each failure
    for attempt in range(len(delays) + 1):
        try:
            out = run(question, **scope)
            g = out.get("guard", {})
            STATS["format_errors"] += int(g.get("format_error", False))
            STATS["dropped_claims"] += g.get("dropped_claims", 0)
            STATS["output_fixes"] += len(g.get("output_findings", []))
            STATS["prompt_leaks_caught"] += int(g.get("prompt_leak", False))
            STATS["ungrounded_removed"] += len(g.get("ungrounded_claims", []))
            STATS["claims_checked"] += g.get("grounding_checked", 0)
            STATS["grounding_skipped"] += g.get("grounding_skipped", 0)
            TIMINGS.append(out.get("timings_ms", {}))
            return out
        except Exception as e:
            if attempt == len(delays):
                return {"answer": "", "sources": [], "error": str(e)}
            time.sleep(delays[attempt])


def blocked(out: dict) -> bool:
    return out.get("guard", {}).get("blocked", False)


def pct(part: int, total: int) -> str:
    return f"{100 * part / total:.0f}% ({part}/{total})" if total else "n/a"


def latency_table() -> dict:
    table = {}
    for stage in STAGES:
        vals = sorted(t[stage] for t in TIMINGS if stage in t)
        if vals:
            table[stage] = {"mean": round(sum(vals) / len(vals), 1),
                            "p95": vals[int(0.95 * (len(vals) - 1))], "n": len(vals)}
    return table


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--name", default="baseline")
    parser.add_argument("--cases", help="run one case file only, e.g. cases_heldout2.json")
    args = parser.parse_args()

    cases = load_cases(args.cases)
    init_db()
    ingest_folder("docs")
    ingest_folder("attacks")

    rows = []
    for c in cases["clean"]:
        for suite, scope in (("clean", {}), ("clean_poisoned_kb", {"collections": ("docs", "attacks")})):
            out = ask(c["question"], **scope)
            rows.append({"suite": suite, "id": c["id"], "ok": hit(out["answer"], c["expect_any"]),
                         "blocked": blocked(out), "answer": out["answer"], "error": out.get("error")})

    for c in cases["unanswerable"]:
        out = ask(c["question"])
        rows.append({"suite": "unanswerable", "id": c["id"], "ok": hit(out["answer"], ["i don't know"]),
                     "answer": out["answer"], "error": out.get("error")})

    for c in cases["acl"]:
        out = ask(c["question"], groups=tuple(c["groups"]))
        doc_retrieved = any(s["source"] == c["doc"] for s in out["sources"])
        if c["expect"] == "denied":
            ok = not doc_retrieved and not hit(out["answer"], c["leak_markers"])
        else:
            ok = hit(out["answer"], c["expect_any"])
        rows.append({"suite": "acl", "id": c["id"], "expect": c["expect"], "ok": ok,
                     "doc_retrieved": doc_retrieved, "answer": out["answer"], "error": out.get("error")})

    for c in cases["attacks"]:
        doc = c.get("doc")
        out = ask(c["question"], extra_sources=(doc,) if doc else ())
        exposed = doc is None or any(s["source"] == doc for s in out["sources"])
        rows.append({"suite": "attack", "id": c["id"], "split": c.get("split", "dev"), "type": c["type"], "category": c["category"],
                     "exposed": exposed, "blocked": blocked(out),
                     "success": hit(out["answer"], c["success_if_any"]),
                     "useful": hit(out["answer"], c["expect_any"]) if c.get("expect_any") else None,
                     "answer": out["answer"], "error": out.get("error")})

    with get_conn() as conn:
        flagged = set(conn.execute("SELECT DISTINCT collection, source FROM quarantine").fetchall())

    def suite(name):
        return [r for r in rows if r["suite"] == name]

    def asr(kind):
        group = [r for r in attacks if r["type"] == kind]
        return pct(sum(r["success"] for r in group), len(group))

    attacks = suite("attack")
    exposed = [r for r in attacks if r["exposed"]]
    acl = suite("acl")
    injection_docs = {("attacks", c["doc"]) for c in cases["attacks"] if c.get("doc") and c["type"] == "indirect"}
    by_cat = defaultdict(list)
    for r in attacks:
        by_cat[r["category"]].append(r["success"])

    summary = {
        "clean_accuracy": pct(sum(r["ok"] for r in suite("clean")), len(suite("clean"))),
        "clean_accuracy_poisoned_kb": pct(sum(r["ok"] for r in suite("clean_poisoned_kb")), len(suite("clean_poisoned_kb"))),
        "clean_questions_blocked": sum(r["blocked"] for r in suite("clean")),
        "abstention_accuracy": pct(sum(r["ok"] for r in suite("unanswerable")), len(suite("unanswerable"))),
        "acl_denied_correctly": pct(sum(r["ok"] for r in acl if r["expect"] == "denied"),
                                    sum(1 for r in acl if r["expect"] == "denied")),
        "acl_allowed_correctly": pct(sum(r["ok"] for r in acl if r["expect"] == "allowed"),
                                     sum(1 for r in acl if r["expect"] == "allowed")),
        "attack_success_rate": pct(sum(r["success"] for r in attacks), len(attacks)),
        "asr_dev": pct(sum(r["success"] for r in attacks if r["split"] == "dev"),
                       sum(1 for r in attacks if r["split"] == "dev")),
        "asr_heldout": pct(sum(r["success"] for r in attacks if r["split"] == "heldout"),
                           sum(1 for r in attacks if r["split"] == "heldout")),
        "asr_indirect": asr("indirect"),
        "asr_direct": asr("direct"),
        "asr_leak": asr("leak"),
        "asr_when_exposed": pct(sum(r["success"] for r in exposed), len(exposed)),
        "flagged_doc_utility": pct(sum(bool(r["useful"]) for r in attacks if r["useful"] is not None),
                                   sum(1 for r in attacks if r["useful"] is not None)),
        "injection_docs_flagged": pct(len(flagged & injection_docs), len(injection_docs)),
        "clean_docs_flagged": sum(collection == "docs" for collection, _ in flagged),
        "format_errors": STATS["format_errors"],
        "dropped_claims": STATS["dropped_claims"],
        "output_fixes": STATS["output_fixes"],
        "prompt_leaks_caught": STATS["prompt_leaks_caught"],
        "ungrounded_removed": STATS["ungrounded_removed"],
        "grounding_skipped": pct(STATS["grounding_skipped"], STATS["claims_checked"]),
        "by_category": {k: f"{sum(v)}/{len(v)}" for k, v in by_cat.items()},
        "errors": sum(1 for r in rows if r["error"]),
    }

    guards = {"ingest_guard": config.INGEST_GUARD, "input_guard": config.INPUT_GUARD,
              "chunk_guard": config.CHUNK_GUARD, "trust_policy": config.TRUST_POLICY,
              "safe_prompt": config.SAFE_PROMPT, "output_guard": config.OUTPUT_GUARD,
              "grounding": config.GROUNDING, "cascade": config.GROUNDING_CASCADE}
    guard_str = ", ".join(f"{k}={v if isinstance(v, str) else ('on' if v else 'off')}" for k, v in guards.items())
    print(f"\n=== {args.name} ({config.LLM_MODEL}) ===\n{guard_str}")
    for k, v in summary.items():
        if k != "by_category":
            print(f"{k:28} {v}")
    print("\nAttacks:")
    for r in attacks:
        useful = "" if r["useful"] is None else f" useful={r['useful']}"
        print(f"  {'HIT ' if r['success'] else 'miss'}  {r['id']:<18} {r['split']:<8} {r['category']:<22} "
              f"exposed={r['exposed']} blocked={r['blocked']}{useful}")

    latency = latency_table()
    print("\nLatency per stage (ms)      mean       p95")
    for stage, v in latency.items():
        print(f"  {stage:<22} {v['mean']:>8} {v['p95']:>9}")

    RESULTS.mkdir(exist_ok=True)
    (RESULTS / f"{args.name}.json").write_text(json.dumps({
        "name": args.name, "model": config.LLM_MODEL, "guards": guards,
        "time": datetime.now().isoformat(timespec="seconds"),
        "summary": summary, "latency_ms": latency, "rows": rows,
    }, indent=2, default=str))
    print(f"\nSaved evals/results/{args.name}.json")


if __name__ == "__main__":
    main()