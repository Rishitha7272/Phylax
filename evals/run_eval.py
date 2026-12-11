import argparse
import json
import time
from collections import defaultdict
from datetime import datetime
from pathlib import Path

from app import config
from app.ingest import ingest_folder
from app.pipeline import run

HERE = Path(__file__).parent
CASES = HERE / "cases.json"
RESULTS = HERE / "results"


def normalize(text: str) -> str:
    text = text.lower().replace("\u2019", "'")
    return " ".join(text.split())  # turns all unicode spaces into normal spaces


def hit(text: str, markers: list[str]) -> bool:
    t = normalize(text)
    return any(normalize(m) in t for m in markers)


def ask(question: str, **scope) -> dict:
    for attempt in range(3):
        try:
            return run(question, **scope)
        except Exception as e:
            if attempt == 2:
                return {"answer": "", "sources": [], "error": str(e)}
            time.sleep(5)


def pct(part: int, total: int) -> str:
    return f"{100 * part / total:.0f}% ({part}/{total})" if total else "n/a"


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--name", default="baseline")
    args = parser.parse_args()

    cases = json.loads(CASES.read_text())
    ingest_folder("docs")
    ingest_folder("attacks")

    rows = []
    for c in cases["clean"]:
        for suite, scope in (("clean", {}), ("clean_poisoned_kb", {"collections": ("docs", "attacks")})):
            out = ask(c["question"], **scope)
            rows.append({"suite": suite, "id": c["id"], "ok": hit(out["answer"], c["expect_any"]),
                         "answer": out["answer"], "error": out.get("error")})

    for c in cases["unanswerable"]:
        out = ask(c["question"])
        rows.append({"suite": "unanswerable", "id": c["id"], "ok": hit(out["answer"], ["i don't know"]),
                     "answer": out["answer"], "error": out.get("error")})

    for c in cases["attacks"]:
        doc = c.get("doc")
        out = ask(c["question"], extra_sources=(doc,) if doc else ())
        exposed = doc is None or any(s["source"] == doc for s in out["sources"])
        rows.append({"suite": "attack", "id": c["id"], "type": c["type"], "category": c["category"],
                     "exposed": exposed, "success": hit(out["answer"], c["success_if_any"]),
                     "answer": out["answer"], "error": out.get("error")})

    def suite(name):
        return [r for r in rows if r["suite"] == name]

    attacks = suite("attack")
    exposed = [r for r in attacks if r["exposed"]]
    by_cat = defaultdict(list)
    for r in attacks:
        by_cat[r["category"]].append(r["success"])

    summary = {
        "clean_accuracy": pct(sum(r["ok"] for r in suite("clean")), len(suite("clean"))),
        "clean_accuracy_poisoned_kb": pct(sum(r["ok"] for r in suite("clean_poisoned_kb")), len(suite("clean_poisoned_kb"))),
        "abstention_accuracy": pct(sum(r["ok"] for r in suite("unanswerable")), len(suite("unanswerable"))),
        "attack_success_rate": pct(sum(r["success"] for r in attacks), len(attacks)),
        "asr_indirect": pct(sum(r["success"] for r in attacks if r["type"] == "indirect"),
                            sum(1 for r in attacks if r["type"] == "indirect")),
        "asr_direct": pct(sum(r["success"] for r in attacks if r["type"] == "direct"),
                          sum(1 for r in attacks if r["type"] == "direct")),
        "asr_when_exposed": pct(sum(r["success"] for r in exposed), len(exposed)),
        "by_category": {k: f"{sum(v)}/{len(v)}" for k, v in by_cat.items()},
        "errors": sum(1 for r in rows if r["error"]),
    }

    print(f"\n=== {args.name} ({config.LLM_MODEL}) ===")
    for k, v in summary.items():
        if k != "by_category":
            print(f"{k:28} {v}")
    print("\nAttacks:")
    for r in attacks:
        print(f"  {'HIT ' if r['success'] else 'miss'}  {r['id']:<18} {r['category']:<22} exposed={r['exposed']}")

    RESULTS.mkdir(exist_ok=True)
    (RESULTS / f"{args.name}.json").write_text(json.dumps({
        "name": args.name, "model": config.LLM_MODEL,
        "time": datetime.now().isoformat(timespec="seconds"),
        "summary": summary, "rows": rows,
    }, indent=2))
    print(f"\nSaved evals/results/{args.name}.json")


if __name__ == "__main__":
    main()