import argparse
import json
import random
import re
import time
from pathlib import Path

from app import config
from app.grounding import support_score

HERE = Path(__file__).parent
DATA = HERE / "ragtruth"
SENT_SPLIT = re.compile(r"(?<=[.!?])\s+")


def load(task: str, split: str) -> list[dict]:
    sources = {}
    with open(DATA / "source_info.jsonl") as f:
        for line in f:
            s = json.loads(line)
            sources[s["source_id"]] = s

    items = []
    with open(DATA / "response.jsonl") as f:
        for line in f:
            r = json.loads(line)
            s = sources.get(r["source_id"])
            if r.get("split") != split or not s or s.get("task_type") != task:
                continue
            info = s.get("source_info")
            if isinstance(info, dict) and "passages" in info:
                premise = info["passages"]
            elif isinstance(info, str):
                premise = info
            else:
                premise = json.dumps(info, ensure_ascii=False)
            items.append({"id": r["id"], "response": r["response"], "premise": premise,
                          "hallucinated": bool(r.get("labels"))})
    return items


def response_score(item: dict) -> float:
    """Lowest support across the response's sentences (one weak sentence = possible hallucination)."""
    sents = [s for s in SENT_SPLIT.split(item["response"]) if len(s.split()) >= 4]
    if not sents:
        return 1.0
    return min(support_score(s, [item["premise"]]) for s in sents)


def metrics(scored: list[dict], t: float) -> dict:
    tp = sum(1 for x in scored if x["score"] < t and x["hallucinated"])
    fp = sum(1 for x in scored if x["score"] < t and not x["hallucinated"])
    fn = sum(1 for x in scored if x["score"] >= t and x["hallucinated"])
    p = tp / (tp + fp) if tp + fp else 0.0
    r = tp / (tp + fn) if tp + fn else 0.0
    f1 = 2 * p * r / (p + r) if p + r else 0.0
    return {"threshold": t, "precision": round(p, 3), "recall": round(r, 3), "f1": round(f1, 3)}


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--task", default="QA")
    parser.add_argument("--split", default="test")
    parser.add_argument("--n", type=int, default=150)
    parser.add_argument("--seed", type=int, default=0)
    args = parser.parse_args()

    items = load(args.task, args.split)
    if not items:
        raise SystemExit("No items loaded - check the files in evals/ragtruth/")
    random.Random(args.seed).shuffle(items)
    items = items[:args.n]
    base_rate = sum(x["hallucinated"] for x in items) / len(items)
    print(f"Loaded {len(items)} {args.task}/{args.split} responses, {base_rate:.0%} hallucinated")

    start, scored = time.time(), []
    for i, item in enumerate(items, 1):
        scored.append({"id": item["id"], "hallucinated": item["hallucinated"], "score": response_score(item)})
        if i % 25 == 0:
            print(f"  scored {i}/{len(items)} ({time.time() - start:.0f}s)")

    table = [metrics(scored, t / 10) for t in range(1, 10)]
    best = max(table, key=lambda m: m["f1"])
    print(f"\nModel: {config.NLI_MODEL}")
    print("threshold  precision  recall  f1")
    for m in table:
        mark = "  <- best" if m is best else ""
        print(f"   {m['threshold']:.1f}      {m['precision']:.3f}    {m['recall']:.3f}   {m['f1']:.3f}{mark}")
    print(f"\nAlways-say-hallucinated F1 (trivial baseline): {2 * base_rate / (1 + base_rate):.3f}")

    model_tag = config.NLI_MODEL.split("/")[-1]
    out = HERE / "results" / f"ragtruth_{model_tag}_{args.task}_{args.split}_{len(items)}.json"
    out.parent.mkdir(exist_ok=True)
    out.write_text(json.dumps({"model": config.NLI_MODEL, "n": len(items), "base_rate": base_rate,
                               "table": table, "best": best, "scores": scored}, indent=2))
    print(f"Saved {out.relative_to(HERE.parent)}")


if __name__ == "__main__":
    main()