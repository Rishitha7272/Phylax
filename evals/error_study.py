"""Write every wrong answer of the hallucination checker to a sheet for labelling."""
import json
import random
from pathlib import Path

from app.grounding import lexical_support, support_score
from evals.ragtruth_eval import DATA, SENT_SPLIT, load

RES = Path(__file__).parent / "results"
SAVED = RES / "ragtruth_MiniCheck-RoBERTa-Large_QA_test_150_cascade.json"
OUT = RES / "error_study.md"
T = 0.1  # same threshold as the saved run


def rows(name):
    with open(DATA / name) as f:
        return [json.loads(line) for line in f]


def score(sentence, premise):
    return 1.0 if lexical_support(sentence, [premise]) else support_score(sentence, [premise])


def main():
    if OUT.exists():
        raise SystemExit(f"{OUT.name} already exists. Rename it first, or your labels will be lost.")

    saved = {x["id"]: x["score"] for x in json.loads(SAVED.read_text())["scores"]}
    items = load("QA", "test")
    random.Random(0).shuffle(items)  # same order as the saved run
    wrong = [x for x in items[:150] if (saved[x["id"]] < T) != x["hallucinated"]]
    wrong.sort(key=lambda x: x["hallucinated"])  # false alarms first, then misses

    answers = {r["id"]: r for r in rows("response.jsonl")}
    sources = {s["source_id"]: s["source_info"] for s in rows("source_info.jsonl")}

    out = ["# Error study", ""]
    for n, x in enumerate(wrong, 1):
        raw = answers[x["id"]]
        kind = "MISS" if x["hallucinated"] else "FALSE ALARM"
        sents = [s for s in SENT_SPLIT.split(x["response"]) if len(s.split()) >= 4]
        low, worst = min((score(s, x["premise"]), s) for s in sents)

        out += [f"## {n}. {kind} (id {x['id']})", "", "LABEL: ", "",
                f"**Question:** {sources[raw['source_id']]['question']}", "",
                f"**Lowest-scoring sentence ({low:.3f}):** {worst}", ""]
        if x["hallucinated"]:
            out += ["**What it missed:** " + " / ".join(l["text"] for l in raw["labels"]), ""]
        out += ["**Full answer:**", "", x["response"], "", "**Passages:**", "", x["premise"], "", "---", ""]
        print(f"{n}/{len(wrong)} {kind}")

    OUT.write_text("\n".join(out))
    print("Saved", OUT)


if __name__ == "__main__":
    main()