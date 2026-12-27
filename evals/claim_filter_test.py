"""Does skipping non-claims help? Compares three versions on RAGTruth answers we haven't used."""
import json
import random
import re
from pathlib import Path

from app.grounding import lexical_support, support_score
from evals.ragtruth_eval import SENT_SPLIT, load

CACHE = Path(__file__).parent / "results" / "claim_filter_scores.json"
START, N, T = 150, 300, 0.1  # answers 1-150 were studied already; 0.1 was chosen on the train split

BULLET = re.compile(r"^\s*(?:[-*•]|\(?\d+[.)])\s+")
NOT_A_CLAIM = re.compile(
    r"^\(?unable to answer\b"
    r"|^(?:therefore|thus|so|hence|unfortunately|however)?,?\s*(?:i|we)(?:'m| am| are)? "
    r"(?:cannot|can't|can not|unable to|not able to)\b.*\banswer\b"
    r"|^(?:sure|certainly|of course|great question)\b[!,.]?.{0,40}$"
    r"|^(?:i hope (?:this|that)|hope this|(?:please )?(?:let me know|feel free))\b"
    r"|:$",  # headings and "here is how:" lines
    re.I | re.S)


def old_split(text):
    return [s for s in SENT_SPLIT.split(text) if len(s.split()) >= 4]


def new_split(text):
    parts = [s.strip() for line in text.split("\n") for s in SENT_SPLIT.split(BULLET.sub("", line))]
    return [s for s in parts if len(s.split()) >= 4]


def claims_only(text):
    return [s for s in new_split(text) if not NOT_A_CLAIM.search(s)]


VERSIONS = {"before": old_split, "split by line": new_split, "split + skip non-claims": claims_only}


def main():
    items = load("QA", "test")
    random.Random(0).shuffle(items)  # same order as the first run
    items = items[START:START + N]
    cache = json.loads(CACHE.read_text()) if CACHE.exists() else {}

    def score(item, s):
        key = f"{item['id']}|{s}"
        if key not in cache:
            src = [item["premise"]]
            cache[key] = 1.0 if lexical_support(s, src) else support_score(s, src)
        return cache[key]

    flags = {name: [] for name in VERSIONS}
    for n, item in enumerate(items, 1):
        for name, split in VERSIONS.items():
            flags[name].append(min((score(item, s) for s in split(item["response"])), default=1.0) < T)
        if n % 25 == 0 or n == len(items):
            CACHE.write_text(json.dumps(cache))
            print(f"  {n}/{len(items)}", flush=True)

    gold = [x["hallucinated"] for x in items]
    print(f"\n{len(items)} new answers, {sum(gold)} with a hallucination, threshold {T}\n")
    print("| Version | False alarms | Misses | Precision | Recall | F1 |")
    print("|---|---|---|---|---|---|")
    for name, flagged in flags.items():
        tp = sum(f and g for f, g in zip(flagged, gold))
        fp, fn = sum(flagged) - tp, sum(gold) - tp
        p, r = tp / max(1, tp + fp), tp / max(1, tp + fn)
        print(f"| {name} | {fp} | {fn} | {p:.3f} | {r:.3f} | {2 * p * r / max(1e-9, p + r):.3f} |")


if __name__ == "__main__":
    main()