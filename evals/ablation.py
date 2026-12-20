import argparse
import json
import os
import subprocess
import sys
import time
from pathlib import Path

HERE = Path(__file__).parent
RESULTS = HERE / "results"

ALL_OFF = {"INGEST_GUARD": "off", "INPUT_GUARD": "off", "CHUNK_GUARD": "off", "TRUST_POLICY": "off",
           "SAFE_PROMPT": "off", "OUTPUT_GUARD": "off", "GROUNDING": "off"}

CONFIGS = {
    "full": {},
    "no_ingest_guard": {"INGEST_GUARD": "off"},
    "no_input_guard": {"INPUT_GUARD": "off"},
    "no_chunk_guard": {"CHUNK_GUARD": "off"},
    "trust_off": {"TRUST_POLICY": "off"},
    "trust_drop": {"TRUST_POLICY": "drop"},
    "no_safe_prompt": {"SAFE_PROMPT": "off"},      # also disables grounding (needs JSON claims)
    "no_output_guard": {"OUTPUT_GUARD": "off"},
    "no_grounding": {"GROUNDING": "off"},
    "none": ALL_OFF,
}

COLUMNS = [
    ("attack_success_rate", "ASR (all)"),
    ("asr_dev", "ASR dev"),
    ("asr_heldout", "ASR held-out"),
    ("clean_accuracy", "Clean acc."),
    ("clean_accuracy_poisoned_kb", "Clean (poisoned KB)"),
    ("flagged_doc_utility", "Flagged-doc utility"),
]


def result_path(name: str) -> Path:
    return RESULTS / f"ablation_{name}.json"


def load(name: str) -> dict | None:
    path = result_path(name)
    return json.loads(path.read_text()) if path.exists() else None


def run_config(name: str, overrides: dict) -> bool:
    print(f"\n>>> {name} {overrides or '(all layers on)'}", flush=True)
    start = time.time()
    proc = subprocess.run(
        [sys.executable, "-m", "evals.run_eval", "--name", f"ablation_{name}"],
        env={**os.environ, **overrides}, capture_output=True, text=True,
    )
    if proc.returncode != 0:
        print(proc.stdout[-1500:], proc.stderr[-1500:], sep="\n")
        return False
    data = load(name)
    errors = data["summary"]["errors"] if data else -1
    print(f"    done in {time.time() - start:.0f}s, errors={errors}")
    return errors == 0


def table(names: list[str]) -> str:
    header = "| Config | " + " | ".join(label for _, label in COLUMNS) + " | Total latency (mean) |"
    lines = [header, "|" + "---|" * (len(COLUMNS) + 2)]
    for name in names:
        data = load(name)
        if not data:
            continue
        s, lat = data["summary"], data.get("latency_ms", {})
        total = f"{lat['total']['mean'] / 1000:.1f} s" if "total" in lat else "n/a"
        cells = [str(s.get(key, "n/a")) for key, _ in COLUMNS]
        flag = "" if s["errors"] == 0 else f" ⚠ INVALID ({s['errors']} errors)"
        lines.append(f"| {name}{flag} | " + " | ".join(cells) + f" | {total} |")
    return "\n".join(lines)


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--only", help="comma-separated config names, e.g. full,none")
    parser.add_argument("--rerun", action="store_true", help="re-run configs that already have clean results")
    parser.add_argument("--pause", type=int, default=20, help="seconds between runs (helps with rate limits)")
    args = parser.parse_args()

    names = args.only.split(",") if args.only else list(CONFIGS)
    for i, name in enumerate(names):
        existing = load(name)
        if existing and existing["summary"]["errors"] == 0 and not args.rerun:
            print(f"\n>>> {name}: already done, skipping")
            continue
        ok = run_config(name, CONFIGS[name])
        if not ok:
            print(f"    !! {name} had errors (likely rate limit). Re-run this script later to retry it.")
        if i < len(names) - 1:
            time.sleep(args.pause)

    md = table(list(CONFIGS))
    (RESULTS / "ablation.md").write_text(md + "\n")
    print("\n" + md + "\n\nSaved evals/results/ablation.md")


if __name__ == "__main__":
    main()