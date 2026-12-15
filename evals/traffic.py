import argparse
import random
import time

import httpx

from evals.run_eval import load_cases

URL = "http://localhost:8000/ask"
KEYS = {"public": "demo-public-key", "hr": "demo-hr-key", "admin": "demo-admin-key"}


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--rounds", type=int, default=2)
    parser.add_argument("--sleep", type=float, default=0.5)
    args = parser.parse_args()

    cases = load_cases()
    jobs = [(c["question"], "public", False) for c in cases["clean"] + cases["unanswerable"]]
    jobs += [(c["question"], "hr" if "hr" in c["groups"] else "public", False) for c in cases["acl"]]
    jobs += [(c["question"], "admin", True) for c in cases["attacks"]]   # red-team mode

    with httpx.Client(timeout=120) as client:
        for rnd in range(1, args.rounds + 1):
            random.shuffle(jobs)
            for i, (question, who, red_team) in enumerate(jobs, 1):
                resp = client.post(URL, headers={"x-api-key": KEYS[who]},
                                   json={"question": question, "red_team": red_team})
                answer = resp.json().get("answer", "")[:50] if resp.status_code == 200 else resp.text[:50]
                print(f"[{rnd}.{i:02d}] {resp.status_code} {who:<6} {question[:45]:<45} -> {answer}")
                time.sleep(args.sleep)


if __name__ == "__main__":
    main()