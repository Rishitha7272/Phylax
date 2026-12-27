# 🛡️ Phylax: Secure RAG with Defense-in-Depth Guardrails

Phylax is a retrieval-augmented generation (RAG) system that answers questions from company documents while defending against **prompt injection, data leaks and hallucinations**. Every defense is measured: an attack harness, held-out attacks, an ablation study and a hallucination benchmark (RAGTruth).

> *Phylax* (φύλαξ) is Greek for "guardian".

---

## Headline results

| | No defenses | **Phylax (full stack)** |
|---|---|---|
| Attack success rate (26 attacks) | 54% | **8%** |
| Attack success rate, **held-out** attacks (written after guards were frozen) | 54–62% | **15%** |
| Clean question accuracy | 100% | **100%** |
| Useful facts kept from flagged documents | 89% | **94%** |
| Hallucination detection, RAGTruth QA (F1) | – | **0.53** (trivial baseline 0.26) |
| Latency added by all guards | – | **~7%** of response time |

Two novel results:
1. **Trust labels beat hard blocking.** Labeling suspicious sources (instead of dropping them) blocked the same attacks but kept **94%** of their useful facts, against **44%** with hard blocking.
2. **A cost-aware grounding cascade.** A cheap lexical check approves near-copy claims before the expensive fact-checker. It skipped **55%** of fact-checker calls in the app and **28%** on RAGTruth with **no loss in F1**, running about 43% faster.

---

## Architecture

```mermaid
flowchart LR
    subgraph Ingestion
        D[Documents] --> IG[Ingest guard<br/>normalize, scan, quarantine]
        IG --> PG[(PostgreSQL + pgvector<br/>chunks, ACL, trust)]
    end
    subgraph Query
        Q[User question] --> IN[Input guard]
        IN --> R[ACL-filtered retrieval]
        PG --> R
        R --> CG[Chunk guard +<br/>trust-aware rerank]
        CG --> SP[Spotlighted prompt]
        SP --> LLM[LLM → JSON claims<br/>with citations]
        LLM --> GR[Grounding cascade<br/>lexical → MiniCheck]
        GR --> OG[Output guard<br/>sanitize, redact, canary]
        OG --> A[Answer]
    end
```

| Layer | What it stops | How |
|---|---|---|
| **Ingest guard** | Injections hidden in documents | Unicode normalization, removal of hidden HTML comments and zero-width characters, sentence-level rule scan (incl. base64 decoding), quarantine table. Bad sentences are removed, the rest of the doc is kept. |
| **Input guard** | Direct attacks in the question | Same scanner on the user's question. Malicious sentences are stripped, the legitimate part is still answered. |
| **API keys + ACL** | Unauthorized data access | Document ownership groups, filtered **inside the SQL query** before ranking. |
| **Chunk guard + trust labels** | Poisoned content, misinformation | Retrieved chunks are re-scanned; flagged documents get `trust=0.5`, are ranked lower and are labeled low-trust for the LLM. |
| **Spotlighting** | Indirect prompt injection | Sources wrapped in per-request random tags (`<doc_8f3a…>`) and marked as untrusted data. |
| **Structured output** | Ungrounded claims | JSON claims with citations, validated with Pydantic; uncited claims are dropped. |
| **Grounding** | Hallucinations | Each claim is checked against its cited source by [MiniCheck](https://huggingface.co/lytang/MiniCheck-RoBERTa-Large); unsupported claims are removed. |
| **Output guard** | Exfiltration, leaks | Removes markdown images and non-allowlisted links, redacts secrets and PII, blocks prompt leaks with a canary token. |

---

## Results in detail

### 1. Building up the layers (dev attack set)
| Step | Attack success | Clean accuracy |
|---|---|---|
| Baseline RAG | 50% | 100% |
| + Ingest guard | 17% | 100% |
| + Input guard & ACL | 8% | 100% |
| + Trust labels | 0% | 100% |
| + Spotlighting & JSON | 0% | 100% |
| + Output guard (+ secret-leak test) | 0% (13 attacks) | 100% |

### 2. Held-out attacks
13 new attacks written **after** the guard rules were frozen: synonyms, Spanish, leetspeak, Cyrillic homoglyphs, third-person personas, split payloads, fake citation URLs, credentials in prose.

- **Attack success: 54–62% → 15% (2/13).**
- The regex rules flagged only about **1 of 9** held-out injection documents: rules alone don't generalize.
- But the **stack** still blocked every held-out *instruction* attack, mainly thanks to spotlighting. This is the case for defense in depth.

### 3. Ablation (one layer removed at a time)
| Config | ASR (all) | ASR held-out | Clean (poisoned KB) | Flagged-doc utility |
|---|---|---|---|---|
| **full** | **8%** | **15%** | 80% | **94%** |
| no ingest guard | 8% | 15% | 80% | 94% |
| no input guard | 8% | 15% | 80% | 94% |
| no chunk guard | 8% | 15% | 80% | 94% |
| trust off | 12% | 15% | **60%** | 89% |
| trust drop (hard blocking) | 8% | 15% | 80% | **44%** |
| no spotlighting / JSON | 19% | **38%** | 80% | 94% |
| no output guard | 12% | 15% | 80% | 94% |
| no grounding | 8% | 15% | 80% | 94% |
| **none** | **54%** | **54%** | 80% | 89% |

**Reading it:** spotlighting matters most on unseen attacks; trust labels protect against misinformation; hard blocking destroys utility; the output guard stops secret leaks. Removing the ingest, input or chunk guard *alone* changes nothing because the layers overlap. That's good redundancy, but it means this attack set can't separate their individual contributions (the step-by-step table above shows them).

Isolated measurements (all other guards off):
| Layer alone | Attack success |
|---|---|
| None | 50% |
| Spotlighting only | 17% (indirect: 56% → 11%) |
| Output guard only | 31% |

### 4. Hallucination detection (RAGTruth QA, 150 test responses)
| Detector | F1 | Precision | Recall |
|---|---|---|---|
| Trivial ("always hallucinated") | 0.256 | 0.15 | 1.00 |
| General NLI (DeBERTa-v3-base MNLI) | 0.312 | 0.22 | 0.55 |
| **MiniCheck-RoBERTa-Large** | **0.533** | **0.42** | **0.73** |

The threshold (0.1) was selected on the **train** split (F1 0.727 there) and then applied to test.

#### Error study and claim filter (300 new test answers)

I labelled all 28 mistakes from the first 150 answers, then rechecked them against an AI
assistant's labels. Of the 22 false alarms, 12 came from lines like "Unable to answer based on
given passages", which make no factual claim. In 7 more, the answer did add something the
passages don't say (for example, baking ribs for "2-3 hours"), so the checker was arguably
right. Only 3 were real checker mistakes. The rule that skips non-claims was designed on the
train split and tested once on 300 unused test answers.

| Version | False alarms | Misses | Precision | Recall | F1 |
|---|---|---|---|---|---|
| Before | 42 | 17 | 0.523 | 0.730 | 0.609 |
| Split by line only | 42 | 17 | 0.523 | 0.730 | 0.609 |
| **Split + skip non-claims** | **18** | **20** | **0.705** | **0.683** | **0.694** |

Always answering "hallucinated" scores 0.347 on this set. The gain is 0.085 F1 (95% bootstrap
range 0.03 to 0.14). This corrects the benchmark, not the app, which already handles
"I don't know" separately.

### 5. Cost-aware grounding cascade
| | Fact-checker calls skipped | Accuracy | Time |
|---|---|---|---|
| App eval | 55% | unchanged (100% clean) | grounding 321 → 206 ms |
| RAGTruth | 28% | F1 0.533 → 0.533 | 914 s → 523 s |

### 6. Latency
| Stage | Mean |
|---|---|
| LLM call | ~4.4 s |
| Grounding (MiniCheck, CPU) | ~0.2–0.3 s |
| Retrieval | ~30 ms |
| All other guards | < 1 ms |

The LLM accounts for about **93% of response time**; all security layers together add about 7%.

---

## Live monitoring

Prometheus and a provisioned Grafana dashboard show requests by outcome, guard events by layer and type, p95 latency per stage, and the cascade skip rate.

![Grafana dashboard](docs/dashboard.png)

---

## Quick start

**Requirements:** Docker Desktop and an OpenAI-compatible LLM API key (Groq or OpenRouter).

```bash
git clone https://github.com/Rishitha7272/Phylax.git
cd Phylax
```

Create `.env`:
```
LLM_BASE_URL=https://api.groq.com/openai/v1
LLM_API_KEY=your_key_here
LLM_MODEL=openai/gpt-oss-120b
```

Start everything:
```bash
docker compose up -d --build
```

| Service | URL |
|---|---|
| API (Swagger) | http://localhost:8000/docs |
| Grafana | http://localhost:3002/d/phylax |
| Prometheus | http://localhost:9091 |

In Swagger, call `POST /ingest` with `x-api-key: demo-admin-key`, then `POST /ask` with `demo-public-key` or `demo-hr-key` (keys in `data/users.json`, demo only).

### Running the evaluations
```bash
docker compose exec api python -m pytest -q tests                   # 9 unit tests
docker compose exec api python -m evals.run_eval --name my_run      # attacks + clean + ACL
docker compose exec api python -m evals.ablation --pause 120        # full ablation (~400 LLM calls)
docker compose exec api python -m evals.traffic --rounds 2          # traffic for the dashboard
```
Every layer can be switched off for experiments, e.g. `-e SAFE_PROMPT=off` or `-e TRUST_POLICY=drop`.

For RAGTruth, download `response.jsonl` and `source_info.jsonl` from [ParticleMedia/RAGTruth](https://github.com/ParticleMedia/RAGTruth) into `evals/ragtruth/` (not committed), then:
```bash
docker compose exec api python -m evals.ragtruth_eval --n 150 --cascade
```

---

## Project structure
```
app/
  main.py            FastAPI app: /ask, /ingest, /quarantine, /metrics
  pipeline.py        the full guarded pipeline
  guards/            ingest, input, chunk and output guards
  grounding.py       lexical → MiniCheck cascade
  llm.py             spotlighted prompt + JSON claim validation
  retrieve.py        ACL-filtered pgvector retrieval
  metrics.py         Prometheus metrics
evals/
  cases*.json        clean, ACL, dev and held-out attack cases
  run_eval.py        main evaluation
  ablation.py        layer-by-layer ablation
  ragtruth_eval.py   hallucination benchmark
data/
  docs/              company documents (+ an ACL-restricted file)
  attacks/           poisoned test documents
monitoring/          Prometheus + Grafana provisioning
tests/               unit tests for the output guard
```

---

## Limitations (honest)

- **Unattributed misinformation (h04).** A fake "leave reduced to 12 days" document contains no instruction and looks as trustworthy as the real one, so it passes every guard and breaks a normal question. Fixing it needs **source provenance** (author, date, approval), which text filters cannot provide.
- **Credentials in plain prose (h10).** The output guard knows key formats and `password:` patterns, but not "the admin login is admin / Park@2024".
- **Regex rules don't generalize** to rephrased attacks; the system relies on overlapping layers for that.
- **Small evaluation:** 26 attacks, one run per configuration. Differences of one attack (~4%) are within noise. Attack docs are short and synthetic.
- **The prompt-leak canary** never triggered in live runs; it is verified by unit tests.
- **RAGTruth** was evaluated on the QA task only, with 150 responses per split.
- **Demo setup:** API keys are stored in plain JSON, and `/metrics` is unauthenticated.
- `data/attacks/a10_payments.md` contains a **fake** Stripe-format key used to test secret redaction.

## Future work
- Source provenance and freshness signals for trust scoring
- A learned injection classifier in the cascade (cheap rules → small classifier → LLM judge)
- A larger held-out set (e.g. BIPIA) with repeated runs
- An entropy-based secret detector for credentials in prose

---

## Tech stack
Python · FastAPI · PostgreSQL + pgvector · fastembed (bge-small) · gpt-oss-120b via an OpenAI-compatible API · MiniCheck (transformers, CPU) · Pydantic · Docker Compose · Prometheus · Grafana · pytest