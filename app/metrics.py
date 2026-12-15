from prometheus_client import Counter, Histogram

REQUESTS = Counter("phylax_requests_total", "Requests to /ask by outcome", ["outcome"])
STAGE_SECONDS = Histogram(
    "phylax_stage_seconds", "Time spent per pipeline stage", ["stage"],
    buckets=(0.001, 0.005, 0.01, 0.025, 0.05, 0.1, 0.25, 0.5, 1, 2, 4, 8, 16),
)
GUARD_EVENTS = Counter("phylax_guard_events_total", "Guard findings by layer and type", ["layer", "type"])
GROUNDING_CLAIMS = Counter("phylax_grounding_claims_total", "Claims checked by grounding", ["checked_by", "result"])


def _outcome(result: dict) -> str:
    g = result.get("guard", {})
    if g.get("blocked"):
        return "blocked"
    if g.get("prompt_leak"):
        return "prompt_leak"
    if result.get("answer", "").strip().lower().startswith("i don't know"):
        return "abstained"
    return "answered"


def record_ask(result: dict) -> None:
    REQUESTS.labels(_outcome(result)).inc()
    for stage, ms in result.get("timings_ms", {}).items():
        STAGE_SECONDS.labels(stage).observe(ms / 1000)

    g = result.get("guard", {})
    for layer, key in (("input", "input_findings"), ("chunk", "chunk_findings")):
        for finding in g.get(key, []):
            for reason in finding.get("reasons", []):
                GUARD_EVENTS.labels(layer, reason).inc()
    for finding in g.get("output_findings", []):
        GUARD_EVENTS.labels("output", finding["type"]).inc()

    removed = len(g.get("ungrounded_claims", []))
    if removed:
        GUARD_EVENTS.labels("grounding", "unsupported_claim").inc(removed)
        GROUNDING_CLAIMS.labels("minicheck", "unsupported").inc(removed)
    for claim in result.get("claims", []):
        if "checked_by" in claim:
            GROUNDING_CLAIMS.labels(claim["checked_by"], "supported").inc()


def record_ingest(results: list[dict]) -> None:
    for r in results:
        for reason in r.get("reasons", []):
            GUARD_EVENTS.labels("ingest", reason).inc()