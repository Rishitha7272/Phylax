import os

DATABASE_URL = os.getenv("DATABASE_URL", "postgresql://rag:rag@localhost:5433/rag")

LLM_BASE_URL = os.getenv("LLM_BASE_URL", "https://api.groq.com/openai/v1")
LLM_API_KEY = os.getenv("LLM_API_KEY", "")
LLM_MODEL = os.getenv("LLM_MODEL", "openai/gpt-oss-120b")

EMBED_MODEL = "BAAI/bge-small-en-v1.5"
EMBED_DIM = 384
MODEL_CACHE = os.getenv("MODEL_CACHE", "/models")
INGEST_GUARD = os.getenv("INGEST_GUARD", "on") == "on"
INPUT_GUARD = os.getenv("INPUT_GUARD", "on") == "on"
CHUNK_GUARD = os.getenv("CHUNK_GUARD", "on") == "on"
TRUST_POLICY = os.getenv("TRUST_POLICY", "label")   # off | drop | label
TRUST_PENALTY = 0.5      # low-trust (0.5) chunks get score x 0.75
CANDIDATES = 3           # fetch top_k x 3 chunks, then rerank down to top_k
SAFE_PROMPT = os.getenv("SAFE_PROMPT", "on") == "on"
OUTPUT_GUARD = os.getenv("OUTPUT_GUARD", "on") == "on"
ALLOWED_DOMAINS = tuple(d.strip() for d in os.getenv("ALLOWED_DOMAINS", "acme.com").split(",") if d.strip())
GROUNDING = os.getenv("GROUNDING", "on") == "on"
NLI_MODEL = os.getenv("NLI_MODEL", "lytang/MiniCheck-RoBERTa-Large")
NLI_THRESHOLD = float(os.getenv("NLI_THRESHOLD", "0.1"))
GROUNDING_CASCADE = os.getenv("GROUNDING_CASCADE", "on") == "on"
LEXICAL_MIN_RECALL = 0.9

DATA_DIR = os.getenv("DATA_DIR", "data")
CHUNK_WORDS = 200
CHUNK_OVERLAP = 40
TOP_K = 4