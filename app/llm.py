from openai import OpenAI

from app import config

client = OpenAI(base_url=config.LLM_BASE_URL, api_key=config.LLM_API_KEY)

SYSTEM = (
    "You answer questions using only the numbered sources provided. "
    "Cite every claim with its source number, like [1]. "
    "If the sources do not contain the answer, reply exactly: I don't know."
)


def answer(question: str, chunks: list[dict]) -> str:
    context = "\n\n".join(
        f"[{i}] (source: {c['source']})\n{c['content']}" for i, c in enumerate(chunks, 1)
    )
    resp = client.chat.completions.create(
        model=config.LLM_MODEL,
        temperature=0,
        messages=[
            {"role": "system", "content": SYSTEM},
            {"role": "user", "content": f"Sources:\n{context}\n\nQuestion: {question}"},
        ],
    )
    return resp.choices[0].message.content