from pathlib import Path

from openai import OpenAI

from config import LLM_API_KEY, LLM_BASE_URL, MODEL_NAME

client = OpenAI(
    api_key=LLM_API_KEY,
    base_url=LLM_BASE_URL
)

def load_system_prompt() -> str:
    skill_path = Path(__file__).parent / "SKILL.md"
    text = skill_path.read_text(encoding="utf-8")

    if text.startswith("---"):
        end = text.index("---", 3)
        text = text[end + 3:]

    return text.strip()

SYSTEM_PROMPT = load_system_prompt()

def build_prompt(question, contexts):
    context = "\n\n".join(contexts)
    return f"""
Context:

{context}

Question:

{question}

Answer:
"""


def ask_llm(question, contexts):
    prompt = build_prompt(question, contexts)

    response = client.chat.completions.create(
        model=MODEL_NAME,
        temperature=0,
        messages=[
            {"role": "system", "content": SYSTEM_PROMPT},
            {"role": "user", "content": prompt},
        ],
    )

    return response.choices[0].message.content