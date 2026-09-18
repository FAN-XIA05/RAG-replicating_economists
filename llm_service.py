from openai import OpenAI

from config import LLM_API_KEY, LLM_BASE_URL, MODEL_NAME


client = OpenAI(
    api_key=LLM_API_KEY,
    base_url=LLM_BASE_URL
)


SYSTEM_PROMPT = """
You are a helpful assistant.

Answer ONLY using the supplied context.

If the answer is not contained in the context,
say you don't know.

Always cite the source filename.
"""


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
            {
                "role": "system",
                "content": SYSTEM_PROMPT,
            },
            {
                "role": "user",
                "content": prompt,
            },
        ],
    )

    return response.choices[0].message.content