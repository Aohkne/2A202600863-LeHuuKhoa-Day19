import os
from pathlib import Path

from dotenv import load_dotenv
from openai import OpenAI

ROOT_DIR = Path(__file__).resolve().parent.parent
DATASET_DIR = ROOT_DIR / "dataset"
OUTPUT_DIR = ROOT_DIR / "outputs"
OUTPUT_DIR.mkdir(exist_ok=True)

load_dotenv(ROOT_DIR / ".env")

LLM_BASE_URL = os.environ["LLM_BASE_URL"]
LLM_API_KEY = os.environ["LLM_API_KEY"]
LLM_MODEL = os.environ["LLM_MODEL"]
EMBED_MODEL = os.environ["EMBED_MODEL"]

# gpt-oss is a reasoning model: it spends completion tokens on a hidden
# "reasoning" trace before writing the final answer into message.content,
# so max_tokens must leave enough room past the reasoning trace.
DEFAULT_MAX_TOKENS = 1536

client = OpenAI(base_url=LLM_BASE_URL, api_key=LLM_API_KEY)


def chat(messages, max_tokens: int = DEFAULT_MAX_TOKENS, temperature: float = 0.0):
    resp = client.chat.completions.create(
        model=LLM_MODEL,
        messages=messages,
        max_tokens=max_tokens,
        temperature=temperature,
    )
    return resp


def embed(texts: list[str], input_type: str = "passage"):
    resp = client.embeddings.create(
        model=EMBED_MODEL,
        input=texts,
        extra_body={"input_type": input_type},
    )
    return [d.embedding for d in resp.data], resp.usage
