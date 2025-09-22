from datasets import load_dataset
import textwrap
from typing import Optional

REASONING_START = "<think>"
REASONING_END   = "</think>"
ANSWER_START = "<answer>"
ANSWER_END = "</answer>"

SYSTEM_PROMPT = textwrap.dedent(f"""
    You are given a problem.
    Think about the problem and provide your working out.
    Place it between {REASONING_START} and {REASONING_END}.
    Then, provide your solution between {ANSWER_START}{ANSWER_END}
""").strip()

def extract_answer(text):
    if "####" not in text: return None
    return text.split("####")[-1].strip()

def make_conversation(row):
    messages = [{"role": "system", "content": SYSTEM_PROMPT}]
    messages.append({"role": "user", "content": row["question"]})
    return {
        "prompt": messages,
        "answer": extract_answer(row.get("answer", "")),
    }


def build_dataset(split: str = "train", max_length: Optional[int] = None):
    ds = load_dataset("gsm8k", "main", split=split)
    if max_length is not None:
        ds = ds.filter(lambda x: len(x["question"]) <= max_length, num_proc=4, load_from_cache_file=False)
    ds = ds.map(make_conversation, num_proc=4, load_from_cache_file=False)
    ds = ds.remove_columns([c for c in ds.column_names if c not in {"prompt", "answer"}])
    return ds