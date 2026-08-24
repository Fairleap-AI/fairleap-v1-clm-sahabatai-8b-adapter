"""Prepare the Fairleap corpus for a Colab finetuning run.

Truncates conversations at their first canned follow-up answer, then writes
Parquet with an explicit schema. Parquet because the JSONL is 286 MiB and the
upload crosses a metered link; the explicit schema because only ~10% of records
carry `tools`/`tool_calls` and letting Arrow infer that from a first block is
what makes `load_dataset("json", ...)` fail on a corpus shaped like this.

    python3 colab/prepare_data.py

Writes colab/data/{train,validation}.parquet. train_qwen.py reads them back.
"""

import json
from pathlib import Path

import pyarrow as pa
import pyarrow.parquet as pq

ROOT = Path(__file__).resolve().parent.parent
SPLIT_DIR = ROOT / "data" / "splits"
OUT_DIR = Path(__file__).resolve().parent / "data"

SPLITS = ("train", "validation")

# 79.8% of offline follow-up turns are this one sentence, varying only by
# honorific, and it acknowledges rather than answers. Training on it teaches a
# model to do the same. See the dataset card, Limitations.
CANNED_FOLLOWUP = "Kalau ada bagian yang mau saya rinci lagi"

MESSAGE_TYPE = pa.struct([
    ("role", pa.string()),
    ("content", pa.string()),
    ("tool_calls", pa.string()),
    ("name", pa.string()),
    ("tool_call_id", pa.string()),
])
SCHEMA = pa.schema([
    ("messages", pa.list_(MESSAGE_TYPE)),
    ("tools", pa.string()),
    ("scenario", pa.string()),
    ("language", pa.string()),
    ("source", pa.string()),
])


def truncate_canned(record, min_messages=3):
    """Cut the conversation before its first canned follow-up.

    Deleting the turn in place would leave a driver's question standing
    unanswered, so everything from that turn onward goes and the remainder is
    trimmed back to end on an assistant reply. Returns None if too little is
    left to be a conversation.
    """
    messages = record["messages"]
    cut = next(
        (i for i, m in enumerate(messages)
         if m["role"] == "assistant" and CANNED_FOLLOWUP in (m.get("content") or "")),
        None,
    )
    if cut is None:
        return record

    trimmed = messages[:cut]
    while trimmed and trimmed[-1]["role"] != "assistant":
        trimmed.pop()
    if len(trimmed) < min_messages:
        return None

    return {**record, "messages": trimmed}


def flatten(record):
    messages = []
    for message in record["messages"]:
        messages.append({
            "role": message["role"],
            "content": message.get("content"),
            "tool_calls": (json.dumps(message["tool_calls"], ensure_ascii=False)
                           if "tool_calls" in message else None),
            "name": message.get("name"),
            "tool_call_id": message.get("tool_call_id"),
        })

    tools = record.get("tools")
    meta = record["meta"]
    return {
        "messages": messages,
        "tools": None if tools is None else json.dumps(tools, ensure_ascii=False),
        "scenario": meta["scenario"],
        "language": meta["language"],
        "source": meta["source"],
    }


def main():
    OUT_DIR.mkdir(parents=True, exist_ok=True)

    for split in SPLITS:
        source = SPLIT_DIR / f"fairleap_{split}.jsonl"
        target = OUT_DIR / f"{split}.parquet"

        rows, seen, truncated, dropped = [], 0, 0, 0
        with open(source, encoding="utf-8") as handle:
            for line in handle:
                if not line.strip():
                    continue
                seen += 1
                record = json.loads(line)
                before = len(record["messages"])

                record = truncate_canned(record)
                if record is None:
                    dropped += 1
                    continue
                if len(record["messages"]) != before:
                    truncated += 1

                rows.append(flatten(record))

        pq.write_table(pa.Table.from_pylist(rows, schema=SCHEMA), target,
                       compression="zstd")

        size = target.stat().st_size
        print(f"{split:<11} {seen:>6} read  {len(rows):>6} written  "
              f"{truncated:>5} truncated  {dropped:>3} dropped  "
              f"{size/1e6:>6.1f} MB")


if __name__ == "__main__":
    main()
