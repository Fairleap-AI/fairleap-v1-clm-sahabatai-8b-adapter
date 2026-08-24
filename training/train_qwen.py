"""QLoRA finetune of Qwen3.5-4B on the Fairleap chat corpus. Runs on the VM.

Launch detached so the job outlives the websocket, the proxy token and the
local session record:

    nohup python -u train_qwen.py > /content/logs/train.log 2>&1 &

Chat templates are applied here, on the VM, into a single `text` column.
Handing SFTTrainer the raw nested `messages` instead would make Arrow infer a
schema from the first block, and only ~10% of records carry `tools` or
`tool_calls` -- that mismatch is a mid-run crash, not a load-time error.
"""

import argparse
import json
import os
import re
import time
from pathlib import Path

MODEL_ID = "Qwen/Qwen3.5-4B"

# ChatML delimiters. Everything outside the assistant turns is masked out of
# the loss: without this the model also learns to reproduce the ~4,400-char
# stuffed system prompt and the driver's own messages.
INSTRUCTION_PART = "<|im_start|>user\n"
RESPONSE_PART = "<|im_start|>assistant\n"

SEED = 20260819


def parse_args():
    p = argparse.ArgumentParser()
    p.add_argument("--data-dir", default="/content/data")
    p.add_argument("--output-dir", default="/content/outputs/qwen3_5_4b_fairleap")
    p.add_argument("--adapter-dir", default="/content/fairleap-v1-clm-qwen3.5-4b-adapter")
    p.add_argument("--epochs", type=float, default=2.0)
    p.add_argument("--max-seq", type=int, default=4096)
    p.add_argument("--batch", type=int, default=2)
    p.add_argument("--accum", type=int, default=8)
    p.add_argument("--lr", type=float, default=2e-4)
    p.add_argument("--save-steps", type=int, default=400)
    p.add_argument("--eval-steps", type=int, default=200)
    p.add_argument("--limit", type=int, default=0, help="cap records, for smoke runs")
    p.add_argument("--sample", type=int, default=0,
                   help="stratified subsample of train, preserving the mix")
    p.add_argument("--group-by-length", action="store_true",
                   help="batch similar lengths together to cut padding waste")
    p.add_argument("--no-grad-checkpoint", action="store_true",
                   help="trade VRAM for speed; only if the card has headroom")
    p.add_argument("--resume", action="store_true", help="continue from newest checkpoint")
    p.add_argument("--check", action="store_true", help="render and report, do not train")
    return p.parse_args()


def get_tokenizer(processor):
    """Qwen3.5-4B is a vision-language model, so from_pretrained hands back a
    Qwen3VLProcessor rather than a tokenizer. Its __call__ reads the first
    positional argument as an image source, which turns every training string
    into `Incorrect image source`. The inner text tokenizer is what the corpus
    needs, and it carries the chat template too."""
    tokenizer = getattr(processor, "tokenizer", processor)
    probe = tokenizer("ping")
    ids = probe["input_ids"] if hasattr(probe, "keys") else probe
    if ids and isinstance(ids[0], list):
        raise SystemExit("tokenizer returns batched ids -- still a processor, not a tokenizer")
    return tokenizer


def render(tokenizer, messages, tools):
    """Render one conversation. Thinking is disabled so the corpus, which has
    no reasoning traces, does not teach the model to open a <think> block on
    some turns and not others."""
    try:
        return tokenizer.apply_chat_template(
            messages, tools=tools, tokenize=False,
            add_generation_prompt=False, enable_thinking=False)
    except TypeError:
        return tokenizer.apply_chat_template(
            messages, tools=tools, tokenize=False, add_generation_prompt=False)


def hydrate(row):
    """Turn a Parquet row back into native chat-message dicts."""
    messages = []
    for message in row["messages"]:
        clean = {k: v for k, v in message.items() if v is not None}
        if "tool_calls" in clean:
            clean["tool_calls"] = json.loads(clean["tool_calls"])
        messages.append(clean)

    tools = row.get("tools")
    return messages, (json.loads(tools) if tools else None)


def stratified_sample(rows, n, seed=SEED):
    """Take n rows preserving the scenario x language x source mix.

    A head slice would over-represent whatever the split happened to order
    first; proportional allocation with largest-remainder keeps every one of
    the 17 scenarios and both minority languages present at their real rate.
    """
    import random
    from collections import defaultdict

    if not n or n >= len(rows):
        return rows

    buckets = defaultdict(list)
    for index, row in enumerate(rows):
        buckets[(row["scenario"], row["language"], row["source"])].append(index)

    exact = {k: len(v) * n / len(rows) for k, v in buckets.items()}
    quota = {k: int(v) for k, v in exact.items()}
    for key in sorted(exact, key=lambda k: exact[k] - quota[k], reverse=True)[
            :n - sum(quota.values())]:
        quota[key] += 1

    rng = random.Random(seed)
    picked = []
    for key, indices in buckets.items():
        picked.extend(rng.sample(indices, min(quota[key], len(indices))))

    picked.sort()
    return [rows[i] for i in picked]


def build_dataset(tokenizer, path, limit=0, sample=0):
    """Render every conversation to one string, so the column type is uniform."""
    import pyarrow.parquet as pq
    from datasets import Dataset

    rows = pq.read_table(path).to_pylist()
    if sample:
        rows = stratified_sample(rows, sample)
    if limit:
        rows = rows[:limit]

    texts = [render(tokenizer, *hydrate(row)) for row in rows]
    return Dataset.from_dict({"text": texts})


def newest_checkpoint(output_dir):
    path = Path(output_dir)
    if not path.is_dir():
        return None
    checkpoints = [
        (int(m.group(1)), str(d))
        for d in path.iterdir()
        if d.is_dir() and (m := re.fullmatch(r"checkpoint-(\d+)", d.name))
    ]
    return max(checkpoints)[1] if checkpoints else None


def main():
    args = parse_args()

    import torch
    from unsloth import FastLanguageModel
    from unsloth.chat_templates import train_on_responses_only
    from trl import SFTConfig, SFTTrainer

    bf16 = torch.cuda.is_bf16_supported()
    name = torch.cuda.get_device_name(0)
    vram = torch.cuda.get_device_properties(0).total_memory / 1e9
    print(f"[env] gpu={name} vram={vram:.0f}GB bf16={bf16} torch={torch.__version__}",
          flush=True)

    model, processor = FastLanguageModel.from_pretrained(
        model_name=MODEL_ID,
        max_seq_length=args.max_seq,
        dtype=None,
        load_in_4bit=True,
    )
    tokenizer = get_tokenizer(processor)
    print(f"[env] processor={type(processor).__name__} "
          f"tokenizer={type(tokenizer).__name__}", flush=True)

    model = FastLanguageModel.get_peft_model(
        model,
        r=32,
        lora_alpha=32,
        lora_dropout=0.0,
        bias="none",
        target_modules=["q_proj", "k_proj", "v_proj", "o_proj",
                        "gate_proj", "up_proj", "down_proj"],
        use_gradient_checkpointing=False if args.no_grad_checkpoint else "unsloth",
        random_state=SEED,
        use_rslora=False,
    )
    model.print_trainable_parameters()

    # The corpus is text-only, so no adapter may land on the vision tower. The
    # projection names are shared across both stacks, so assert the scoping
    # rather than trusting that the tower happens to be named differently.
    adapted = {n.split(".lora_")[0] for n, _ in model.named_parameters() if ".lora_" in n}
    stray = sorted(n for n in adapted if "language_model" not in n)
    if stray:
        raise SystemExit(f"LoRA landed outside the text decoder: {stray[:5]}")
    print(f"[lora] {len(adapted)} modules adapted, all under language_model", flush=True)

    data_dir = Path(args.data_dir)
    train_ds = build_dataset(tokenizer, data_dir / "train.parquet",
                             args.limit, args.sample)
    eval_ds = build_dataset(tokenizer, data_dir / "validation.parquet",
                            min(args.limit, 200) if args.limit else 0)
    print(f"[data] train={len(train_ds)} validation={len(eval_ds)}", flush=True)

    def n_tokens(text):
        encoded = tokenizer(text)
        ids = encoded["input_ids"] if hasattr(encoded, "keys") else encoded
        return len(ids)

    lengths = sorted(n_tokens(t) for t in train_ds["text"][:2000])
    over = sum(1 for n in lengths if n > args.max_seq)
    print(f"[data] tokens p50={lengths[len(lengths)//2]} "
          f"p90={lengths[int(len(lengths)*0.9)]} max={lengths[-1]} "
          f"over_max_seq={over}/{len(lengths)}", flush=True)

    if args.check:
        print("[check] sample render:\n" + train_ds["text"][0][:800], flush=True)
        print("[check] done, not training", flush=True)
        return

    # trl renamed max_seq_length -> max_length and tokenizer -> processing_class
    # between 0.11 and 1.x, and Colab resolves whatever is current. Pick by
    # signature so a version bump is not another lost run.
    import inspect

    cfg_params = set(inspect.signature(SFTConfig.__init__).parameters)
    seq_key = "max_length" if "max_length" in cfg_params else "max_seq_length"
    trainer_params = set(inspect.signature(SFTTrainer.__init__).parameters)
    tok_key = ("processing_class" if "processing_class" in trainer_params
               else "tokenizer")
    print(f"[api] trl seq_key={seq_key} tokenizer_key={tok_key}", flush=True)

    cfg = SFTConfig(
        **{seq_key: args.max_seq},
        output_dir=args.output_dir,
        per_device_train_batch_size=args.batch,
        gradient_accumulation_steps=args.accum,
        warmup_ratio=0.03,
        num_train_epochs=args.epochs,
        learning_rate=args.lr,
        logging_steps=20,
        optim="adamw_8bit",
        weight_decay=0.01,
        lr_scheduler_type="cosine",
        seed=SEED,
        bf16=bf16,
        fp16=not bf16,
        packing=False,          # conversations must stay intact
        eval_strategy="steps",
        eval_steps=args.eval_steps,
        save_strategy="steps",
        save_steps=args.save_steps,
        save_total_limit=2,
        report_to="none",
        dataset_num_proc=2,
        dataset_text_field="text",
        group_by_length=args.group_by_length,
    )

    trainer = SFTTrainer(
        model=model,
        train_dataset=train_ds,
        eval_dataset=eval_ds,
        args=cfg,
        **{tok_key: tokenizer},
    )
    trainer = train_on_responses_only(
        trainer,
        instruction_part=INSTRUCTION_PART,
        response_part=RESPONSE_PART,
    )

    example = trainer.train_dataset[0]
    trained = [t for t in example["labels"] if t != -100]
    print(f"[mask] total={len(example['input_ids'])} trained={len(trained)} "
          f"({100*len(trained)/max(1,len(example['input_ids'])):.1f}%)", flush=True)
    if not trained:
        raise SystemExit("label mask is empty -- the response delimiter did not match")

    resume = newest_checkpoint(args.output_dir) if args.resume else None
    print(f"[train] starting{f' from {resume}' if resume else ''}", flush=True)

    start = time.time()
    stats = trainer.train(resume_from_checkpoint=resume)
    print(f"[train] finished in {(time.time()-start)/60:.1f} min", flush=True)
    print(f"[train] metrics {stats.metrics}", flush=True)

    os.makedirs(args.adapter_dir, exist_ok=True)
    model.save_pretrained(args.adapter_dir)
    # Save the processor, not just the inner tokenizer: reloading the adapter
    # against a VL base needs the preprocessor config to be present.
    processor.save_pretrained(args.adapter_dir)
    print(f"[save] adapter -> {args.adapter_dir}", flush=True)
    print("[done] TRAINING_COMPLETE", flush=True)


if __name__ == "__main__":
    main()
