"""QLoRA finetune of Sahabat-AI (Llama-3 8B) on the Fairleap chat corpus.

Runs on the VM. Launch detached so the job outlives the websocket, the proxy
token and the local session record:

    nohup python -u train_sahabatai.py > /content/logs/train.log 2>&1 &

The data pipeline, sampling and checkpoint handling are shared with
`train_qwen.py` -- they are base-model agnostic. What is *not* shared, and what
this file exists for, is everything Llama-3 gets wrong on this corpus:

1. **The stock chat template silently destroys the tool data.** Sahabat-AI ships
   the plain Llama-3 template: it renders `content | trim` for every message and
   ignores `tool_calls` and `tools` entirely. An assistant tool-call turn carries
   `content: ""`, so ~10% of the corpus would render as blank assistant replies
   with no error anywhere. `fairleap_data/templates/llama3_tools.jinja` replaces
   it and is verified off-GPU by `check_template.py`.
2. **`model_max_length` is 2048** in the tokenizer config while the model itself
   has 8192 positions. Left alone it truncates over a third of the corpus.
3. **`generation_config.json` says eos is `<|end_of_text|>` (128001)** while the
   chat template ends every turn with `<|eot_id|>` (128009). Training does not
   care; inference does, and never stops without the override.
"""

import argparse
import os
import time
from pathlib import Path

from train_qwen import (SEED, build_dataset, get_tokenizer, newest_checkpoint,
                        stratified_sample)  # noqa: F401  (re-exported for parity)

MODEL_ID = "GoToCompany/llama3-8b-cpt-sahabatai-v1-instruct"

TEMPLATE = Path(__file__).resolve().parent / "llama3_tools.jinja"

# Llama-3 header delimiters. Tool results are rendered as `user` turns wrapping
# <tool_response> precisely so this instruction delimiter matches them and they
# stay out of the loss -- see the template.
INSTRUCTION_PART = "<|start_header_id|>user<|end_header_id|>\n\n"
RESPONSE_PART = "<|start_header_id|>assistant<|end_header_id|>\n\n"

EOT_TOKEN = "<|eot_id|>"


def parse_args():
    p = argparse.ArgumentParser()
    p.add_argument("--data-dir", default="/content/data")
    p.add_argument("--output-dir", default="/content/outputs/sahabatai_8b_fairleap")
    p.add_argument("--adapter-dir", default="/content/fairleap-v1-clm-sahabatai-8b-adapter")
    p.add_argument("--template", default=str(TEMPLATE))
    p.add_argument("--epochs", type=float, default=2.0)
    p.add_argument("--max-seq", type=int, default=4096)
    p.add_argument("--batch", type=int, default=2)
    p.add_argument("--accum", type=int, default=8)
    p.add_argument("--lr", type=float, default=2e-4)
    p.add_argument("--save-steps", type=int, default=150)
    p.add_argument("--eval-steps", type=int, default=150)
    p.add_argument("--limit", type=int, default=0, help="cap records, for smoke runs")
    p.add_argument("--sample", type=int, default=0,
                   help="stratified subsample of train, preserving the mix")
    p.add_argument("--max-steps", type=int, default=0, help="stop early, for smoke runs")
    p.add_argument("--group-by-length", action="store_true",
                   help="batch similar lengths together to cut padding waste")
    p.add_argument("--no-grad-checkpoint", action="store_true",
                   help="trade VRAM for speed; only if the card has headroom")
    p.add_argument("--resume", action="store_true", help="continue from newest checkpoint")
    p.add_argument("--check", action="store_true", help="render and report, do not train")
    return p.parse_args()


def install_template(tokenizer, path, max_seq):
    """Replace the stock template and undo the two config traps."""
    tokenizer.chat_template = Path(path).read_text(encoding="utf-8")

    # 2048 in tokenizer_config.json against 8192 real positions. SFTTrainer
    # honours model_max_length, so leaving it truncates most conversations.
    if tokenizer.model_max_length < max_seq:
        print(f"[fix] model_max_length {tokenizer.model_max_length} -> {max_seq}", flush=True)
        tokenizer.model_max_length = max_seq

    # Config ships padding_side=left, which is the inference setting.
    tokenizer.padding_side = "right"

    eot = tokenizer.convert_tokens_to_ids(EOT_TOKEN)
    print(f"[fix] eos={tokenizer.eos_token!r} id={tokenizer.eos_token_id} "
          f"eot_id={eot} pad={tokenizer.pad_token!r}", flush=True)
    if tokenizer.eos_token_id != eot:
        raise SystemExit(
            f"eos is {tokenizer.eos_token!r}, not {EOT_TOKEN} -- the template ends "
            f"turns with {EOT_TOKEN} and the model would never learn to stop")
    return tokenizer


def assert_text_only_lora(model):
    """Every adapted module must be a decoder-layer projection.

    Cheap insurance against a target list that quietly picks up an embedding or
    an lm_head copy, which would multiply the adapter size and change what
    "adapter-only" means for the repo.
    """
    adapted = {n.split(".lora_")[0] for n, _ in model.named_parameters() if ".lora_" in n}
    stray = sorted(n for n in adapted if ".layers." not in n)
    if stray:
        raise SystemExit(f"LoRA landed outside the decoder layers: {stray[:5]}")
    print(f"[lora] {len(adapted)} modules adapted, all decoder projections", flush=True)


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
    tokenizer = install_template(get_tokenizer(processor), args.template, args.max_seq)
    print(f"[env] tokenizer={type(tokenizer).__name__} vocab={len(tokenizer)}", flush=True)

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
    assert_text_only_lora(model)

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

    # The template is the single highest-risk piece: it fails by producing
    # plausible text, not by raising. Prove a tool call survived the render.
    rendered = "\n".join(train_ds["text"][:2000])
    emitted = rendered.count('{"name": "predict_earnings"')
    offered = rendered.count("Fungsi yang tersedia:")
    results = rendered.count("<tool_response>")
    print(f"[template] tool calls rendered={emitted} schemas offered={offered} "
          f"tool results={results}", flush=True)
    if offered and not emitted:
        raise SystemExit("tools offered but no call rendered -- the template dropped them")

    if args.check:
        print("[check] sample render:\n" + train_ds["text"][0][:1200], flush=True)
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
        max_steps=args.max_steps or -1,
        learning_rate=args.lr,
        logging_steps=10,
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

    # A tool result inside the loss would teach the model to write its own
    # forecasts. Check the masked labels of a tool-bearing example, not the text.
    for row in trainer.train_dataset:
        kept = tokenizer.decode([t for t in row["labels"] if t != -100])
        if "predict_earnings" in kept:
            if "<tool_response>" in kept:
                raise SystemExit("tool results are inside the loss -- masking is wrong")
            print("[mask] tool call trained, tool result masked out", flush=True)
            break

    resume = newest_checkpoint(args.output_dir) if args.resume else None
    print(f"[train] starting{f' from {resume}' if resume else ''}", flush=True)

    start = time.time()
    stats = trainer.train(resume_from_checkpoint=resume)
    print(f"[train] finished in {(time.time()-start)/60:.1f} min", flush=True)
    print(f"[train] metrics {stats.metrics}", flush=True)

    os.makedirs(args.adapter_dir, exist_ok=True)
    model.save_pretrained(args.adapter_dir)
    tokenizer.save_pretrained(args.adapter_dir)
    print(f"[save] adapter -> {args.adapter_dir}", flush=True)
    print("[done] TRAINING_COMPLETE", flush=True)


if __name__ == "__main__":
    main()
