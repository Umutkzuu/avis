"""Supervised fine-tuning of Model 2 (Bilge-9B) with LoRA / QLoRA.

Everything that changes between runs lives in a YAML config (configs/train/*.yaml).
Loss is computed only on the answer (JSON) tokens; the prompt is masked with -100.
"""
from __future__ import annotations

import json
import time
from dataclasses import asdict, dataclass, field
from pathlib import Path

import yaml

from avis.llm.score import build_prompt

IGNORE = -100


@dataclass
class SFTConfig:
    run_name: str
    model_id: str = "BILGEM-AI/Bilge-9B-base"
    quantization: str = "none"          # "none" (bf16 LoRA) | "nf4" (QLoRA)
    lora_r: int = 16
    lora_alpha: int = 32
    lora_dropout: float = 0.05
    target_modules: list[str] = field(default_factory=lambda: [
        "q_proj", "k_proj", "v_proj", "o_proj", "gate_proj", "up_proj", "down_proj"])
    max_len: int = 768
    epochs: float = 1.0
    lr: float = 2e-4
    batch_size: int = 8
    grad_accum: int = 2
    warmup_ratio: float = 0.03
    weight_decay: float = 0.0
    seed: int = 0
    n_train: int | None = None          # subset for debugging (None = all)
    n_eval: int = 500
    n_generate: int = 50
    gradient_checkpointing: bool = True
    hub_repo: str | None = None         # e.g. "umutkzu/avis-bilge9b-model2" (private)
    report_to: str = "none"             # "wandb" if configured

    @staticmethod
    def load(path: str | Path, **overrides) -> "SFTConfig":
        d = yaml.safe_load(Path(path).read_text(encoding="utf-8"))
        d.update({k: v for k, v in overrides.items() if v is not None})
        return SFTConfig(**d)

    def to_dict(self) -> dict:
        return asdict(self)


def encode_example(tok, row: dict, max_len: int) -> dict | None:
    """Tokenize prompt + target; mask the prompt. Returns None if the answer would be truncated."""
    prompt = build_prompt(row["input"])
    p_ids = tok(prompt, add_special_tokens=False).input_ids
    t_ids = tok(row["target"], add_special_tokens=False).input_ids + [tok.eos_token_id]
    if len(p_ids) + len(t_ids) > max_len:
        return None
    ids = p_ids + t_ids
    return {"input_ids": ids, "attention_mask": [1] * len(ids), "labels": [IGNORE] * len(p_ids) + t_ids}


class Collator:
    def __init__(self, pad_id: int):
        self.pad_id = pad_id

    def __call__(self, batch: list[dict]) -> dict:
        import torch
        L = max(len(b["input_ids"]) for b in batch)
        out = {"input_ids": [], "attention_mask": [], "labels": []}
        for b in batch:
            n = L - len(b["input_ids"])
            out["input_ids"].append(b["input_ids"] + [self.pad_id] * n)
            out["attention_mask"].append(b["attention_mask"] + [0] * n)
            out["labels"].append(b["labels"] + [IGNORE] * n)
        return {k: torch.tensor(v) for k, v in out.items()}


def load_model(cfg: SFTConfig, for_training: bool = True):
    import torch
    from transformers import AutoModelForCausalLM, AutoTokenizer, BitsAndBytesConfig

    bf16 = torch.cuda.is_available() and torch.cuda.get_device_capability()[0] >= 8
    dtype = torch.bfloat16 if bf16 else torch.float16
    kw = {"device_map": "auto", "dtype": dtype}
    if cfg.quantization == "nf4":
        kw["quantization_config"] = BitsAndBytesConfig(
            load_in_4bit=True, bnb_4bit_quant_type="nf4", bnb_4bit_use_double_quant=True,
            bnb_4bit_compute_dtype=dtype)
    tok = AutoTokenizer.from_pretrained(cfg.model_id)
    if tok.pad_token_id is None:
        tok.pad_token = tok.eos_token
    model = AutoModelForCausalLM.from_pretrained(cfg.model_id, **kw)
    if for_training:
        from peft import LoraConfig, get_peft_model, prepare_model_for_kbit_training
        if cfg.quantization == "nf4":
            model = prepare_model_for_kbit_training(model, use_gradient_checkpointing=cfg.gradient_checkpointing)
        elif cfg.gradient_checkpointing:
            model.gradient_checkpointing_enable()
            model.enable_input_require_grads()
        model = get_peft_model(model, LoraConfig(
            r=cfg.lora_r, lora_alpha=cfg.lora_alpha, lora_dropout=cfg.lora_dropout,
            target_modules=cfg.target_modules, task_type="CAUSAL_LM"))
    return model, tok, dtype


def training_kwargs(cfg: SFTConfig, out: Path, bf16: bool) -> dict:
    """TrainingArguments for transformers 5.x (warmup ratio -> warmup_steps float, group_by_length ->
    train_sampling_strategy). Unknown keys are dropped with a warning so a library bump fails loudly
    in the log instead of crashing mid-session."""
    import dataclasses
    import warnings

    from transformers import TrainingArguments

    kw = dict(
        output_dir=str(out), run_name=cfg.run_name, seed=cfg.seed,
        num_train_epochs=cfg.epochs, learning_rate=cfg.lr, lr_scheduler_type="cosine",
        warmup_steps=cfg.warmup_ratio, weight_decay=cfg.weight_decay,
        per_device_train_batch_size=cfg.batch_size, per_device_eval_batch_size=cfg.batch_size,
        gradient_accumulation_steps=cfg.grad_accum, bf16=bf16, fp16=not bf16,
        logging_steps=10, eval_strategy="steps", eval_steps=50,
        save_strategy="steps", save_steps=100, save_total_limit=2,
        report_to=cfg.report_to, remove_unused_columns=False,
        dataloader_num_workers=2, train_sampling_strategy="group_by_length")
    known = {f.name for f in dataclasses.fields(TrainingArguments)}
    dropped = sorted(set(kw) - known)
    if dropped:
        warnings.warn(f"TrainingArguments does not accept {dropped}; ignored")
    return {k: v for k, v in kw.items() if k in known}


def train(cfg: SFTConfig, data: dict, out_dir: str | Path = "runs") -> tuple:
    """Fine-tune and return (model, tok, info). `data` is make_sft.build() output."""
    import torch
    from transformers import Trainer, TrainingArguments, set_seed

    set_seed(cfg.seed)
    out = Path(out_dir) / cfg.run_name
    out.mkdir(parents=True, exist_ok=True)
    model, tok, dtype = load_model(cfg)
    rows = data["train"][: cfg.n_train] if cfg.n_train else data["train"]
    enc = [e for e in (encode_example(tok, r, cfg.max_len) for r in rows) if e]
    val = [e for e in (encode_example(tok, r, cfg.max_len) for r in data["val"][:200]) if e]
    skipped = len(rows) - len(enc)
    args = TrainingArguments(**training_kwargs(cfg, out, dtype == torch.bfloat16))
    trainer = Trainer(model=model, args=args, train_dataset=enc, eval_dataset=val,
                      data_collator=Collator(tok.pad_token_id))
    t0 = time.time()
    trainer.train()
    info = {"train_seconds": round(time.time() - t0, 1), "n_train": len(enc), "skipped_too_long": skipped,
            "trainable_params": sum(p.numel() for p in model.parameters() if p.requires_grad),
            "peak_vram_gb": round(torch.cuda.max_memory_allocated() / 1024**3, 2),
            "log_history": trainer.state.log_history, "config": cfg.to_dict()}
    model.save_pretrained(out / "adapter")
    tok.save_pretrained(out / "adapter")
    (out / "train_info.json").write_text(json.dumps(info, ensure_ascii=False, indent=1))
    return model, tok, info
