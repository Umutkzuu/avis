"""End-to-end CPU smoke test of the training + evaluation path with a tiny random Qwen3 (Bilge's architecture).

Catches library API changes (e.g. transformers 5.x renamed TrainingArguments fields) before a GPU session.
Skipped automatically where torch / transformers / peft are not installed (e.g. CI).
"""
import sys
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))
sys.path.insert(0, str(ROOT / "scripts"))


class Tok:
    eos_token_id, pad_token_id = 1, 0

    def __call__(self, t, add_special_tokens=False, return_tensors=None):
        import torch
        ids = [2 + (ord(c) % 250) for c in t]
        if return_tensors == "pt":
            class B(dict):
                def to(self, d):
                    return self
            return B(input_ids=torch.tensor([ids]), attention_mask=torch.ones(1, len(ids), dtype=torch.long))

        class R:
            pass
        r = R()
        r.input_ids = ids
        return r

    def decode(self, ids, skip_special_tokens=True):
        return "".join(chr(97 + int(i) % 26) for i in ids)


def test_train_and_evaluate_tiny_qwen3(tmp_path):
    pytest.importorskip("torch")
    pytest.importorskip("peft")
    tf = pytest.importorskip("transformers")
    from peft import LoraConfig, get_peft_model

    from avis.train.evaluate import evaluate_model
    from avis.train.sft import Collator, SFTConfig, encode_example, training_kwargs
    from make_sft import build

    cfg = SFTConfig.load(ROOT / "configs" / "train" / "debug_l4.yaml")
    data, tok = build(200), Tok()
    enc = [e for e in (encode_example(tok, r, 4096) for r in data["train"][:16]) if e]
    val = [e for e in (encode_example(tok, r, 4096) for r in data["val"][:4]) if e]
    model = tf.Qwen3ForCausalLM(tf.Qwen3Config(vocab_size=256, hidden_size=32, intermediate_size=64,
                                               num_hidden_layers=2, num_attention_heads=2,
                                               num_key_value_heads=1, head_dim=16))
    model = get_peft_model(model, LoraConfig(r=4, lora_alpha=8, target_modules=cfg.target_modules,
                                             task_type="CAUSAL_LM"))
    kw = training_kwargs(cfg, tmp_path, bf16=True)
    kw.update(bf16=False, fp16=False, use_cpu=True, max_steps=2, eval_steps=1, logging_steps=1,
              dataloader_num_workers=0, save_strategy="no", report_to="none")
    trainer = tf.Trainer(model=model, args=tf.TrainingArguments(**kw), train_dataset=enc,
                         eval_dataset=val, data_collator=Collator(0))
    trainer.train()
    assert any("eval_loss" in h for h in trainer.state.log_history)
    m = evaluate_model(model, tok, data["test"][:4], n_generate=1, max_new_tokens=4)
    assert m["n"] == 4 and "report" in m
