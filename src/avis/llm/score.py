"""Prompt formatting and decision scoring shared by every notebook and training run."""
from __future__ import annotations

from avis.llm.prompt import SYSTEM_TR

OPTIONS = ["NORMAL", "CHECK", "ESCALATE", "CRITICAL"]
ANSWER_HEAD = "### Cevap\n"
DECISION_PREFIX = '{"decision": "'


def build_prompt(input_text: str, shots: list[dict] | None = None) -> str:
    """Prompt up to (and including) the answer header. Fine-tuned models use shots=None."""
    parts = [SYSTEM_TR, ""]
    for i, s in enumerate(shots or [], 1):
        parts += [f"### Örnek {i}", s["input"], ANSWER_HEAD + s["target"], ""]
    parts += ["### Görev", input_text, ANSWER_HEAD]
    return "\n".join(parts)


def score_options(model, tok, prompt: str) -> list[float]:
    """Log-probability of each decision string after `prompt + DECISION_PREFIX` (one batched forward)."""
    import torch

    # Tokenize exactly as in training: prompt and answer are encoded separately and concatenated.
    p_ids = tok(prompt, add_special_tokens=False).input_ids
    head = tok(DECISION_PREFIX, add_special_tokens=False).input_ids
    enc, spans = [], []
    for o in OPTIONS:
        a = tok(DECISION_PREFIX + o + '"', add_special_tokens=False).input_ids
        k = 0
        while k < min(len(head), len(a)) and a[k] == head[k]:
            k += 1
        enc.append(p_ids + a)
        spans.append(len(a) - k)
    L = max(map(len, enc))
    pad = tok.pad_token_id if tok.pad_token_id is not None else tok.eos_token_id
    dev = next(model.parameters()).device
    ids = torch.tensor([[pad] * (L - len(e)) + e for e in enc], device=dev)
    att = torch.tensor([[0] * (L - len(e)) + [1] * len(e) for e in enc], device=dev)
    pos = (att.cumsum(-1) - 1).clamp(min=0)
    K = max(spans) + 1
    with torch.no_grad():
        logits = model(input_ids=ids, attention_mask=att, position_ids=pos, logits_to_keep=K).logits.float()
    lp = torch.log_softmax(logits, -1)
    return [sum(lp[b, K - 1 - n + j, enc[b][-n + j]].item() for j in range(n)) for b, n in enumerate(spans)]


def predict_decision(model, tok, prompt: str) -> str:
    s = score_options(model, tok, prompt)
    return OPTIONS[max(range(len(OPTIONS)), key=lambda j: s[j])]
