import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))
from avis.eval.faithfulness import report_stats, unsupported_numbers  # noqa: E402
from avis.train.sft import IGNORE, SFTConfig, encode_example  # noqa: E402


class CharTok:
    """Tiny stand-in tokenizer: one id per character."""
    eos_token_id = 0

    def __call__(self, text, add_special_tokens=False):
        class R:
            pass
        r = R()
        r.input_ids = [ord(c) for c in text]
        return r


def test_configs_load():
    for f in (ROOT / "configs" / "train").glob("*.yaml"):
        c = SFTConfig.load(f)
        assert c.run_name and c.quantization in ("none", "nf4")


def test_prompt_is_masked_and_answer_is_learned():
    row = {"input": "olay", "target": '{"decision": "NORMAL"}'}
    e = encode_example(CharTok(), row, max_len=4096)
    n_ans = len(row["target"]) + 1
    assert e["labels"][-n_ans:] == e["input_ids"][-n_ans:]
    assert all(x == IGNORE for x in e["labels"][:-n_ans])
    assert e["labels"][-1] == 0  # EOS is learned


def test_too_long_examples_are_dropped_not_truncated():
    assert encode_example(CharTok(), {"input": "x" * 5000, "target": "{}"}, max_len=1000) is None


def test_faithfulness():
    inp = "[ 10.2 sn] Kişi#1: ... [ 56.8 sn] Kişi#1: 46 sn'dir hareketsiz"
    assert unsupported_numbers("Kişi#1 10. saniyede düştü ve 46 sn'dir hareketsiz", inp) == []
    assert unsupported_numbers("Kişi#1 12. saniyede düştü", inp) == ["12"]
    s = report_stats([{"input": inp, "scored": "ESCALATE",
                       "output": {"decision": "ESCALATE", "report": "Kişi#1 99 sn"}},
                      {"input": inp, "scored": "CHECK", "output": None}])
    assert s["valid_json_rate"] == 0.5 and s["unsupported_number_rate"] == 1.0


def test_score_options_picks_the_option_the_model_prefers():
    """A fake LM that always predicts the next character of 'ESCALATE' must make score_options pick it."""
    import pytest
    torch = pytest.importorskip("torch")
    from avis.llm.score import OPTIONS, score_options

    target = [ord(c) for c in '{"decision": "ESCALATE"']

    class FakeLM(torch.nn.Module):
        def __init__(self):
            super().__init__()
            self.p = torch.nn.Parameter(torch.zeros(1))

        def forward(self, input_ids, attention_mask, position_ids, logits_to_keep):
            B, L = input_ids.shape
            logits = torch.zeros(B, L, 256)
            for b in range(B):
                ids = input_ids[b].tolist()
                for t in range(L):
                    # predict the char that follows the longest matched suffix of the target
                    for k in range(len(target) - 1, 0, -1):
                        if ids[max(0, t - k + 1): t + 1] == target[:k]:
                            logits[b, t, target[k]] = 10.0
                            break
            class O:
                pass
            o = O()
            o.logits = logits[:, -logits_to_keep:]
            return o

    tok = CharTok()
    tok.pad_token_id = 0
    s = score_options(FakeLM(), tok, "### Cevap\n")
    assert OPTIONS[max(range(4), key=lambda i: s[i])] == "ESCALATE", s
