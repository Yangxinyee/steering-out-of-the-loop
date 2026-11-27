"""Speed and agreement of the fast linear-attention kernels in the SFT step: the first --n
examples of wsa.sft's first optimizer step (same seed, order, model setup and loss), forward and backward one at a
time, no optimizer update. Prints and writes the time per example, the per-example losses, the gradient norm, the peak
memory and whether transformers logged a fallback to a reference PyTorch implementation. Run once with PYTHONPATH
pointing at the kernels and once without, on the same card, and compare (the ratio of times scales wsa.sft's logged
step time).

    python -m wsa.sft_speed --ckpt ckpt/base --data data/sft/train.jsonl --n 16 --out <json>
"""
import argparse
import json
import logging
import random
import time

from wsa.sft import CHUNK, build


def main(a):
    import torch
    from torch.utils.checkpoint import checkpoint
    import transformers
    from transformers import AutoTokenizer, Qwen3_5ForConditionalGeneration
    msgs = []

    class Grab(logging.Handler):
        def emit(self, r):
            msgs.append(r.getMessage())
    transformers.logging.set_verbosity_warning()
    transformers.logging.get_logger().addHandler(Grab())
    torch.manual_seed(0)
    rng = random.Random(0)
    tok = AutoTokenizer.from_pretrained(a.ckpt)
    rows = [json.loads(l) for l in open(a.data)]
    seqs = build(tok, rows, a.max_len)
    o = list(range(len(seqs)))
    rng.shuffle(o)
    batch = o[:a.n]
    model = Qwen3_5ForConditionalGeneration.from_pretrained(a.ckpt, dtype=torch.float32).to("cuda")
    model.config.use_cache = False
    model.gradient_checkpointing_enable(gradient_checkpointing_kwargs={"use_reentrant": False})
    model.train()
    params = [p for n, p in model.named_parameters() if n.startswith("model.language_model.")]
    for n, p in model.named_parameters():
        p.requires_grad = n.startswith("model.language_model.")
    lm, head = model.model.language_model, model.lm_head

    def chunk_loss(h, y):
        return torch.nn.functional.cross_entropy(head(h).float(), y, reduction="sum")

    ntok = sum(len(seqs[j][1]) for j in batch)
    times, losses = [], []
    for j in batch:
        p, t = seqs[j]
        torch.cuda.synchronize()
        t0 = time.time()
        ids = torch.tensor([p + t], device="cuda")
        with torch.autocast("cuda", dtype=torch.bfloat16):
            h = lm(input_ids=ids).last_hidden_state[0, len(p) - 1:-1]
            y = torch.tensor(t, device="cuda")
            loss = sum(checkpoint(chunk_loss, h[i:i + CHUNK], y[i:i + CHUNK], use_reentrant=False)
                       for i in range(0, len(t), CHUNK)) / ntok
        loss.backward()
        torch.cuda.synchronize()
        times.append(time.time() - t0)
        losses.append(float(loss))
        print(f"example {len(times)}/{a.n}: {len(p) + len(t)} tokens, {times[-1]:.2f} s", flush=True)
    gn = float(torch.linalg.vector_norm(torch.stack([q.grad.norm() for q in params if q.grad is not None])))
    import importlib.util as u
    out = {"fla": bool(u.find_spec("fla")), "causal_conv1d": bool(u.find_spec("causal_conv1d")),
           "fallback_warnings": [m for m in msgs if "falling back" in m or "fast path" in m],
           "examples": a.n, "tokens": [len(seqs[j][0]) + len(seqs[j][1]) for j in batch], "seconds": times,
           "seconds_after_first": sum(times[1:]), "losses": losses, "grad_norm": gn,
           "peak_gib": torch.cuda.max_memory_allocated() / 2 ** 30}
    print(json.dumps({k: v for k, v in out.items() if k not in ("seconds", "losses", "tokens")}), flush=True)
    json.dump(out, open(a.out, "w"), indent=1)


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--ckpt", required=True)
    ap.add_argument("--data", required=True)
    ap.add_argument("--n", type=int, default=16)
    ap.add_argument("--max-len", type=int, default=13312)
    ap.add_argument("--out", required=True)
    main(ap.parse_args())
