"""LoRA fine-tune a causal LLM (default: TigerLLM-1B-it) on Vashantor and score the test set.

    python -m src.mt.finetune_llm --direction std2dia
    python -m src.mt.finetune_llm --direction dia2std --model md-nishat-008/TigerLLM-1B-it

Same protocol as src/mt/finetune_t5.py so the numbers compare: same splits, batch 32,
max 40 epochs, early stopping on validation chrF++ (greedy, patience 6), best epoch
restored, beam 5 on the test set, same normaliser and metrics.

LLM specifics: the model's chat template wraps a fixed instruction + the source sentence;
loss is on the answer tokens only (prompt masked). Base weights are frozen in bf16, LoRA
adapters train in fp32 under bf16 autocast. Only the first line of each answer is kept.

Needs transformers >= 4.50 (Gemma 3) and peft. They live in the project-local .pylibs folder
(pip install --target .pylibs --no-deps transformers==4.57.1 tokenizers==0.22.1 peft==0.17.1)
so the global Python packages (used by the BanglaT5 script) stay untouched.
"""
import sys
from pathlib import Path

_PYLIBS = Path(__file__).resolve().parents[2] / ".pylibs"
if _PYLIBS.exists():
    sys.path.insert(0, str(_PYLIBS))
# A globally installed 'kernels' package is incompatible with the installed huggingface_hub and
# crashes transformers' optional import of it. We do not use it: mark it as absent.
sys.modules.setdefault("kernels", None)

import argparse  # noqa: E402
import math  # noqa: E402
import random  # noqa: E402
import time  # noqa: E402

import numpy as np  # noqa: E402
import torch  # noqa: E402
import transformers  # noqa: E402
from peft import LoraConfig, get_peft_model  # noqa: E402
from sacrebleu import corpus_bleu, corpus_chrf  # noqa: E402
from torch.utils.data import DataLoader  # noqa: E402
from transformers import AutoModelForCausalLM, AutoTokenizer, get_linear_schedule_with_warmup  # noqa: E402

from ..common import lib_versions, load_config, now_iso, write_json, write_jsonl  # noqa: E402
from .data import DIRECTIONS, file_hashes, load_split, sides  # noqa: E402
from .metrics import score  # noqa: E402
from .textnorm import NORMALIZER, normalize  # noqa: E402

TARGET_MODULES = ["q_proj", "k_proj", "v_proj", "o_proj", "gate_proj", "up_proj", "down_proj"]


def set_seed(seed):
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    torch.cuda.manual_seed_all(seed)


def instruction(cfg, dialect, direction, text):
    names = {"standard": "Standard Bangla", "dialect_text": f"{cfg['dialects'][dialect]['name']} dialect"}
    src, tgt = sides(direction)
    return f"Translate this sentence from {names[src]} to {names[tgt]}.\n{normalize(text)}"


def prompt_ids(tok, text):
    p = tok.apply_chat_template([{"role": "user", "content": text}], tokenize=False, add_generation_prompt=True)
    return tok(p, add_special_tokens=False).input_ids  # template already has <bos>


def make_loader(tok, cfg, a, rows, src, tgt, end_id):
    enc = []
    for r in rows:
        p = prompt_ids(tok, instruction(cfg, a.dialect, a.direction, r[src]))
        y = tok(normalize(r[tgt]), add_special_tokens=False).input_ids + [end_id]
        ids = (p + y)[: a.max_len]
        lab = ([-100] * len(p) + y)[: a.max_len]
        enc.append((ids, lab))

    def collate(batch):
        m = max(len(x) for x, _ in batch)
        ids = torch.full((len(batch), m), tok.pad_token_id)
        att = torch.zeros((len(batch), m), dtype=torch.long)
        lab = torch.full((len(batch), m), -100)
        for i, (x, y) in enumerate(batch):
            ids[i, :len(x)], att[i, :len(x)], lab[i, :len(y)] = torch.tensor(x), 1, torch.tensor(y)
        return ids, att, lab

    return DataLoader(enc, batch_size=a.batch_size, shuffle=True, collate_fn=collate,
                      generator=torch.Generator().manual_seed(a.seed))


@torch.no_grad()
def translate(model, tok, cfg, a, texts, beams, eos_ids):
    model.eval()
    tok.padding_side = "left"
    out = []
    for i in range(0, len(texts), a.eval_batch_size):
        prompts = [tok.apply_chat_template([{"role": "user", "content": instruction(cfg, a.dialect, a.direction, t)}],
                                           tokenize=False, add_generation_prompt=True)
                   for t in texts[i:i + a.eval_batch_size]]
        enc = tok(prompts, add_special_tokens=False, padding=True, return_tensors="pt").to("cuda")
        with torch.autocast("cuda", dtype=torch.bfloat16):
            gen = model.generate(**enc, max_new_tokens=a.max_new_tokens, do_sample=False, num_beams=beams,
                                 eos_token_id=eos_ids, pad_token_id=tok.pad_token_id)
        for s in tok.batch_decode(gen[:, enc.input_ids.shape[1]:], skip_special_tokens=True):
            lines = [ln.strip() for ln in s.strip().splitlines() if ln.strip()]
            out.append(" ".join(lines[0].split()) if lines else "")
    tok.padding_side = "right"
    return out


def run(cfg, a):
    set_seed(a.seed)
    if not torch.cuda.is_available():
        raise SystemExit("needs a CUDA GPU")
    src, tgt = sides(a.direction)
    train, val, test = (load_split(cfg, a.dialect, s) for s in ("train", "val", "test"))
    short = a.model.split("/")[-1]
    name = f"{short}-lora_{a.dialect}_{a.direction}"
    out_dir = cfg.path("drafts_dir").parent / "mt" / "runs" / name
    out_dir.mkdir(parents=True, exist_ok=True)
    print(f"== {name} | transformers {transformers.__version__} | train {len(train)} val {len(val)} test {len(test)}")

    tok = AutoTokenizer.from_pretrained(a.model)
    tok.padding_side = "right"
    end_id = tok.convert_tokens_to_ids("<end_of_turn>")
    eos_ids = sorted({tok.eos_token_id, end_id})
    base = AutoModelForCausalLM.from_pretrained(a.model, dtype=torch.bfloat16, attn_implementation="eager").to("cuda")
    lcfg = LoraConfig(r=a.lora_r, lora_alpha=a.lora_alpha, lora_dropout=a.lora_dropout,
                      target_modules=TARGET_MODULES, task_type="CAUSAL_LM")
    model = get_peft_model(base, lcfg)
    n_all = sum(p.numel() for p in model.parameters())
    n_train = sum(p.numel() for p in model.parameters() if p.requires_grad)
    print(f"   params {n_all / 1e6:.0f}M, trainable (LoRA) {n_train / 1e6:.1f}M "
          f"({100 * n_train / n_all:.2f}%) | adapter dtype {next(p for p in model.parameters() if p.requires_grad).dtype}")

    dl = make_loader(tok, cfg, a, train, src, tgt, end_id)
    params = [p for p in model.parameters() if p.requires_grad]
    opt = torch.optim.AdamW(params, lr=a.lr, weight_decay=a.weight_decay)
    total = a.epochs * len(dl)
    sched = get_linear_schedule_with_warmup(opt, int(a.warmup * total), total)

    best, best_state, bad, log = -1.0, None, 0, []
    t0 = time.time()
    for ep in range(1, a.epochs + 1):
        model.train()
        te, losses = time.time(), []
        for ids, att, lab in dl:
            ids, att, lab = ids.cuda(), att.cuda(), lab.cuda()
            with torch.autocast("cuda", dtype=torch.bfloat16):
                loss = model(input_ids=ids, attention_mask=att, labels=lab).loss
            loss.backward()
            torch.nn.utils.clip_grad_norm_(params, 1.0)
            opt.step()
            sched.step()
            opt.zero_grad(set_to_none=True)
            losses.append(loss.item())
        train_s = time.time() - te
        hyp = [normalize(h) for h in translate(model, tok, cfg, a, [r[src] for r in val], 1, eos_ids)]
        refs = [normalize(r[tgt]) for r in val]
        vchrf, vbleu = corpus_chrf(hyp, [refs], word_order=2).score, corpus_bleu(hyp, [refs]).score
        row = {"epoch": ep, "train_loss": round(float(np.mean(losses)), 4), "val_chrf++": round(vchrf, 2),
               "val_bleu": round(vbleu, 2), "lr": sched.get_last_lr()[0], "train_s": round(train_s, 1),
               "epoch_s": round(time.time() - te, 1)}
        improved = vchrf > best + 1e-6
        if improved:
            best, bad = vchrf, 0
            best_state = {k: v.detach().to("cpu", copy=True) for k, v in model.state_dict().items() if "lora_" in k}
        else:
            bad += 1
        row["best"] = improved
        log.append(row)
        print(f"   ep {ep:>2} loss {row['train_loss']:.4f} | val chrF++ {vchrf:5.2f} BLEU {vbleu:5.2f} "
              f"| train {row['train_s']}s, total {row['epoch_s']}s {'*' if improved else ''}", flush=True)
        if not math.isfinite(row["train_loss"]):
            print("   STOP: loss is not finite")
            break
        if bad >= a.patience:
            print(f"   early stop: no val improvement for {a.patience} epochs")
            break
    train_total = round(time.time() - t0, 1)
    model.load_state_dict(best_state, strict=False)
    best_ep = max((r for r in log if r["best"]), key=lambda r: r["val_chrf++"])["epoch"]

    tt = time.time()
    hyps = translate(model, tok, cfg, a, [r[src] for r in test], a.beams, eos_ids)
    decode_s = round(time.time() - tt, 1)
    preds = [{"idx": r["idx"], "src": r[src], "ref": r[tgt], "hyp": h} for r, h in zip(test, hyps)]
    metrics = score(hyps, [r[tgt] for r in test])
    print(f"   TEST (beam {a.beams}, best epoch {best_ep}): {metrics}")

    write_jsonl(out_dir / "log.jsonl", log)
    write_jsonl(out_dir / "test_preds.jsonl", preds)
    meta = {"system": f"{short}-lora", "kind": "fine-tuned", "method": "lora", "dialect": a.dialect,
            "direction": a.direction, "created": now_iso(), "test": metrics, "best_epoch": best_ep,
            "best_val_chrf++": round(best, 2), "epochs_run": len(log), "train_s": train_total,
            "test_decode_s": decode_s, "params": n_all, "trainable_params": n_train,
            "precision": "base bf16 (frozen), LoRA fp32, bf16 autocast", "settings": vars(a),
            "prompt_example": instruction(cfg, a.dialect, a.direction, test[0][src]),
            "postprocess": "first non-empty line of the answer", "normalizer": NORMALIZER,
            "device": torch.cuda.get_device_name(0), "data_sha256": file_hashes(cfg, a.dialect),
            "libs": {**lib_versions(), "torch": torch.__version__, "transformers": transformers.__version__,
                     "peft": __import__("peft").__version__}}
    write_json(out_dir / "result.json", meta)
    preds_dir = out_dir.parent.parent / "preds"
    write_jsonl(preds_dir / f"{name}.jsonl", [dict(p, system=meta["system"], direction=a.direction) for p in preds])
    write_json(preds_dir / f"{name}.meta.json", meta)
    if not a.no_save:
        model.save_pretrained(out_dir / "adapter")  # LoRA weights only (tens of MB)
    print(f"   -> {out_dir}")
    return meta


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--model", default="md-nishat-008/TigerLLM-1B-it")
    ap.add_argument("--direction", required=True, choices=DIRECTIONS)
    ap.add_argument("--dialect", default="chittagong")
    ap.add_argument("--epochs", type=int, default=40)
    ap.add_argument("--patience", type=int, default=6)
    ap.add_argument("--batch-size", type=int, default=32)
    ap.add_argument("--eval-batch-size", type=int, default=64)
    ap.add_argument("--lr", type=float, default=2e-4)
    ap.add_argument("--weight-decay", type=float, default=0.0)
    ap.add_argument("--warmup", type=float, default=0.1)
    ap.add_argument("--lora-r", type=int, default=16)
    ap.add_argument("--lora-alpha", type=int, default=32)
    ap.add_argument("--lora-dropout", type=float, default=0.05)
    ap.add_argument("--max-len", type=int, default=160)
    ap.add_argument("--max-new-tokens", type=int, default=64)
    ap.add_argument("--beams", type=int, default=5)
    ap.add_argument("--seed", type=int, default=2027)
    ap.add_argument("--no-save", action="store_true")
    ap.add_argument("--config")
    a = ap.parse_args()
    run(load_config(a.config), a)


if __name__ == "__main__":
    main()
