"""Fine-tune BanglaT5 on Vashantor (one dialect, one direction) and score the test set.

    python -m src.mt.finetune_t5 --model csebuetnlp/banglat5_small --direction std2dia
    python -m src.mt.finetune_t5 --model csebuetnlp/banglat5       --direction dia2std

Training: AdamW + linear warmup/decay, bf16 autocast on GPU, early stopping on
validation chrF++ (greedy decoding). The best epoch's weights are restored and the
test set is decoded with beam search. Writes to data/mt/runs/<name>/:
    log.jsonl        one line per epoch (loss, val chrF++/BLEU, time)
    test_preds.jsonl idx, src, ref, hyp
    result.json      test metrics + every setting needed to reproduce the run
    model/           best checkpoint (only with --save-model)
and a copy of the predictions to data/mt/preds/<name>.jsonl for the comparison report.
"""
import argparse
import json
import math
import random
import time

import numpy as np
import torch
from sacrebleu import corpus_bleu, corpus_chrf
from torch.utils.data import DataLoader
from transformers import AutoModelForSeq2SeqLM, AutoTokenizer, get_linear_schedule_with_warmup

from ..common import lib_versions, load_config, now_iso, write_json, write_jsonl
from .data import DIRECTIONS, file_hashes, load_split, sides
from .metrics import score
from .textnorm import NORMALIZER, normalize


def set_seed(seed):
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    torch.cuda.manual_seed_all(seed)
    torch.backends.cudnn.deterministic = True
    torch.backends.cudnn.benchmark = False


def make_batches(tok, rows, src, tgt, max_len, batch_size, shuffle, seed):
    enc = []
    for r in rows:
        x = tok(normalize(r[src]), max_length=max_len, truncation=True).input_ids
        y = tok(normalize(r[tgt]), max_length=max_len, truncation=True).input_ids
        enc.append((x, y))

    def collate(batch):
        xs, ys = zip(*batch)
        mx, my = max(map(len, xs)), max(map(len, ys))
        ids = torch.full((len(xs), mx), tok.pad_token_id)
        att = torch.zeros((len(xs), mx), dtype=torch.long)
        lab = torch.full((len(ys), my), -100)
        for i, (x, y) in enumerate(zip(xs, ys)):
            ids[i, :len(x)], att[i, :len(x)], lab[i, :len(y)] = torch.tensor(x), 1, torch.tensor(y)
        return ids, att, lab

    g = torch.Generator().manual_seed(seed)
    return DataLoader(enc, batch_size=batch_size, shuffle=shuffle, collate_fn=collate, generator=g)


@torch.no_grad()
def translate(model, tok, texts, max_len, beams, batch_size, device):
    model.eval()
    out = []
    for i in range(0, len(texts), batch_size):
        chunk = [normalize(t) for t in texts[i:i + batch_size]]
        enc = tok(chunk, max_length=max_len, truncation=True, padding=True, return_tensors="pt").to(device)
        with torch.autocast("cuda", dtype=torch.bfloat16, enabled=device == "cuda"):
            gen = model.generate(**enc, num_beams=beams, max_new_tokens=max_len, early_stopping=beams > 1)
        out += [" ".join(s.split()) for s in tok.batch_decode(gen, skip_special_tokens=True)]
    return out


def run(cfg, a):
    set_seed(a.seed)
    device = "cuda" if torch.cuda.is_available() else "cpu"
    src, tgt = sides(a.direction)
    train, val, test = (load_split(cfg, a.dialect, s) for s in ("train", "val", "test"))
    short = a.model.split("/")[-1]
    name = f"{short}_{a.dialect}_{a.direction}"
    out_dir = cfg.path("drafts_dir").parent / "mt" / "runs" / name
    out_dir.mkdir(parents=True, exist_ok=True)
    print(f"== {name} | device={device} | train {len(train)} val {len(val)} test {len(test)} | normalizer={NORMALIZER}")

    tok = AutoTokenizer.from_pretrained(a.model, use_fast=False)
    model = AutoModelForSeq2SeqLM.from_pretrained(a.model).to(device)
    n_params = sum(p.numel() for p in model.parameters())
    dl = make_batches(tok, train, src, tgt, a.max_len, a.batch_size, True, a.seed)
    opt = torch.optim.AdamW(model.parameters(), lr=a.lr, weight_decay=a.weight_decay)
    total = a.epochs * len(dl)
    sched = get_linear_schedule_with_warmup(opt, int(a.warmup * total), total)

    best, best_state, bad, log = -1.0, None, 0, []
    t0 = time.time()
    for ep in range(1, a.epochs + 1):
        model.train()
        te, losses = time.time(), []
        for ids, att, lab in dl:
            ids, att, lab = ids.to(device), att.to(device), lab.to(device)
            with torch.autocast("cuda", dtype=torch.bfloat16, enabled=device == "cuda"):
                loss = model(input_ids=ids, attention_mask=att, labels=lab).loss
            loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
            opt.step()
            sched.step()
            opt.zero_grad(set_to_none=True)
            losses.append(loss.item())
        hyp = [normalize(h) for h in translate(model, tok, [r[src] for r in val], a.max_len, 1, a.eval_batch_size, device)]
        refs = [normalize(r[tgt]) for r in val]
        vchrf = corpus_chrf(hyp, [refs], word_order=2).score
        vbleu = corpus_bleu(hyp, [refs]).score
        row = {"epoch": ep, "train_loss": round(float(np.mean(losses)), 4), "val_chrf++": round(vchrf, 2),
               "val_bleu": round(vbleu, 2), "lr": sched.get_last_lr()[0], "epoch_s": round(time.time() - te, 1)}
        improved = vchrf > best + 1e-6
        if improved:
            best, bad = vchrf, 0
            best_state = {k: v.detach().to("cpu", copy=True) for k, v in model.state_dict().items()}
        else:
            bad += 1
        row["best"] = improved
        log.append(row)
        print(f"   ep {ep:>2} loss {row['train_loss']:.4f} | val chrF++ {vchrf:5.2f} BLEU {vbleu:5.2f} "
              f"| {row['epoch_s']}s {'*' if improved else ''}")
        if not math.isfinite(row["train_loss"]):
            print("   STOP: loss is not finite")
            break
        if bad >= a.patience:
            print(f"   early stop: no val improvement for {a.patience} epochs")
            break
    train_s = round(time.time() - t0, 1)
    model.load_state_dict(best_state)
    best_ep = max((r for r in log if r["best"]), key=lambda r: r["val_chrf++"])["epoch"]

    tt = time.time()
    hyps = translate(model, tok, [r[src] for r in test], a.max_len, a.beams, a.eval_batch_size, device)
    decode_s = round(time.time() - tt, 1)
    preds = [{"idx": r["idx"], "src": r[src], "ref": r[tgt], "hyp": h} for r, h in zip(test, hyps)]
    metrics = score(hyps, [r[tgt] for r in test])
    print(f"   TEST (beam {a.beams}, best epoch {best_ep}): {metrics}")

    write_jsonl(out_dir / "log.jsonl", log)
    write_jsonl(out_dir / "test_preds.jsonl", preds)
    meta = {"system": short, "kind": "fine-tuned", "dialect": a.dialect, "direction": a.direction,
            "created": now_iso(), "test": metrics, "best_epoch": best_ep, "best_val_chrf++": round(best, 2),
            "epochs_run": len(log), "train_s": train_s, "test_decode_s": decode_s, "params": n_params,
            "settings": vars(a), "normalizer": NORMALIZER, "device": torch.cuda.get_device_name(0) if device == "cuda" else "cpu",
            "data_sha256": file_hashes(cfg, a.dialect), "libs": {**lib_versions(), "torch": torch.__version__,
                                                                  "transformers": __import__("transformers").__version__}}
    write_json(out_dir / "result.json", meta)
    preds_dir = out_dir.parent.parent / "preds"
    write_jsonl(preds_dir / f"{name}.jsonl", [dict(p, system=short, direction=a.direction) for p in preds])
    write_json(preds_dir / f"{name}.meta.json", meta)
    if a.save_model:
        model.save_pretrained(out_dir / "model")
        tok.save_pretrained(out_dir / "model")
    print(f"   -> {out_dir}")
    return meta


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--model", required=True, help="csebuetnlp/banglat5 or csebuetnlp/banglat5_small")
    ap.add_argument("--direction", required=True, choices=DIRECTIONS)
    ap.add_argument("--dialect", default="chittagong")
    ap.add_argument("--epochs", type=int, default=40)
    ap.add_argument("--patience", type=int, default=6)
    ap.add_argument("--batch-size", type=int, default=32)
    ap.add_argument("--eval-batch-size", type=int, default=64)
    ap.add_argument("--lr", type=float, default=None, help="default 5e-4 for small, 3e-4 otherwise")
    ap.add_argument("--weight-decay", type=float, default=0.01)
    ap.add_argument("--warmup", type=float, default=0.1)
    ap.add_argument("--max-len", type=int, default=96)
    ap.add_argument("--beams", type=int, default=5)
    ap.add_argument("--seed", type=int, default=2027)
    ap.add_argument("--save-model", action="store_true")
    ap.add_argument("--config")
    a = ap.parse_args()
    if a.lr is None:
        a.lr = 5e-4 if a.model.endswith("small") else 3e-4
    run(load_config(a.config), a)


if __name__ == "__main__":
    main()
