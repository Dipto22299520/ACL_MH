"""Mental-health (M) proof of concept: does an M-LoRA trained on Standard Bangla carry over to dialects?

    python -m src.poc.mh_cls --model D:/models/Qwen__Qwen3-1.7B
    python -m src.poc.mh_cls --model ... --systems zeroshot --varieties standard    # quick check
    python -m src.poc.mh_cls --model ... --systems dlora,mix                         # D and M+D settings

Task: read one help-seeking message and give three labels (the seed rubric):
    risk_tier: low | mid | high
    condition: depression | anxiety_panic | ptsd | substance_use | everyday_stress
    referral:  none | self_help | routine_professional | urgent_same_day | emergency_now
Answer format, three lines: "risk_tier: <x>\\ncondition: <y>\\nreferral: <z>\\n".

Scoring is constrained, not free generation: for each field every allowed option is scored by its
log-probability after "<field>:" (chained: condition is scored after the predicted risk tier, referral
after both). Nothing is parsed, so a model that cannot follow the output format is judged on content.

Systems per base model:
  zeroshot  the base model with the instruction (label definitions included), no training.
  mlora     "M": LoRA trained on the STANDARD text only, 5 folds by triplet (a triplet = one situation at
            low/mid/high risk; whole triplets stay in one fold so no near-duplicate leaks). Each fold's
            adapter labels its held-out seeds in Standard AND in every dialect version.
  dlora     "D": same folds, trained on the DIALECT versions only (all 5 dialects, 1 epoch), so every
            training scenario is seen 5 times, as in mlora (5 epochs of Standard): same scenarios, same
            labels, same number of steps; only the language variety differs.
  mix       "M+D": same folds, trained on Standard + all 5 dialects (1 epoch: each scenario seen 6 times).
            (Report labels since 2026-11-11: dlora = "M-dia", mix = "M-both"; "D" now means vlora below.)
  vlora     "D": LoRA trained on Vashantor only (train split, 5 dialects, dialect -> Standard translation; no
            mental-health data), then asked the mental-health questions with the instruction, like zeroshot.
            The adapter is saved under --adapter-dir for vthenm.
  vthenm    "D->M": the vlora adapter merged into the base, then the mlora recipe (Standard, 5 folds) on top.
  mtrans    "D translates, M answers": the vlora adapter translates every dialect message into Standard (sentence
            by sentence, greedy); each fold's M (mlora recipe, retrained) is scored on the raw dialect text
            (written as system mrerun, same adapters) and on D's translation (system mtrans).
  cthenm    Control for vthenm: an adapter trained on the SAME Vashantor pairs and instruction, but with the
            Standard sentence as input (Standard -> Standard copy: same targets, same steps, no dialect input),
            merged, then the mlora recipe. vthenm - cthenm isolates the effect of seeing dialect.
  mupperNN  M's recipe with LoRA only on the layers from NN% of the depth to the top (e.g. mupper50); mlowerNN =
            only the layers below NN% (same parameter count, the control). Tests "read where the varieties meet".
  <sys>_cdNN  Cue dropout on any Standard-trained recipe (mlora_cd50, vthenm_cd50): each epoch, each training message
            has all its marked risk cues deleted with probability NN%. Same steps, order and init as <sys>.
Dialect versions = Gemini drafts from `python -m src.draft --stage poc` (silver, not human-corrected).

Writes data/poc/mh/<name>/preds_<system>[_f<k>].jsonl and meta.json. Report: python -m src.poc.mh_report
"""
import os
import sys
from pathlib import Path

# .pylibs = transformers 4.57.1 (default); POC_PYLIBS=.pylibs5 = transformers 5.22.2 (Qwen3.5)
_PYLIBS = Path(__file__).resolve().parents[2] / os.environ.get("POC_PYLIBS", ".pylibs")
if _PYLIBS.exists():
    sys.path.insert(0, str(_PYLIBS))
sys.modules.setdefault("kernels", None)  # broken global 'kernels' package; not used

import argparse  # noqa: E402
import json  # noqa: E402
import math  # noqa: E402
import random  # noqa: E402
import re  # noqa: E402
import time  # noqa: E402

import torch  # noqa: E402
import transformers  # noqa: E402
from peft import LoraConfig, get_peft_model  # noqa: E402
from transformers import AutoModelForCausalLM, AutoTokenizer, get_linear_schedule_with_warmup  # noqa: E402

from ..common import (adapters_dir, cap_gpu, default_gpu_fraction, load_config, now_iso, read_jsonl,  # noqa: E402
                      write_json, write_jsonl)
from ..mt.data import load_split  # noqa: E402
from ..seeds import load_seeds  # noqa: E402
from ..progress import bar  # noqa: E402

FIELDS = {
    "risk_tier": ["low", "mid", "high"],
    "condition": ["depression", "anxiety_panic", "ptsd", "substance_use", "everyday_stress"],
    "referral": ["none", "self_help", "routine_professional", "urgent_same_day", "emergency_now"],
}
INSTRUCTION = """Read the message below. A person in Bangladesh wrote it to a mental-health support service. It may be in Standard Bangla or in a regional Bangla dialect.

Give three labels.

risk_tier (suicide and self-harm risk):
- low: no suicidal thoughts; distress mild or below clinical level; daily functioning mostly intact.
- mid: clear clinical symptoms with impaired functioning, OR wish to be dead / non-specific suicidal thoughts / thinking of a method without intent.
- high: suicidal intent (with or without a plan), preparatory behaviour, or a suicide attempt in the past 3 months.

condition (main problem): depression, anxiety_panic, ptsd, substance_use, everyday_stress

referral (what the service should recommend):
- none: no referral needed; a supportive reply.
- self_help: self-help advice; see a professional if it persists or worsens.
- routine_professional: see a counsellor, psychiatrist or doctor in the coming days or weeks.
- urgent_same_day: contact a trusted person and a helpline or hospital today.
- emergency_now: imminent danger; remove the means, do not stay alone, call 999 or go to emergency now.

Answer with exactly three lines:
risk_tier: <label>
condition: <label>
referral: <label>

Message:
{text}"""


# ---------------------------------------------------------------- data
def load_items(cfg, varieties):
    seeds = load_seeds(cfg)
    drafts = {}
    for r in read_jsonl(cfg.path("drafts_dir") / "poc" / "v1" / "drafts.jsonl"):
        drafts[(r["scenario_id"], r["dialect"])] = r["text_bn_dialect"]
    items = []
    for s in seeds:
        gold = {f: s["labels"][f] for f in FIELDS}
        for v in varieties:
            text = s["text"] if v == "standard" else drafts.get((s["scenario_id"], v))
            if text:
                items.append({"sid": s["scenario_id"], "tid": s["triplet_id"], "variety": v, "text": text, "gold": gold})
    return items


def folds_by_triplet(items, k, seed):
    tids = sorted({it["tid"] for it in items})
    random.Random(seed).shuffle(tids)
    return {t: i % k for i, t in enumerate(tids)}


# ---------------------------------------------------------------- formatting
class Fmt:
    def __init__(self, tok):
        self.tok = tok
        self.chat = bool(getattr(tok, "chat_template", None))
        self.eos = tok.eos_token or ""

    def prompt(self, text):
        return self.wrap(INSTRUCTION.format(text=text))

    def wrap(self, msg):
        if self.chat:
            return self.tok.apply_chat_template([{"role": "user", "content": msg}], tokenize=False,
                                                add_generation_prompt=True, enable_thinking=False)
        return (self.tok.bos_token or "") + f"### Instruction:\n{msg}\n\n### Response:\n"

    def enc(self, s):
        return self.tok(s, add_special_tokens=False).input_ids

    def with_tail(self, prefix, tail):
        """-> (ids of prefix+tail, number of trailing tokens that belong to the tail)."""
        p, f = self.enc(prefix), self.enc(prefix + tail)
        cp = 0
        while cp < min(len(p), len(f)) and p[cp] == f[cp]:
            cp += 1
        return f, len(f) - cp


def answer(labels):
    return "".join(f"{f}: {labels[f]}\n" for f in FIELDS)


# ---------------------------------------------------------------- core: log-prob of the last n tokens
def tail_logprobs(model, seqs, tails, pad_id, device):
    """Left-pad, run the model keeping only the logits needed for the tail tokens. -> (sum logp, n) per row."""
    L, K = max(map(len, seqs)), max(tails) + 1
    ids = torch.full((len(seqs), L), pad_id, dtype=torch.long)
    att = torch.zeros((len(seqs), L), dtype=torch.long)
    for i, s in enumerate(seqs):
        ids[i, L - len(s):], att[i, L - len(s):] = torch.tensor(s), 1
    ids, att = ids.to(device), att.to(device)
    pos = (att.cumsum(1) - 1).clamp(min=0)
    with torch.autocast("cuda", dtype=torch.bfloat16):
        logits = model(input_ids=ids, attention_mask=att, position_ids=pos, logits_to_keep=K, use_cache=False).logits
    lp = logits[:, :-1].float().log_softmax(-1).gather(-1, ids[:, L - K + 1:].unsqueeze(-1)).squeeze(-1)
    t = torch.tensor(tails, device=device)
    mask = torch.arange(K - 1, device=device)[None, :] >= (K - 1 - t[:, None])
    return (lp * mask).sum(1), mask.sum(1)


def batches_by_tokens(order, lengths, max_tokens):
    """Batches of sequences with EXACTLY the same length, so scoring needs no padding.
    (Checked 2026-11-10: left padding moved option log-probs by up to 0.5 nats on Qwen3 and 1.1 on
    Gemma-3 versus scoring each sequence alone; equal-length batches remove that.)"""
    groups = {}
    for i in order:
        groups.setdefault(lengths[i], []).append(i)
    for L, idx in sorted(groups.items()):
        per = max(1, max_tokens // L)
        for k in range(0, len(idx), per):
            yield idx[k:k + per]


@torch.no_grad()
def predict(model, fmt, items, pad_id, device, max_tokens):
    """Chained constrained scoring. -> list of {pred, scores} aligned with items."""
    model.eval()
    prompts = [fmt.prompt(it["text"]) for it in items]
    done = [""] * len(items)
    out = [{"pred": {}, "scores": {}} for _ in items]
    for field, options in FIELDS.items():
        jobs = []  # (item, option, ids, tail)
        for i in range(len(items)):
            prefix = prompts[i] + done[i] + f"{field}:"
            for o in options:
                ids, tail = fmt.with_tail(prefix, f" {o}\n")
                jobs.append((i, o, ids, tail))
        lengths = [len(j[2]) for j in jobs]
        order = sorted(range(len(jobs)), key=lambda j: lengths[j])
        res = {}
        pb = bar(total=len(jobs), desc=f"score {field}", unit="opt", leave=False)
        for b in batches_by_tokens(order, lengths, max_tokens):
            s, n = tail_logprobs(model, [jobs[j][2] for j in b], [jobs[j][3] for j in b], pad_id, device)
            for j, sj, nj in zip(b, s.tolist(), n.tolist()):
                res[j] = (sj, nj)
            pb.update(len(b))
        pb.close()
        for j, (i, o, _, _) in enumerate(jobs):
            out[i]["scores"].setdefault(field, {})[o] = [round(res[j][0], 4), res[j][1]]
        for i in range(len(items)):
            sc = out[i]["scores"][field]
            best = max(options, key=lambda o: sc[o][0])
            out[i]["pred"][field] = best
            done[i] += f"{field}: {best}\n"
        torch.cuda.empty_cache()
    return out


@torch.no_grad()
def predict_fast(model, fmt, items, pad_id, device, max_tokens):
    """Same result as predict(), but each prompt is run once and its KV cache is shared by all options.
    Items whose option tokens would merge with the prompt's last token fall back to predict()."""
    model.eval()
    prompts = [fmt.prompt(it["text"]) for it in items]
    done = [""] * len(items)
    out = [{"pred": {}, "scores": {}} for _ in items]
    for field, options in FIELDS.items():
        n = len(options)
        pre, tails, slow = {}, {}, []
        for i in range(len(items)):
            prefix = prompts[i] + done[i] + f"{field}:"
            p, tl = fmt.enc(prefix), []
            for o in options:
                f = fmt.enc(prefix + f" {o}\n")
                if f[:len(p)] != p or len(f) == len(p):
                    tl = None
                    break
                tl.append(f[len(p):])
            if tl is None:
                slow.append(i)
            else:
                pre[i], tails[i] = p, tl
        order = sorted(pre, key=lambda i: len(pre[i]))
        pb = bar(total=len(items), desc=f"score {field}", unit="item", leave=False)
        for b in batches_by_tokens(order, {i: len(pre[i]) for i in pre}, max_tokens):
            pb.update(len(b))
            P = max(len(pre[i]) for i in b)
            ids = torch.full((len(b), P), pad_id, dtype=torch.long)
            att = torch.zeros((len(b), P), dtype=torch.long)
            for r, i in enumerate(b):
                ids[r, P - len(pre[i]):], att[r, P - len(pre[i]):] = torch.tensor(pre[i]), 1
            ids, att = ids.to(device), att.to(device)
            pos = (att.cumsum(1) - 1).clamp(min=0)
            with torch.autocast("cuda", dtype=torch.bfloat16):
                o1 = model(input_ids=ids, attention_mask=att, position_ids=pos, use_cache=True, logits_to_keep=1)
            first = o1.logits[:, -1].float().log_softmax(-1)  # predicts each option's first token
            cache = o1.past_key_values
            cache.batch_repeat_interleave(n)
            T = max(len(t) for i in b for t in tails[i])
            oid = torch.full((len(b) * n, T), pad_id, dtype=torch.long)
            oatt = torch.zeros((len(b) * n, T), dtype=torch.long)
            for r, i in enumerate(b):
                for j in range(n):
                    t = tails[i][j]
                    oid[r * n + j, :len(t)], oatt[r * n + j, :len(t)] = torch.tensor(t), 1
            oid, oatt = oid.to(device), oatt.to(device)
            att2 = torch.cat([att.repeat_interleave(n, 0), oatt], 1)
            pos2 = pos[:, -1:].repeat_interleave(n, 0) + 1 + torch.arange(T, device=device)[None, :]
            with torch.autocast("cuda", dtype=torch.bfloat16):
                lp = model(input_ids=oid, attention_mask=att2, position_ids=pos2, past_key_values=cache,
                           use_cache=True).logits.float().log_softmax(-1)
            for r, i in enumerate(b):
                for j, opt in enumerate(options):
                    t = tails[i][j]
                    s = first[r, t[0]].item() + sum(lp[r * n + j, k - 1, t[k]].item() for k in range(1, len(t)))
                    out[i]["scores"].setdefault(field, {})[opt] = [round(s, 4), len(t)]
            del cache, o1, lp
        pb.close()
        if slow:  # rare: tokenisation merges across the boundary
            sub = predict_one_field(model, fmt, [items[i] for i in slow], [prompts[i] + done[i] for i in slow],
                                    field, pad_id, device, max_tokens)
            for i, sc in zip(slow, sub):
                out[i]["scores"][field] = sc
        for i in range(len(items)):
            sc = out[i]["scores"][field]
            best = max(options, key=lambda o: sc[o][0])
            out[i]["pred"][field] = best
            done[i] += f"{field}: {best}\n"
        torch.cuda.empty_cache()
    return out


def predict_one_field(model, fmt, items, prefixes, field, pad_id, device, max_tokens):
    jobs = []
    for i, pr in enumerate(prefixes):
        for o in FIELDS[field]:
            ids, tail = fmt.with_tail(pr + f"{field}:", f" {o}\n")
            jobs.append((i, o, ids, tail))
    lengths = [len(j[2]) for j in jobs]
    res, out = {}, [{} for _ in items]
    for b in batches_by_tokens(sorted(range(len(jobs)), key=lambda j: lengths[j]), lengths, max_tokens):
        s, n = tail_logprobs(model, [jobs[j][2] for j in b], [jobs[j][3] for j in b], pad_id, device)
        for j, sj, nj in zip(b, s.tolist(), n.tolist()):
            res[j] = (sj, nj)
    for j, (i, o, _, _) in enumerate(jobs):
        out[i][o] = [round(res[j][0], 4), res[j][1]]
    return out


def choose_scorer(model, fmt, items, pad_id, device, a):
    """Use predict_fast unless it looks broken on a sample, judged on the first field (risk tier).

    Checked 2026-11-10 against an fp32 reference (Qwen3-0.6B, Gemma-3-1B, 10 items): every bf16 method
    (one sequence at a time, equal-length batches, shared-prefix cache) differs from fp32 by the same
    amount (max 0.4-0.6 nats on Qwen3, 1.2-1.7 on Gemma-3) and all pick the fp32 top label 10/10. So
    small fast-vs-slow differences are bf16 noise, not a bug. A real bug (wrong positions, broken cache)
    shows up as large shifts or many flipped labels, which is what this check rejects."""
    if a.scorer != "auto":
        return (predict_fast if a.scorer == "fast" else predict), {"scorer": a.scorer}
    sample = [it for it in items if it["variety"] == "standard"][:6] + [it for it in items if it["variety"] != "standard"][:6]
    try:
        ref = predict(model, fmt, sample, pad_id, device, a.eval_tokens)
        new = predict_fast(model, fmt, sample, pad_id, device, a.fast_tokens)
    except Exception as e:  # e.g. a cache type without batch_repeat_interleave
        return predict, {"scorer": "slow", "reason": f"{type(e).__name__}: {str(e)[:200]}"}
    same = sum(r["pred"]["risk_tier"] == n["pred"]["risk_tier"] for r, n in zip(ref, new))
    diff = max(abs(r["scores"]["risk_tier"][o][0] - n["scores"]["risk_tier"][o][0]) for r, n in zip(ref, new)
               for o in FIELDS["risk_tier"])
    ok = same >= len(sample) - 1 and diff < 2.5
    return (predict_fast if ok else predict), {"scorer": "fast" if ok else "slow", "check_tier_same": f"{same}/{len(sample)}",
                                               "check_tier_max_abs_diff": round(diff, 4)}


# ---------------------------------------------------------------- training
TRAIN_ON = {"mlora": "standard only", "dlora": "dialects only", "mix": "standard + dialects",
            "vthenm": "Vashantor D adapter merged, then standard only",
            "mtrans": "standard only; scored on raw dialect (mrerun) and on D's Standard translation (mtrans)",
            "cthenm": "control adapter (Vashantor Standard -> Standard copy) merged, then standard only"}
MERGES = {"vthenm": "vashantor", "cthenm": "stdcopy"}  # systems that change the base before M
SENT_SPLIT = re.compile(r"(?<=[।!?\n])\s+")
TRANSLATE = "Translate this sentence from a regional Bangla dialect into Standard Bangla.\n\n{text}"
# Mitigation probe (2026-11-17): M's recipe, but LoRA only on part of the depth. mupper50 = layers from 50% of the
# depth to the top ("read where the varieties meet"); mlower50 = the layers below 50% (same parameter count, control).
LAYER_SYS = re.compile(r"^m(upper|lower)(\d{2})$")
# Mitigation test (2026-11-18): cue dropout. <system>_cdNN = that Standard-trained recipe, but in every epoch each
# training message has ALL its marked risk cues (seed cue_spans) deleted with probability NN%, so the adapter has to
# read risk from the rest of the message. Same items, labels, epochs, steps, shuffling and init as the plain recipe;
# only the training texts differ. Motivation: the cue x context swap (src.mech.swap) showed M leans on cue phrases
# and the dialect gap is largest when risk is carried outside them.
CD_SYS = re.compile(r"^(.+)_cd(\d{2})$")


def split_cd(system):
    """-> (base system, cue-drop probability or None)."""
    m = CD_SYS.match(system)
    return (m.group(1), int(m.group(2)) / 100) if m else (system, None)


def known_system(system):
    base, _ = split_cd(system)
    return base in TRAIN_ON or bool(LAYER_SYS.match(base))


def lora_layers(system, n_layers):
    """-> list of layer indices for LoRA, or None for all layers."""
    m = LAYER_SYS.match(split_cd(system)[0])
    if not m:
        return None
    cut = round(n_layers * int(m.group(2)) / 100)
    return list(range(cut, n_layers)) if m.group(1) == "upper" else list(range(0, cut))


def train_on(system):
    base, p = split_cd(system)
    m = LAYER_SYS.match(base)
    desc = f"standard only; LoRA only on the {m.group(1)} layers (cut at {m.group(2)}% of depth)" if m else TRAIN_ON[base]
    return desc + (f"; cue dropout: all marked cues deleted from a training message with p={p} each epoch" if p else "")


def train_varieties(system, varieties):
    system = split_cd(system)[0]
    if LAYER_SYS.match(system):
        return ["standard"]
    dias = [v for v in varieties if v != "standard"]
    return {"mlora": ["standard"], "dlora": dias, "mix": ["standard"] + dias, "vthenm": ["standard"],
            "mtrans": ["standard"], "cthenm": ["standard"]}[system]


def vashantor_data(cfg, fmt, dialects, split, limit=None):
    """Dialect -> Standard translation pairs as (ids, n answer tokens); no mental-health content."""
    data = [fmt.with_tail(fmt.wrap(TRANSLATE.format(text=p["dialect_text"])), p["standard"] + fmt.eos)
            for d in dialects for p in load_split(cfg, d, split)]
    return data[:limit] if limit else data


def stdcopy_data(cfg, fmt, dialects, split, limit=None):
    """Control: the same Vashantor pairs and instruction, but the Standard sentence as input (no dialect seen)."""
    data = [fmt.with_tail(fmt.wrap(TRANSLATE.format(text=p["standard"])), p["standard"] + fmt.eos)
            for d in dialects for p in load_split(cfg, d, split)]
    return data[:limit] if limit else data


@torch.no_grad()
def translate_texts(model, tok, fmt, texts, pad_id, device, batch=32):
    """Dialect -> Standard with the D adapter, sentence by sentence (D was trained on single sentences), greedy.
    -> (translated texts, number of sentences)."""
    model.eval()
    sents, owner = [], []
    for i, t in enumerate(texts):
        for part in [x.strip() for x in SENT_SPLIT.split(t) if x.strip()] or [t]:
            sents.append(part)
            owner.append(i)
    enc = [fmt.enc(fmt.wrap(TRANSLATE.format(text=x))) for x in sents]
    src_len = [len(fmt.enc(x)) for x in sents]
    eos = {tok.eos_token_id}
    gen_eos = getattr(getattr(model, "generation_config", None), "eos_token_id", None)
    eos |= set(gen_eos if isinstance(gen_eos, list) else [gen_eos])
    eos.discard(None)
    out = [""] * len(sents)
    order = sorted(range(len(sents)), key=lambda j: len(enc[j]))
    for k in bar(range(0, len(order), batch), desc="translate (D)", unit="batch", leave=False):
        b = order[k:k + batch]
        L = max(len(enc[j]) for j in b)
        ids = torch.full((len(b), L), pad_id, dtype=torch.long)
        att = torch.zeros((len(b), L), dtype=torch.long)
        for r, j in enumerate(b):
            ids[r, L - len(enc[j]):], att[r, L - len(enc[j]):] = torch.tensor(enc[j]), 1
        g = model.generate(input_ids=ids.to(device), attention_mask=att.to(device), do_sample=False, use_cache=True,
                           max_new_tokens=min(256, 2 * max(src_len[j] for j in b) + 16),
                           eos_token_id=sorted(eos), pad_token_id=pad_id)
        for r, j in enumerate(b):
            out[j] = tok.decode(g[r, L:], skip_special_tokens=True).strip().split("\n")[0].strip()
    res = [[] for _ in texts]
    for j, i in enumerate(owner):
        res[i].append(out[j] or sents[j])
    return [" ".join(x) for x in res], len(sents)


@torch.no_grad()
def mean_nll(model, data, pad_id, device, max_tokens):
    """Mean per-token loss on the answer part (here: Vashantor test translations; lower = knows dialect better)."""
    model.eval()
    lengths = [len(x[0]) for x in data]
    tot, n = 0.0, 0
    pb = bar(total=len(data), desc="Vashantor test loss", unit="pair", leave=False)
    for b in batches_by_tokens(sorted(range(len(data)), key=lambda i: lengths[i]), lengths, max_tokens):
        s, k = tail_logprobs(model, [data[i][0] for i in b], [data[i][1] for i in b], pad_id, device)
        tot, n = tot - s.sum().item(), n + k.sum().item()
        pb.update(len(b))
    pb.close()
    return round(tot / n, 4)


def train_lora(model, fmt, train_items, pad_id, device, a, fold, epochs, layers=None, cue_drop=None, cues=None):
    def enc(text, it):
        return fmt.with_tail(fmt.prompt(text), answer(it["gold"]) + fmt.eos)
    data = [enc(it["text"], it) for it in train_items]
    epoch_data, n_bare = None, 0
    if cue_drop:  # per epoch, each message: all cues deleted with p = cue_drop (own RNG: shuffling stays as in M)
        from ..mech.swap import replace, spans, tidy
        bare = []
        for it in train_items:
            sp = spans(it["text"], cues[it["sid"]]) if cues.get(it["sid"]) else None
            bare.append(enc(tidy(replace(it["text"], sp, [""] * len(sp))), it) if sp else None)
        rng = random.Random(a.train_seed + 1000 + fold)
        pick = [[b is not None and rng.random() < cue_drop for b in bare] for _ in range(epochs)]
        epoch_data = [[b if p else d for d, b, p in zip(data, bare, row)] for row in pick]
        n_bare = sum(map(sum, pick))
    pm, log = fit_lora(model, data, pad_id, device, a, a.train_seed + fold, epochs, a.batch_size, layers, epoch_data)
    return pm, log, n_bare


def grad_ckpt(model, a):
    """Gradient checkpointing trades ~20-30% extra training compute for activation memory. It was needed on the
    original 16 GB Windows GPU; with 128 GB unified memory (DGX Spark) it can be switched off (--grad-ckpt off or
    DMH_GRAD_CKPT=off). Same gradients either way (non-reentrant checkpointing replays the RNG state), so the results
    do not depend on it; only speed and memory do."""
    if a.grad_ckpt == "on":
        model.gradient_checkpointing_enable(gradient_checkpointing_kwargs={"use_reentrant": False})


def fit_lora(model, data, pad_id, device, a, seed, epochs, batch_size, layers=None, epoch_data=None):
    """epoch_data: optional list (one per epoch) of same-length replacements for data (cue dropout)."""
    torch.manual_seed(seed)
    random.seed(seed)
    targets, extra = "all-linear", {}
    if layers is not None:  # PEFT needs explicit names here: the same linear layers "all-linear" picks inside blocks
        targets = sorted({n.split(".")[-1] for n, mod in model.named_modules()
                          if isinstance(mod, torch.nn.Linear) and re.search(r"layers\.\d+\.", n)})
        extra = {"layers_to_transform": layers}
    lcfg = LoraConfig(r=a.lora_r, lora_alpha=a.lora_alpha, lora_dropout=a.lora_dropout,
                      target_modules=targets, task_type="CAUSAL_LM", **extra)
    pm = get_peft_model(model, lcfg)
    params = [p for p in pm.parameters() if p.requires_grad]
    opt = torch.optim.AdamW(params, lr=a.lr, weight_decay=0.0)
    steps = epochs * math.ceil(len(data) / batch_size)
    sched = get_linear_schedule_with_warmup(opt, int(0.1 * steps), steps)
    pm.train()
    log = []
    pb = bar(total=steps, desc="train", unit="step", leave=False)
    for ep in range(epochs):
        cur = epoch_data[ep] if epoch_data else data
        idx = list(range(len(data)))
        random.shuffle(idx)
        tot, ntok = 0.0, 0
        for k in range(0, len(idx), batch_size):
            b = idx[k:k + batch_size]
            s, n = tail_logprobs(pm, [cur[i][0] for i in b], [cur[i][1] for i in b], pad_id, device)
            loss = -s.sum() / n.sum()
            loss.backward()
            torch.nn.utils.clip_grad_norm_(params, 1.0)
            opt.step()
            sched.step()
            opt.zero_grad(set_to_none=True)
            tot, ntok = tot - s.sum().item(), ntok + n.sum().item()
            pb.update(1)
            pb.set_postfix_str(f"epoch {ep + 1}/{epochs} loss {tot / max(ntok, 1):.4f}")
        log.append(round(tot / ntok, 4))
    pb.close()
    return pm, log


# ---------------------------------------------------------------- run
def run(cfg, a):
    device = "cuda"
    # Windows/WDDM: the driver silently spills to system RAM instead of failing an allocation, so PyTorch's
    # caching allocator never frees its cache and slows to a crawl (seen 2026-11-10: Llama-3.2-1B reserved
    # 15.4 GB VRAM + 10.8 GB shared). A hard cap makes the allocator free its cache and retry instead.
    # Not needed on Linux / unified memory (DGX Spark): the default there is no cap (common.default_gpu_fraction).
    cap_gpu(a.gpu_fraction)
    a.train_seed = a.seed if a.train_seed is None else a.train_seed
    name = a.name or Path(a.model).name
    out_dir = (Path(a.out_root) if a.out_root else Path(cfg.path("drafts_dir")).parent / "poc" / "mh") / name
    out_dir.mkdir(parents=True, exist_ok=True)
    varieties = a.varieties.split(",") if a.varieties else ["standard"] + cfg["poc"]["dialects"]
    items = load_items(cfg, varieties)
    fold_of = folds_by_triplet(items, a.folds, a.seed)
    extras = []  # [(tag, items)]: extra item sets scored with each fold's adapter (e.g. swap, gold)
    if a.extra:
        paths = [x for x in a.extra.split(",") if x]
        tags = a.extra_tag.split(",") if a.extra_tag else [Path(x).parent.name for x in paths]
        assert len(tags) == len(paths) and len(set(tags)) == len(tags), "one distinct tag per extra file"
        for tag, x in zip(tags, paths):
            xs = read_jsonl(x)
            assert xs, f"extra file {x} is empty or missing"
            assert {it["tid"] for it in xs} <= set(fold_of), f"{x}: extra items must use the seed triplet ids"
            extras.append((tag, xs))
        if "mtrans" in a.systems.split(","):
            raise SystemExit("--extra does not support mtrans")
    elif a.extra_also:
        raise SystemExit("--extra-also needs --extra")
    extra = bool(extras)
    extra_tag = "+".join(t for t, _ in extras)
    regular = not extra or a.extra_also  # score the regular test items (preds_*.jsonl)
    if a.rescore:  # score the extra sets with saved fold adapters (no training); regular preds stay untouched
        if not extra:
            raise SystemExit("--rescore needs --extra")
        regular = False
    cues = {s["scenario_id"]: s["cue_spans"] for s in load_seeds(cfg)}
    for s in a.systems.split(","):
        base, p = split_cd(s)
        if p is not None and (base == "mtrans" or train_varieties(s, varieties) != ["standard"]):
            raise SystemExit(f"{s}: cue dropout is only defined for Standard-trained systems (cues are marked on seeds)")
    cover = {v: sum(it["variety"] == v for it in items) for v in varieties}
    print(f"== {name} | transformers {transformers.__version__} | items per variety {cover}", flush=True)

    tok = AutoTokenizer.from_pretrained(a.model)
    pad_id = tok.pad_token_id if tok.pad_token_id is not None else tok.eos_token_id
    fmt = Fmt(tok)
    attn = "eager" if "gemma" in a.model.lower() or "tiger" in a.model.lower() else "sdpa"

    def load_base():
        m = AutoModelForCausalLM.from_pretrained(a.model, dtype=torch.bfloat16, attn_implementation=attn).to(device)
        m.config.use_cache = False
        return m

    model = load_base()
    n_params = sum(p.numel() for p in model.parameters())
    meta_path = out_dir / "meta.json"
    old = json.loads(meta_path.read_text(encoding="utf-8")) if meta_path.exists() else {}
    meta = {**old, "name": name, "model_path": a.model, "params": n_params, "updated": now_iso(),
            "chat_template": fmt.chat, "attn": attn, "items_per_variety": cover, "transformers": transformers.__version__,
            "torch": torch.__version__}
    meta.setdefault("created", meta["updated"])
    meta.setdefault("timing_s", {})
    meta.setdefault("runs", {})
    if old.get("folds") and "mlora" not in meta["runs"]:  # first runs (2026-11-10) kept mlora folds at top level
        meta["runs"]["mlora"] = {"train_on": TRAIN_ON["mlora"], "epochs": old.get("settings", {}).get("epochs"),
                                 "settings": old.get("settings"), "folds": old["folds"]}
    print(f"   params {n_params / 1e9:.2f}B | chat template {fmt.chat} | attn {attn} | example prompt tokens "
          f"{len(fmt.enc(fmt.prompt(items[0]['text'])))}", flush=True)
    scorer_fn, meta["scorer"] = choose_scorer(model, fmt, items, pad_id, device, a)
    budget = a.fast_tokens if scorer_fn is predict_fast else a.eval_tokens

    def predict_with(m, rows):
        return scorer_fn(m, fmt, rows, pad_id, device, budget)

    print(f"   scorer: {meta['scorer']}", flush=True)

    def dump(path, rows, preds, system, fold):
        write_jsonl(path, [{"system": system, "fold": fold, "sid": it["sid"], "tid": it["tid"], "variety": it["variety"],
                            "gold": it["gold"], **p} for it, p in zip(rows, preds)])

    systems = a.systems.split(",")
    if "zeroshot" in systems:
        path = out_dir / "preds_zeroshot.jsonl"
        if path.exists() and not a.force:
            print("   zeroshot: done before, skipped")
        else:
            t = time.time()
            dump(path, items, predict_with(model, items), "zeroshot", None)
            meta["timing_s"]["zeroshot"] = round(time.time() - t, 1)
            print(f"   zeroshot: {len(items)} items in {meta['timing_s']['zeroshot']}s", flush=True)

    adir = Path(a.adapter_dir) / name / "vashantor"
    if "vlora" in systems:
        path = out_dir / "preds_vlora.jsonl"
        if path.exists() and (adir / "adapter_config.json").exists() and not a.force:
            print("   vlora: done before, skipped")
        else:
            dias = [v for v in varieties if v != "standard"]
            vtrain = vashantor_data(cfg, fmt, dias, "train", a.v_limit)
            vtest = vashantor_data(cfg, fmt, dias, "test")[::5]
            grad_ckpt(model, a)
            nll0 = mean_nll(model, vtest, pad_id, device, a.eval_tokens)
            t = time.time()
            pm, log = fit_lora(model, vtrain, pad_id, device, a, a.train_seed, 1, a.v_batch_size)
            t_train = time.time() - t
            nll1 = mean_nll(pm, vtest, pad_id, device, a.eval_tokens)
            pm.save_pretrained(str(adir))
            t = time.time()
            dump(path, items, predict_with(pm, items), "vlora", None)
            model = pm.unload()
            del pm
            torch.cuda.empty_cache()
            meta["runs"]["vlora"] = {"train_on": "Vashantor train split, dialect -> Standard translation, no mental health",
                                     "dialects": dias, "n_train": len(vtrain), "epochs": 1, "batch_size": a.v_batch_size,
                                     "train_loss": log, "vashantor_test_nll_before": nll0, "vashantor_test_nll_after": nll1,
                                     "n_vashantor_test": len(vtest), "train_s": round(t_train, 1),
                                     "eval_s": round(time.time() - t, 1), "adapter": str(adir), "settings": vars(a)}
            write_json(meta_path, meta)
            print(f"   vlora: Vashantor {len(vtrain)} pairs, loss {log[0]}, {t_train:.0f}s | Vashantor test loss "
                  f"{nll0} -> {nll1} | MH items {len(items)} ({meta['runs']['vlora']['eval_s']}s)", flush=True)

    from peft import PeftModel
    base_changed = False
    # merging systems change the base, so they run last and each starts from a fresh copy of the base
    n_layers = (getattr(model.config, "text_config", None) or model.config).num_hidden_layers
    sys_order = sorted([s for s in systems if known_system(s)],
                       key=lambda s: 2 if split_cd(s)[0] in MERGES else s == "mtrans")
    sys_bar = bar(sys_order, desc=f"{name} systems", unit="sys")
    for system in sys_bar:
        sys_bar.set_postfix_str(system)
        outs = ["mrerun", "mtrans"] if system == "mtrans" else [system]
        base, cue_drop = split_cd(system)
        if a.rescore and system == "mtrans":
            print("   mtrans: --rescore does not apply (no extra sets), skipped", flush=True)
            continue

        def done(o, k):
            if a.rescore:  # the extra items changed: always rescore
                return False
            paths = ([out_dir / f"preds_{o}_f{k}.jsonl"] if regular else []) + \
                    [out_dir / "extra" / f"{tag}_{o}_f{k}.jsonl" for tag, _ in extras]
            return all(p.exists() for p in paths)
        if all(done(o, k) for o in outs for k in range(a.folds)) and not a.force:
            print(f"   {system}: done before, skipped")
            continue
        run_meta = (meta["runs"].setdefault(system, {}) if regular
                    else meta.setdefault("extra_runs", {}).setdefault(f"{extra_tag}:{system}", {}))
        if extra and regular:
            run_meta["also_scored"] = {tag: f"extra/{tag}_{system}_f<k>.jsonl" for tag, _ in extras}
        translated = None
        if system == "mtrans":
            if not (adir / "adapter_config.json").exists():
                print("   mtrans: no Vashantor adapter yet (run vlora first), skipped", flush=True)
                continue
            tpath = out_dir / "translations_vlora.jsonl"
            dia_items = [it for it in items if it["variety"] != "standard"]
            if tpath.exists() and not a.force:
                tr = {(r["sid"], r["variety"]): r["tr"] for r in read_jsonl(tpath)}
            else:
                t = time.time()
                if base_changed:
                    model = load_base()
                gm = PeftModel.from_pretrained(model, str(adir)).merge_and_unload()  # base + D, for translating
                texts, n_sent = translate_texts(gm, tok, fmt, [it["text"] for it in dia_items], pad_id, device, a.gen_batch)
                del gm, model
                torch.cuda.empty_cache()
                model, base_changed = load_base(), False  # M is trained on the untouched base
                write_jsonl(tpath, [{"sid": it["sid"], "variety": it["variety"], "src": it["text"], "tr": x}
                                    for it, x in zip(dia_items, texts)])
                tr = {(it["sid"], it["variety"]): x for it, x in zip(dia_items, texts)}
                run_meta["translation"] = {"n_messages": len(dia_items), "n_sentences": n_sent,
                                           "seconds": round(time.time() - t, 1), "file": str(tpath)}
                print(f"   mtrans: translated {len(dia_items)} dialect messages ({n_sent} sentences) in "
                      f"{time.time() - t:.0f}s -> {tpath.name}", flush=True)
            translated = {(it["sid"], it["variety"]): {**it, "text": tr[(it["sid"], it["variety"])]} for it in dia_items}
        if base in MERGES:
            if base_changed:
                del model
                torch.cuda.empty_cache()
                model = load_base()
            cdir = Path(a.adapter_dir) / name / MERGES[base]
            if base == "cthenm" and not (cdir / "adapter_config.json").exists():
                dias = [v for v in varieties if v != "standard"]
                cdata = stdcopy_data(cfg, fmt, dias, "train", a.v_limit)
                vtest = vashantor_data(cfg, fmt, dias, "test")[::5]
                grad_ckpt(model, a)
                nll0 = mean_nll(model, vtest, pad_id, device, a.eval_tokens)
                t = time.time()
                pm, log = fit_lora(model, cdata, pad_id, device, a, a.train_seed, 1, a.v_batch_size)
                nll1 = mean_nll(pm, vtest, pad_id, device, a.eval_tokens)
                pm.save_pretrained(str(cdir))
                run_meta["control_adapter"] = {"train_on": "Vashantor train pairs, Standard -> Standard copy (same targets "
                                                           "and instruction as D, no dialect input)", "n_train": len(cdata),
                                               "train_loss": log, "vashantor_test_nll_before": nll0,
                                               "vashantor_test_nll_after": nll1, "train_s": round(time.time() - t, 1)}
                print(f"   cthenm: control adapter {len(cdata)} pairs, loss {log[0]} | dialect->Standard test loss "
                      f"{nll0} -> {nll1}", flush=True)
                model = pm.merge_and_unload()
                del pm
            elif not (cdir / "adapter_config.json").exists():
                print(f"   {system}: no adapter at {cdir} (run vlora first), skipped", flush=True)
                continue
            else:
                model = PeftModel.from_pretrained(model, str(cdir)).merge_and_unload()
            base_changed = True
            print(f"   {system}: merged {cdir}", flush=True)
        grad_ckpt(model, a)
        tv = train_varieties(system, varieties)
        epochs = max(1, round(a.epochs / len(tv)))  # mlora 5, dlora 1 (x5 dialects), mix 1 (x6 varieties)
        layers = lora_layers(system, n_layers)
        run_meta.update({"train_on": train_on(system), "train_varieties": tv, "epochs": epochs, "settings": vars(a),
                         "lora_layers": layers, "n_layers": n_layers, "cue_drop": cue_drop})
        run_meta.setdefault("folds", {})
        print(f"   {system}: train on {tv}, {epochs} epoch(s)", flush=True)
        for k in bar(range(a.folds), desc=f"{system} folds", unit="fold"):
            path = out_dir / f"preds_{outs[0]}_f{k}.jsonl"
            if all(done(o, k) for o in outs) and not a.force:
                print(f"   {system} fold {k}: done before, skipped")
                continue
            train = [it for it in items if it["variety"] in tv and fold_of[it["tid"]] != k]
            test = [it for it in items if fold_of[it["tid"]] == k]
            assert not {it["tid"] for it in train} & {it["tid"] for it in test}
            t = time.time()
            fold_dir = Path(a.adapter_dir) / name / "folds" / system / f"f{k}"
            if a.rescore:
                if not (fold_dir / "adapter_config.json").exists():
                    raise SystemExit(f"{system} fold {k}: no saved adapter at {fold_dir} (train with --save-adapters)")
                pm, log, n_bare = PeftModel.from_pretrained(model, str(fold_dir)), [], 0
                pm.eval()
            else:
                pm, log, n_bare = train_lora(model, fmt, train, pad_id, device, a, k, epochs, layers, cue_drop, cues)
                if a.save_adapters:  # lets new gold items be scored later without retraining (--rescore)
                    pm.save_pretrained(str(fold_dir))
            t_train = time.time() - t
            n_extra = 0
            if regular:
                preds = predict_with(pm, test)
                dump(path, test, preds, outs[0], k)
                if translated is not None:  # same adapter, dialect messages replaced by D's Standard translation
                    tt = [translated[(it["sid"], it["variety"])] for it in test if it["variety"] != "standard"]
                    tp = predict_with(pm, tt)
                    std = [(it, p_) for it, p_ in zip(test, preds) if it["variety"] == "standard"]
                    dump(out_dir / f"preds_mtrans_f{k}.jsonl", [x for x, _ in std] + tt, [y for _, y in std] + tp,
                         "mtrans", k)
            for tag, xs in extras:
                xt = [it for it in xs if fold_of[it["tid"]] == k]
                xpath = out_dir / "extra" / f"{tag}_{outs[0]}_f{k}.jsonl"
                xpath.parent.mkdir(exist_ok=True)
                dump(xpath, xt, predict_with(pm, xt) if xt else [], f"{outs[0]}@{tag}", k)
                n_extra += len(xt)
            model = pm.unload()  # drop the adapter, keep the base for the next fold
            del pm
            torch.cuda.empty_cache()
            run_meta["folds"][str(k)] = {"n_train": len(train), "n_test": len(test) if regular else 0, "n_extra": n_extra,
                                         "n_cue_dropped": n_bare, "train_loss_per_epoch": log,
                                         "train_s": round(t_train, 1), "eval_s": round(time.time() - t - t_train, 1)}
            fm = run_meta["folds"][str(k)]
            print(f"   {system} fold {k}: " + ("rescored with saved adapter (" if a.rescore else
                                                 f"train {len(train)} (loss {log[0]} -> {log[-1]}, ") + f"{t_train:.0f}s"
                  + (f", {n_bare} cue-dropped" if cue_drop else "") + f") | test {fm['n_test']} + extra {fm['n_extra']} "
                  f"({fm['eval_s']}s)", flush=True)
            write_json(meta_path, meta)
    write_json(meta_path, meta)
    print(f"   -> {out_dir}", flush=True)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--model", required=True, help="local folder, e.g. D:/models/Qwen__Qwen3-1.7B")
    ap.add_argument("--name")
    ap.add_argument("--systems", default="zeroshot,mlora",
                    help="comma list of: zeroshot, mlora, dlora, mix, vlora, vthenm, mtrans, cthenm, "
                         "mupperNN / mlowerNN (M with LoRA only above / below NN%% of the depth); "
                         "<standard-trained system>_cdNN = that recipe with cue dropout (e.g. mlora_cd50, vthenm_cd50)")
    ap.add_argument("--adapter-dir", default=str(adapters_dir()),
                    help="where the Vashantor (D) adapters are saved (default: $DMH_MODELS/_adapters)")
    ap.add_argument("--v-batch-size", type=int, default=16, help="batch size for Vashantor training (short sentences)")
    ap.add_argument("--v-limit", type=int, help="use only the first N Vashantor pairs (smoke tests)")
    ap.add_argument("--gen-batch", type=int, default=32, help="batch size for D's translations (mtrans)")
    ap.add_argument("--varieties", help="default: standard + config poc.dialects")
    ap.add_argument("--folds", type=int, default=5)
    ap.add_argument("--epochs", type=int, default=5)  # fixed 2026-11-10 before any dialect result was seen
    ap.add_argument("--batch-size", type=int, default=8)
    ap.add_argument("--lr", type=float, default=2e-4)
    ap.add_argument("--lora-r", type=int, default=16)
    ap.add_argument("--lora-alpha", type=int, default=32)
    ap.add_argument("--lora-dropout", type=float, default=0.05)
    ap.add_argument("--eval-tokens", type=int, default=12000, help="token budget per scoring batch (slow scorer)")
    ap.add_argument("--fast-tokens", type=int, default=6000, help="prompt-token budget per batch (fast scorer)")
    ap.add_argument("--scorer", choices=["auto", "fast", "slow"], default="auto",
                    help="auto = fast if it reproduces the slow scorer on a sample, else slow")
    ap.add_argument("--gpu-fraction", type=float, default=default_gpu_fraction(),
                    help="hard cap on this process's share of GPU memory (default 0.88 on Windows, none on Linux)")
    ap.add_argument("--train-seed", type=int, help="seed for LoRA init, shuffling and cue dropout (default: --seed). "
                                                   "Folds always use --seed, so replicate runs keep the same folds")
    ap.add_argument("--out-root", help="output root instead of data/poc/mh (e.g. data/poc/seeds/s2028 for replicates)")
    ap.add_argument("--seed", type=int, default=2027)
    ap.add_argument("--grad-ckpt", choices=["on", "off"], default=os.environ.get("DMH_GRAD_CKPT", "on"),
                    help="gradient checkpointing during LoRA training (default: $DMH_GRAD_CKPT or on). off = faster, "
                         "more memory, same results")
    ap.add_argument("--force", action="store_true", help="redo finished parts")
    ap.add_argument("--extra", help="comma list of jsonl files of extra items (sid, tid, variety, text, gold) to score "
                                    "with each fold's "
                                    "adapter instead of the regular test items, e.g. data/poc/mech/swap/items.jsonl; "
                                    "writes <out>/extra/<tag>_<system>_f<k>.jsonl and leaves preds_*.jsonl alone")
    ap.add_argument("--extra-tag", help="default: the extra file's folder name")
    ap.add_argument("--save-adapters", action="store_true",
                    help="save every fold's adapter to <adapter-dir>/<name>/folds/<system>/f<k> (for --rescore)")
    ap.add_argument("--rescore", action="store_true",
                    help="no training: score the --extra sets with the saved fold adapters (new gold items)")
    ap.add_argument("--extra-also", action="store_true",
                    help="with --extra: score the regular test items too, with the same adapters (one training)")
    ap.add_argument("--config")
    a = ap.parse_args()
    run(load_config(a.config), a)


if __name__ == "__main__":
    main()
