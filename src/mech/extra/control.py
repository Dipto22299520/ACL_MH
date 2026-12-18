"""Control: is the shared dialect offset a DIALECT direction or a generic 'unusual text' direction?
Offsets of perturbed Standard text (no dialect): character noise, shuffled word order. Compared with the dialect offsets
(standardised space) and used as a shift for the Standard-trained probe.
Run from repo root:  python -m src.mech.extra.control $DMH_MODELS/Qwen__Qwen3-1.7B
"""
import json
import random
import sys
from itertools import combinations
from pathlib import Path

sys.path.insert(0, str(Path.cwd()))
from src.mech import probe as P  # noqa: E402  (sets up .pylibs)
import torch  # noqa: E402
from transformers import AutoModelForCausalLM, AutoTokenizer  # noqa: E402

from src.common import cap_gpu, default_gpu_fraction, feats_dir, load_config  # noqa: E402
from src.mt.data import load_split  # noqa: E402
from src.poc.mh_cls import FIELDS, Fmt, folds_by_triplet, load_items  # noqa: E402

RISK = FIELDS["risk_tier"]
model_path = sys.argv[1]
name = Path(model_path).name.split("__")[-1]
kind = "pmean"
cfg = load_config(None)
dialects = cfg["poc"]["dialects"]
rng = random.Random(2027)


def char_noise(t, p=0.1):
    chars = [c for c in t]
    out = []
    for c in chars:
        r = rng.random()
        if c == " " or r > p:
            out.append(c)
        elif r < p / 2:
            continue  # delete
        else:
            out.append(c + rng.choice(chars))  # insert a character from the same sentence
    return "".join(out)


def shuffle_words(t):
    w = t.split()
    rng.shuffle(w)
    return " ".join(w)


std = [p["standard"] for p in load_split(cfg, "chittagong", "test")]
perturbed = {"char noise 10%": [char_noise(t) for t in std], "shuffled words": [shuffle_words(t) for t in std]}

tok = AutoTokenizer.from_pretrained(model_path)
fmt = Fmt(tok)
pad = tok.pad_token_id if tok.pad_token_id is not None else tok.eos_token_id
attn = "eager" if "gemma" in model_path.lower() else "sdpa"
cap_gpu(default_gpu_fraction())
model = AutoModelForCausalLM.from_pretrained(model_path, dtype=torch.bfloat16, attn_implementation=attn).to("cuda").eval()
body = model.get_decoder()
base = P.all_kinds(body, tok, fmt, std, pad, "cuda", 8000, [kind])[kind]
ctrl = {k: base.mean(1) - P.all_kinds(body, tok, fmt, v, pad, "cuda", 8000, [kind])[kind].mean(1)
        for k, v in perturbed.items()}
del model, body
torch.cuda.empty_cache()

items = load_items(cfg, ["standard"] + dialects)
fold_of = folds_by_triplet(items, 5, 2027)
var = [it["variety"] for it in items]
tid = [it["tid"] for it in items]
y = torch.tensor([RISK.index(it["gold"]["risk_tier"]) for it in items])
idx = {v: [i for i in range(len(items)) if var[i] == v] for v in ["standard"] + dialects}
layer = json.loads((Path("data/poc/mech") / name / "probe.json").read_text(encoding="utf-8"))["states"]["base"][kind]["layer_pick"]
cache = torch.load(feats_dir() / name / "base.pt")
X = cache["feats"][kind][layer].double()
voff = {d: cache["vash_off"][kind][d][layer].double() for d in dialects}
sd = X[idx["standard"]].std(0)
sd = sd + 1e-3 * sd.median()
cos = torch.nn.functional.cosine_similarity
dmean = sum(voff.values()) / 5
pc = [cos(voff[a] / sd, voff[b] / sd, dim=0).item() for a, b in combinations(dialects, 2)]
print(f"{name} L{layer} (standardised space). dialect offsets pairwise cos mean {sum(pc) / len(pc):.2f}; "
      f"|dialect mean offset| {(dmean / sd).norm():.1f}")
shifts = {"none": {d: 0 * dmean for d in dialects}, "dialect mean (5)": {d: dmean for d in dialects}}
for k, v in ctrl.items():
    c = v[layer].double()
    print(f"  {k:<16} |offset| {(c / sd).norm():.1f}  cos with dialect mean {cos(c / sd, dmean / sd, dim=0):.2f}  "
          + "per dialect " + " ".join(f"{cos(c / sd, voff[d] / sd, dim=0):.2f}" for d in dialects))
    shifts[k + " (same norm as dialect)"] = {d: c * ((dmean / sd).norm() / (c / sd).norm()) for d in dialects}
res = {s: {} for s in shifts}
for k in range(5):
    tr = [i for i in idx["standard"] if fold_of[tid[i]] != k]
    r = P.Ridge(X[tr].float(), y[tr], [tid[i] for i in tr])
    for s, off in shifts.items():
        for d in dialects:
            te = [i for i in idx[d] if fold_of[tid[i]] == k]
            for i, sc in zip(te, r.scores((X[te] + off[d]).float())):
                res[s][i] = sc
for s in shifts:
    m = P.evaluate(items, res[s])
    print(f"  shift {s:<40} dia F1 {sum(m[d]['f1'] for d in dialects) / 5:5.1f}  "
          f"high-risk recall {sum(m[d]['rec'] for d in dialects) / 5:5.1f}")
