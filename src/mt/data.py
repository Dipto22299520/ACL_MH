"""Vashantor loader: one dialect, one split, one direction."""
import csv
import glob
from pathlib import Path

from ..common import sha256_file, sha256_text

SPLITS = {"train": "Train", "val": "Validation", "test": "Test"}
DIRECTIONS = ("std2dia", "dia2std")


def split_file(cfg, dialect, split):
    region = cfg["vashantor"]["regions"][dialect]
    folder = SPLITS[split]
    # Mendeley file names are irregular (e.g. "Barishal  Validation Translation.csv")
    hits = glob.glob(str(cfg.root / cfg["vashantor"]["dir"] / folder / f"{region}*{folder}*Translation.csv"))
    if len(hits) != 1:
        raise FileNotFoundError(f"expected one {folder} file for {region}, found {hits}")
    return Path(hits[0])


def load_split(cfg, dialect, split):
    """-> list of {idx, pair_id, standard, dialect_text}. Rows are kept in file order."""
    path = split_file(cfg, dialect, split)
    with open(path, encoding="utf-8-sig", newline="") as f:
        reader = csv.reader(f)
        header = [h.strip() for h in next(reader)]
        i_std, i_dia = header.index("bangla_speech"), header.index(f"{dialect}_bangla_speech")
        rows = []
        for n, r in enumerate(reader):
            std, dia = " ".join(r[i_std].split()), " ".join(r[i_dia].split())
            if std and dia:
                rows.append({"idx": n, "pair_id": f"{dialect[:4]}_{split}_{n:04d}_{sha256_text(std + '|' + dia)[:8]}",
                             "standard": std, "dialect_text": dia})
    return rows


def sides(direction):
    """-> (source key, target key)"""
    return ("standard", "dialect_text") if direction == "std2dia" else ("dialect_text", "standard")


def file_hashes(cfg, dialect):
    return {s: sha256_file(split_file(cfg, dialect, s))[:16] for s in SPLITS}
