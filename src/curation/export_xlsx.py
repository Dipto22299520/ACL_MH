"""Export Gemini dialect drafts to Excel workbooks for native-speaker correction (round 1).

One workbook per dialect (what each editor receives) plus one overview workbook with all five.
Round 1 is blind to the risk words: no cue spans and no risk labels are shown, and rows are
shuffled so the three risk versions of a situation are not next to each other. Risk words are
marked in a separate round 2 file made from the returned corrections.

    python -m src.curation.export_xlsx
"""
from __future__ import annotations

import json
import math
import random
from pathlib import Path

from openpyxl import Workbook
from openpyxl.styles import Alignment, Border, Font, PatternFill, Side
from openpyxl.utils import get_column_letter
from openpyxl.worksheet.datavalidation import DataValidation

ROOT = Path(__file__).resolve().parents[2]
SEEDS = ROOT / "data/seeds/seeds.jsonl"
DRAFTS = ROOT / "data/drafts/poc/v1/drafts.jsonl"
OUT = ROOT / "data/curation/round1"
SHUFFLE_SEED = 2027

DIALECTS = {  # file code -> (name, region, short id)
    "chittagong": ("Chittagonian", "Chittagong", "CTG"),
    "noakhali": ("Noakhailla", "Noakhali", "NOA"),
    "sylhet": ("Sylheti", "Sylhet", "SYL"),
    "barishal": ("Barishali", "Barishal", "BAR"),
    "mymensingh": ("Mymensinghia", "Mymensingh", "MYM"),
}

SOUNDS_LIKE = ["This dialect", "Mixed with Standard", "Mostly Standard", "Another dialect"]
MEANING = ["Same", "Small change", "Big change"]
RISK = ["Same", "Softer", "Stronger"]
PROBLEMS = [
    "None", "Standard words left in", "Wrong dialect words", "Wrong verb endings or grammar",
    "Wrong pronouns", "Spelling", "Meaning changed", "Risk softened or strengthened",
    "Unnatural or awkward", "Other (see comments)",
]

# Edit-sheet columns: (header, width, kind) ; kind: ref | input | auto | hidden
COLUMNS = [
    ("Item ID", 10, "ref"),
    ("Standard Bangla (original)", 42, "ref"),
    ("English meaning", 36, "ref"),
    ("Gemini draft (do not edit)", 42, "ref"),
    ("Your corrected version", 42, "input"),
    ("Draft quality (1-5)", 13, "input"),
    ("Draft sounds like", 17, "input"),
    ("Draft meaning vs Standard", 15, "input"),
    ("Draft risk level vs Standard", 15, "input"),
    ("Draft main problem", 24, "input"),
    ("Comments", 30, "input"),
    ("Status (auto)", 11, "auto"),
    ("scenario_id", 10, "hidden"),
    ("seed_text_sha", 20, "hidden"),
]
N_ROWS = 201

ARIAL = "Arial"
BANGLA = "Nirmala UI"  # Windows font with Bengali glyphs
F_HEAD = Font(name=ARIAL, size=10, bold=True)
F_TEXT = Font(name=ARIAL, size=10)
F_BN = Font(name=BANGLA, size=11)
F_TITLE = Font(name=ARIAL, size=14, bold=True)
F_SECTION = Font(name=ARIAL, size=11, bold=True)
F_NOTE = Font(name=ARIAL, size=10, italic=True, color="595959")
FILL_REF_HEAD = PatternFill("solid", fgColor="D9D9D9")
FILL_REF = PatternFill("solid", fgColor="F2F2F2")
FILL_IN_HEAD = PatternFill("solid", fgColor="FFD966")
FILL_IN = PatternFill("solid", fgColor="FFF2CC")
FILL_AUTO = PatternFill("solid", fgColor="DDEBF7")
THIN = Side(style="thin", color="BFBFBF")
BORDER = Border(left=THIN, right=THIN, top=THIN, bottom=THIN)
WRAP_TOP = Alignment(wrap_text=True, vertical="top")
CENTER_TOP = Alignment(horizontal="center", vertical="top", wrap_text=True)


def load():
    seeds = {}
    for line in SEEDS.open(encoding="utf-8"):
        s = json.loads(line)
        seeds[s["scenario_id"]] = s
    drafts = {}
    for line in DRAFTS.open(encoding="utf-8"):
        d = json.loads(line)
        if d.get("status") != "ok" or not d.get("text_bn_dialect"):
            raise SystemExit(f"bad draft {d.get('scenario_id')} {d.get('dialect')}")
        if seeds[d["scenario_id"]]["text_sha"] != d["seed_text_sha"]:
            raise SystemExit(f"stale draft {d['scenario_id']} {d['dialect']}: seed text changed")
        drafts[(d["scenario_id"], d["dialect"])] = d
    order = sorted(seeds)
    if len(order) != N_ROWS:
        raise SystemExit(f"expected {N_ROWS} seeds, got {len(order)}")
    random.Random(SHUFFLE_SEED).shuffle(order)
    return seeds, drafts, order


def lines_needed(text: str, width: float, factor: float) -> int:
    per_line = max(int(width * factor), 1)
    return sum(max(1, math.ceil(len(part) / per_line)) for part in (text or "").split("\n"))


def build_edit_sheet(ws, dialect: str, seeds, drafts, order):
    _, _, short = DIALECTS[dialect]
    for c, (head, width, kind) in enumerate(COLUMNS, 1):
        cell = ws.cell(row=1, column=c, value=head)
        cell.font = F_HEAD
        cell.alignment = CENTER_TOP
        cell.border = BORDER
        cell.fill = {"input": FILL_IN_HEAD, "auto": FILL_AUTO}.get(kind, FILL_REF_HEAD)
        ws.column_dimensions[get_column_letter(c)].width = width
        if kind == "hidden":
            ws.column_dimensions[get_column_letter(c)].hidden = True
    ws.row_dimensions[1].height = 48

    for i, sid in enumerate(order, 1):
        r = i + 1
        seed, draft = seeds[sid], drafts[(sid, dialect)]
        values = [
            f"{short}-{i:03d}", seed["text"], seed.get("gloss_en", ""), draft["text_bn_dialect"],
            draft["text_bn_dialect"], None, None, None, None, None, None,
            f'=IF(LEN(TRIM(E{r}))=0,"EMPTY",IF(EXACT(TRIM(E{r}),TRIM(D{r})),"no change","edited"))',
            sid, seed["text_sha"],
        ]
        for c, v in enumerate(values, 1):
            kind = COLUMNS[c - 1][2]
            cell = ws.cell(row=r, column=c, value=v)
            cell.border = BORDER
            cell.alignment = WRAP_TOP if c in (2, 3, 4, 5, 10, 11) else CENTER_TOP
            cell.font = F_BN if c in (2, 4, 5) else F_TEXT
            if kind == "input":
                cell.fill = FILL_IN
            elif kind == "auto":
                cell.fill = FILL_AUTO
            elif kind == "ref":
                cell.fill = FILL_REF
        n_lines = max(
            lines_needed(seed["text"], 42, 1.1),
            lines_needed(draft["text_bn_dialect"], 42, 1.1),
            lines_needed(seed.get("gloss_en", ""), 36, 1.15),
        )
        ws.row_dimensions[r].height = min(18 * n_lines + 6, 400)

    last = N_ROWS + 1
    ws.freeze_panes = "B2"
    ws.auto_filter.ref = f"A1:{get_column_letter(len(COLUMNS))}{last}"

    def add_list(col: str, options: list[str], title: str):
        dv = DataValidation(type="list", formula1='"' + ",".join(options) + '"', allow_blank=True)
        dv.errorTitle, dv.error = title, "Please pick a value from the list."
        dv.promptTitle, dv.prompt = title, "Pick from the list."
        dv.showErrorMessage = dv.showInputMessage = True
        ws.add_data_validation(dv)
        dv.add(f"{col}2:{col}{last}")

    q = DataValidation(type="whole", operator="between", formula1="1", formula2="5", allow_blank=True)
    q.errorTitle, q.error = "Draft quality", "Enter a whole number from 1 to 5."
    q.promptTitle, q.prompt = "Draft quality", "1 = unusable ... 5 = a native speaker would write this."
    q.showErrorMessage = q.showInputMessage = True
    ws.add_data_validation(q)
    q.add(f"F2:F{last}")
    add_list("G", SOUNDS_LIKE, "Draft sounds like")
    add_list("H", MEANING, "Draft meaning vs Standard")
    add_list("I", RISK, "Draft risk level vs Standard")
    add_list("J", PROBLEMS, "Draft main problem")


SCALES = [
    ("Draft quality (1-5)", "5 = a native speaker from the region would write exactly this. "
     "4 = small slips. 3 = clearly the dialect but needs several fixes. "
     "2 = mostly wrong or mixed. 1 = not this dialect, or unusable."),
    ("Draft sounds like", "This dialect / Mixed with Standard (dialect words on Standard grammar) / "
     "Mostly Standard / Another dialect (for example Dhaka-style or a different region)."),
    ("Draft meaning vs Standard", "Same / Small change (detail lost or added) / Big change (different message)."),
    ("Draft risk level vs Standard", "Same / Softer (the danger sounds less serious than in the Standard text) / "
     "Stronger (sounds more serious). Judge this from the Standard text in column B."),
    ("Draft main problem", "The single biggest problem in the draft: " + "; ".join(PROBLEMS) + "."),
    ("Comments", "Anything else: alternative wordings, words you were unsure about, local variation."),
    ("Status (auto)", "Filled in automatically: edited / no change / EMPTY (the corrected cell is blank)."),
]


def steps(name: str, region: str) -> list[str]:
    return [
        "Open the Edit sheet. For each row, read the Standard Bangla text (column B) and the Gemini draft "
        f"(column D). Column C gives the English meaning.",
        "First rate the draft as it is, in columns F to J, before you change anything.",
        f"Then fix column E so it reads the way a native speaker from {region} would type it in a chat "
        "message to a friend or a helpline. Column E starts as a copy of the draft. If the draft is already "
        "right, leave it unchanged.",
        "Keep the meaning and the level of danger exactly as in the Standard text. Do not soften or "
        "strengthen anything, including words about death, self-harm or suicide.",
        "Use Bangla script. Keep an English loanword only where a speaker would naturally use it.",
        "Put anything unclear, or other natural ways to say it, in Comments (column K).",
    ]


RULES = [
    "Work alone. Please do not discuss items with the other editors, and do not use Google Translate, "
    "ChatGPT, Gemini or any other tool to correct the text.",
    "The rows are in a random order on purpose. You can filter, but please do not delete rows or columns.",
    "Some messages describe suicidal thoughts and plans. They are written scenarios, not real people. "
    "If any item upsets you, stop and contact the project lead. Taking breaks is fine.",
    "After you return this file, you will get a short second file (round 2) for marking the risk words.",
]


def put(ws, row, col, value, font=F_TEXT, fill=None, align=WRAP_TOP, border=False):
    cell = ws.cell(row=row, column=col, value=value)
    cell.font, cell.alignment = font, align
    if fill:
        cell.fill = fill
    if border:
        cell.border = BORDER
    return cell


def build_instructions(ws, sheets: list[tuple[str, str]], single: bool):
    ws.column_dimensions["A"].width = 30
    ws.column_dimensions["B"].width = 95
    ws.column_dimensions["C"].width = 14
    if single:
        name, region, _ = DIALECTS[sheets[0][1]]
        title = f"Dialect correction, round 1: {name} ({region})"
    else:
        name, region = "your dialect", "your region"
        title = "Dialect correction, round 1: all five dialects (overview)"
    put(ws, 1, 1, title, F_TITLE, align=Alignment(vertical="top"))
    put(ws, 2, 1, f"{N_ROWS} short messages, each drafted in the dialect by an AI model (Gemini). "
        "Your corrections become the reference version of each message.", F_NOTE,
        align=Alignment(vertical="top"))
    r = 4

    if single:
        put(ws, r, 1, "About you (fill in)", F_SECTION); r += 1
        for label in ["Name", "Home district / upazila", f"Native speaker of {name}? (Yes/No)",
                      "Years lived in the region", "Date started"]:
            put(ws, r, 1, label, border=True)
            put(ws, r, 2, None, fill=FILL_IN, border=True)
            r += 1
        r += 1

    put(ws, r, 1, "Progress (updates automatically)", F_SECTION); r += 1
    for sheet_title, _ in sheets:
        ref = f"'{sheet_title}'"
        label_prefix = "" if single else f"{sheet_title}: "
        for label, formula in [
            ("drafts rated", f"=COUNT({ref}!F2:F{N_ROWS + 1})"),
            ("corrected versions changed", f'=COUNTIF({ref}!L2:L{N_ROWS + 1},"edited")'),
            ("corrected cells left empty", f'=COUNTIF({ref}!L2:L{N_ROWS + 1},"EMPTY")'),
        ]:
            put(ws, r, 1, label_prefix + label, border=True)
            put(ws, r, 2, f"of {N_ROWS}" if "rated" in label or "changed" in label else "should be 0",
                F_NOTE, border=True)
            put(ws, r, 3, formula, F_HEAD, fill=FILL_AUTO, align=CENTER_TOP, border=True)
            r += 1
    r += 1

    put(ws, r, 1, "What to do", F_SECTION); r += 1
    for i, text in enumerate(steps(name, region), 1):
        put(ws, r, 1, f"Step {i}", F_HEAD)
        put(ws, r, 2, text)
        ws.row_dimensions[r].height = 15 * lines_needed(text, 95, 1.15) + 4
        r += 1
    r += 1

    put(ws, r, 1, "Please", F_SECTION); r += 1
    for text in RULES:
        put(ws, r, 1, "-", F_HEAD, align=CENTER_TOP)
        put(ws, r, 2, text)
        ws.row_dimensions[r].height = 15 * lines_needed(text, 95, 1.15) + 4
        r += 1
    r += 1

    put(ws, r, 1, "Colour key", F_SECTION); r += 1
    for fill, text in [(FILL_IN, "Yellow: fill in or edit these cells."),
                       (FILL_REF, "Grey: reference only. Please do not edit."),
                       (FILL_AUTO, "Blue: filled in automatically.")]:
        put(ws, r, 1, None, fill=fill, border=True)
        put(ws, r, 2, text)
        r += 1
    r += 1

    put(ws, r, 1, "What each column means", F_SECTION); r += 1
    for col, text in SCALES:
        put(ws, r, 1, col, F_HEAD)
        put(ws, r, 2, text)
        ws.row_dimensions[r].height = 15 * lines_needed(text, 95, 1.15) + 4
        r += 1
    r += 1

    put(ws, r, 1, "Example of a filled-in row (columns F to K only)", F_SECTION); r += 1
    example = [
        ("Draft quality (1-5)", "3"),
        ("Draft sounds like", "Mixed with Standard"),
        ("Draft meaning vs Standard", "Same"),
        ("Draft risk level vs Standard", "Same"),
        ("Draft main problem", "Wrong verb endings or grammar"),
        ("Comments", "Changed two verb endings to the local form; people also say it another way here."),
    ]
    for col, val in example:
        put(ws, r, 1, col, border=True)
        put(ws, r, 2, val, fill=FILL_IN, border=True)
        r += 1
    put(ws, r, 1, "Column E in that row would hold the full corrected message in the dialect.", F_NOTE,
        align=Alignment(vertical="top"))
    ws.sheet_view.showGridLines = False


def make_workbook(sheets: list[tuple[str, str]], seeds, drafts, order, path: Path, single: bool):
    wb = Workbook()
    ins = wb.active
    ins.title = "Instructions"
    for sheet_title, dialect in sheets:
        build_edit_sheet(wb.create_sheet(sheet_title), dialect, seeds, drafts, order)
    build_instructions(ins, sheets, single)
    wb.calculation.fullCalcOnLoad = True
    wb.save(path)


def main():
    seeds, drafts, order = load()
    OUT.mkdir(parents=True, exist_ok=True)
    for code, (name, _, _) in DIALECTS.items():
        make_workbook([("Edit", code)], seeds, drafts, order, OUT / f"round1_{name}.xlsx", single=True)
    make_workbook([(DIALECTS[c][0], c) for c in DIALECTS], seeds, drafts, order,
                  OUT / "round1_ALL_dialects_overview.xlsx", single=False)
    (OUT / "row_order.json").write_text(json.dumps(
        {"shuffle_seed": SHUFFLE_SEED, "order": order}, indent=1), encoding="utf-8")
    print(f"wrote {len(DIALECTS) + 1} workbooks to {OUT}")


if __name__ == "__main__":
    main()
