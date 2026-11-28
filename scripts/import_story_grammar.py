"""Import the Master Taxonomy of Stories & Quests (a Word document) into Anima's world-building data.

    python scripts/import_story_grammar.py [path/to/Master_Taxonomy_of_Stories_and_Quests.docx]

The document is the source of truth (docs/reference/). This writes two files from it, so an edit
to the document is one re-run away:

  data/story_grammar/taxonomy.yaml  every component, keyed by its code, for code to read
  docs/STORY_GRAMMAR.md             the whole document as Markdown, for people to read

The document numbers most layers itself (M01, A01, C01, D01, Q01, S01, E01, N01, T01, R01). The
two it leaves unnumbered get codes here, in document order, marked `coded_here: true`: quest
modifiers X01-X20 and opposing forces O01-O08. Counts are checked against the document's own
master index (294 components); a mismatch stops the import.

Needs python-docx.
"""
from __future__ import annotations

import re
import sys
from pathlib import Path

import docx
import yaml
from docx.table import Table
from docx.text.paragraph import Paragraph

ROOT = Path(__file__).resolve().parent.parent
SRC = ROOT / "docs" / "reference" / "Master_Taxonomy_of_Stories_and_Quests.docx"
OUT_YAML = ROOT / "data" / "story_grammar" / "taxonomy.yaml"
OUT_MD = ROOT / "docs" / "STORY_GRAMMAR.md"

# The document's master index: layer -> count.
INDEX = {"motivations": 16, "story_arcs": 40, "character_arcs": 15, "conflicts": 50,
         "quest_types": 60, "structures": 15, "modifiers": 20, "emotional_shapes": 6,
         "events": 32, "twists": 20, "resolutions": 12, "opposing_forces": 8}


def blocks(doc):
    """The body in order: ('h', level, text) | ('p', text) | ('t', rows)."""
    for el in doc.element.body.iterchildren():
        tag = el.tag.rsplit("}", 1)[1]
        if tag == "p":
            p = Paragraph(el, doc)
            text = p.text.strip()
            if not text:
                continue
            style = p.style.name
            if style.startswith("Heading") and style[-1].isdigit():
                yield ("h", int(style[-1]), text)
            else:
                yield ("p", text)
        elif tag == "tbl":
            t = Table(el, doc)
            yield ("t", [[c.text.strip() for c in r.cells] for r in t.rows])


def clean(s: str) -> str:
    return re.sub(r"\s+", " ", s).strip()


def parse(doc) -> dict:
    g = {k: [] for k in INDEX}
    g["state_properties"] = []
    g["scales"] = []
    g["secondary_motivations"] = []
    g["layers"] = []
    section = sub = ""
    for b in blocks(doc):
        if b[0] == "h":
            if b[1] == 1:
                section, sub = b[2], ""
            else:
                sub = b[2]
            continue
        if b[0] != "t":
            continue
        rows = b[1]
        head, body = rows[0], rows[1:]
        h0 = head[0]
        if h0 == "Layer" and head[1] == "Question":
            g["layers"] = [{"layer": r[0], "question": r[1]} for r in body]
        elif section.startswith("02") and h0 == "ID":
            g["motivations"] += [{"id": r[0], "name": r[1], "definition": r[2]} for r in body]
        elif h0 == "Secondary motivation":
            g["secondary_motivations"] = [{"motivations": r[0], "components": r[1]} for r in body]
        elif section.startswith("03"):
            fam = sub.split(".", 1)
            g["story_arcs"] += [{"id": r[0], "name": r[1], "premise": r[2], "example": r[3],
                                 "family": fam[0].strip(), "family_name": clean(fam[1]) if len(fam) > 1 else ""}
                                for r in body]
        elif section.startswith("04") and h0 == "ID":
            g["character_arcs"] += [{"id": r[0], "name": r[1], "change": r[2]} for r in body]
        elif h0 == "Force":
            g["opposing_forces"] = [{"id": f"O{i:02d}", "name": r[0], "example": r[1], "coded_here": True}
                                    for i, r in enumerate(body, 1)]
        elif h0 == "Domain":
            for r in body:
                for line in r[1].splitlines():
                    m = re.match(r"\s*(D\d\d)\s+(.+)", line)
                    if m:
                        g["conflicts"].append({"id": m.group(1), "name": clean(m.group(2)), "domain": r[0]})
        elif section.startswith("06") and h0 == "ID":
            grp, _, change = sub.partition("—")
            num, _, gname = grp.partition(".")
            g["quest_types"] += [{"id": r[0], "name": r[1], "definition": r[2], "group": num.strip(),
                                  "group_name": clean(gname), "changes": clean(change)} for r in body]
        elif section.startswith("07") and h0 == "ID":
            g["structures"] += [{"id": r[0], "name": r[1], "definition": r[2]} for r in body]
        elif h0 == "Property":
            for r in body:
                for i in (0, 2):
                    g["state_properties"].append({"property": r[i], "example": r[i + 1]})
        elif h0 == "Modifier":
            g["modifiers"] = [{"id": f"X{i:02d}", "name": r[0], "effect": r[1], "coded_here": True}
                              for i, r in enumerate(body, 1)]
        elif h0 == "ID" and head[1] == "Shape":
            g["emotional_shapes"] = [{"id": r[0], "shape": r[1], "example": r[2]} for r in body]
        elif h0 == "Stage" and head[1] == "Events":
            for r in body:
                for m in re.finditer(r"(N\d\d)\s+([^;]+)", r[1]):
                    g["events"].append({"id": m.group(1), "name": clean(m.group(2)), "stage": r[0]})
        elif section.startswith("10") and h0 == "ID":
            g["twists"] += [{"id": r[0], "name": r[1], "definition": r[2]} for r in body]
        elif section.startswith("11") and h0 == "ID":
            g["resolutions"] += [{"id": r[0], "name": r[1], "definition": r[2]} for r in body]
        elif h0 == "Scale":
            g["scales"] = [{"scale": r[0], "example": r[1]} for r in body]
    return g


def check(g: dict) -> None:
    bad = {k: (len(g[k]), n) for k, n in INDEX.items() if len(g[k]) != n}
    if bad:
        sys.exit(f"counts differ from the document's index (got, want): {bad}")
    total = sum(len(g[k]) for k in INDEX)
    assert total == 294, total
    for k in INDEX:
        ids = [x["id"] for x in g[k]]
        assert len(set(ids)) == len(ids), f"duplicate codes in {k}"


def markdown(doc) -> str:
    out = ["<!-- Generated by scripts/import_story_grammar.py from "
           "docs/reference/Master_Taxonomy_of_Stories_and_Quests.docx. Edit the document, then re-run. -->", ""]
    title_done = False
    for b in blocks(doc):
        if b[0] == "h":
            out += ["#" * (b[1] + 1) + " " + b[2], ""]
        elif b[0] == "p":
            if not title_done and b[1].startswith("The Master Taxonomy"):
                out += ["# " + clean(b[1]), ""]
                title_done = True
            else:
                out += [b[1], ""]
        else:
            rows = b[1]
            cells = lambda r: "| " + " | ".join(c.replace("\n", "<br>").replace("|", "\\|") for c in r) + " |"
            out += [cells(rows[0]), "|" + "---|" * len(rows[0])] + [cells(r) for r in rows[1:]] + [""]
    return "\n".join(out).rstrip() + "\n"


def main() -> None:
    src = Path(sys.argv[1]) if len(sys.argv) > 1 else SRC
    doc = docx.Document(str(src))
    g = parse(doc)
    check(g)
    OUT_YAML.parent.mkdir(parents=True, exist_ok=True)
    head = ("# Generated by scripts/import_story_grammar.py from docs/reference/"
            "Master_Taxonomy_of_Stories_and_Quests.docx -- edit the document, then re-run.\n"
            "# 294 components in 12 layers; npc_engine/roles/grammar.py reads this.\n")
    with open(OUT_YAML, "w", encoding="utf-8", newline="\n") as f:
        f.write(head)
        yaml.safe_dump(g, f, sort_keys=False, allow_unicode=True, width=120)
    with open(OUT_MD, "w", encoding="utf-8", newline="\n") as f:
        f.write(markdown(doc))
    print(f"wrote {OUT_YAML.relative_to(ROOT)} ({sum(len(g[k]) for k in INDEX)} components) "
          f"and {OUT_MD.relative_to(ROOT)}")


if __name__ == "__main__":
    main()
