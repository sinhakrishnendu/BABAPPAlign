"""A self-contained web page that shows an alignment. No internet and no extra libraries are needed to open it."""

from __future__ import annotations

import html
import json
from pathlib import Path

DATA = Path(__file__).parent / "data"


def summary(names, rows) -> dict:
    """Basic facts about an alignment; identity is averaged over pairs, over the columns where both have a residue."""
    import numpy as np

    table = np.array([list(r.encode("ascii")) for r in rows], dtype=np.uint8)
    n, length = table.shape
    filled = table != ord("-")
    identities = []
    pairs = [(a, b) for a in range(n) for b in range(a + 1, n)]
    for a, b in pairs[:: max(1, len(pairs) // 5000)]:
        both = filled[a] & filled[b]
        if both.any():
            identities.append(float((table[a] == table[b])[both].mean()))
    same = (table == table[0]).all(axis=0) & filled.all(axis=0)
    return {
        "sequences": n,
        "columns": length,
        "identity": sum(identities) / len(identities) if identities else None,
        "gaps": float(1 - filled.mean()) if length else 0.0,
        "conserved": int(same.sum()),
    }


def payload(alignment) -> dict:
    """What the viewer needs, as plain data."""
    from babappalign import CITATION

    return {
        "names": alignment.names,
        "protein": alignment.protein,
        "codon": alignment.codon,
        "summary": summary(alignment.names, alignment.protein),
        "notes": alignment.notes,
        "settings": alignment.settings,
        "citation": CITATION,
    }


def report_html(alignment, title: str = "Alignment") -> str:
    data = json.dumps(payload(alignment)).replace("<", "\\u003c")
    page = (DATA / "viewer.html").read_text(encoding="utf-8")
    return page.replace("__TITLE__", html.escape(title)).replace("/*__DATA__*/null", data)
