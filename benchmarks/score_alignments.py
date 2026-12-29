"""Score alignments against references: python score_alignments.py REFERENCE_DIR ALIGNMENT_DIR [-o scores.csv]

Files are matched by name without extension. References may be BAliBASE .xml or .msf, or FASTA.
Two SP/TC pairs are written:

  sp, tc            every reference column counts, and the whole test alignment is used
  sp_cut, tc_cut    as computed by bali_score_py_v4.py for the paper. That script shortens a test alignment to the
                    number of columns of the reference before scoring, so residues beyond that column count as wrong.
                    An aligner that writes longer alignments loses score for it.
"""

import argparse
import csv
from pathlib import Path

import numpy as np

from bali_score_py_v4 import autodetect_and_parse, map_ref_to_test_by_content


def residues(row):
    letters = np.frombuffer(row.encode(), dtype=np.uint8)
    return np.flatnonzero((letters != ord("-")) & (letters != ord(".")))


def sp_tc(reference, test, cut=None):
    """Sum-of-pairs and total-column score. A test row of None is a sequence missing from the test alignment."""
    width = len(reference[0])
    placed = np.full((len(reference), width), -1)  # test column of each reference residue; -1 gap, -2 missing
    occupancy = np.zeros(max((len(t) for t in test if t), default=0) + 1, dtype=int)
    for i, (r, t) in enumerate(zip(reference, test)):
        at, to = residues(r), residues(t) if t else np.array([], dtype=int)
        occupancy[to] += 1
        column = np.full(len(at), -2)
        column[:min(len(at), len(to))] = to[:len(at)]
        if cut is not None:
            column[column >= cut] = -2
        placed[i, at] = column
    pairs = right_pairs = columns = right_columns = 0
    for column in placed.T:
        here = column[column != -1]
        if not len(here):
            continue
        found = here[here >= 0]
        same = np.unique(found, return_counts=True)[1]
        pairs += len(here) * (len(here) - 1) // 2
        right_pairs += int((same * (same - 1) // 2).sum())
        columns += 1
        right_columns += len(found) == len(here) and len(same) == 1 and occupancy[found[0]] == len(here)
    return right_pairs / pairs if pairs else 0.0, right_columns / columns if columns else 0.0


def score(reference_file, test_file):
    ref_names, ref_rows = autodetect_and_parse(Path(reference_file))
    names, rows = autodetect_and_parse(Path(test_file))
    match = map_ref_to_test_by_content(ref_names, ref_rows, names, rows)
    test = [rows[match[i]] if match[i] is not None else None for i in range(len(ref_rows))]
    return (*sp_tc(ref_rows, test), *sp_tc(ref_rows, test, cut=len(ref_rows[0])))


def main():
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("references", type=Path)
    p.add_argument("alignments", type=Path)
    p.add_argument("-o", "--output", default="scores.csv")
    args = p.parse_args()
    best = {".xml": 0, ".msf": 1}
    references = {}
    for f in sorted(args.references.rglob("*"), key=lambda f: best.get(f.suffix.lower(), 2), reverse=True):
        if f.is_file() and f.suffix.lower() in (".xml", ".msf", ".fasta", ".fa", ""):
            references[f.stem] = f
    table = [(f.stem, *score(references[f.stem], f)) for f in sorted(args.alignments.rglob("*"))
             if f.is_file() and f.stem in references]
    if not table:
        raise SystemExit("No alignment has the same name as a reference.")
    with open(args.output, "w", newline="") as handle:
        csv.writer(handle).writerows([("family", "sp", "tc", "sp_cut", "tc_cut"), *table])
    means = np.array([row[1:] for row in table]).mean(axis=0)
    print(f"{len(table)} families  SP {means[0]:.4f}  TC {means[1]:.4f}  |  as in the paper: SP {means[2]:.4f}  TC {means[3]:.4f}")
    print(f"Per-family scores: {args.output}")


if __name__ == "__main__":
    main()
