"""Reading, checking and writing sequences. No PyTorch needed here, so input mistakes are reported at once."""

from __future__ import annotations

import gzip
import io
import sys
from dataclasses import dataclass, field
from pathlib import Path
from typing import Dict, List, Sequence, Tuple


class InputProblem(Exception):
    """The input cannot be aligned as it is. The message says why and what to do."""


GAPS = "-.~"
NUCLEOTIDES = set("ACGTUN")
IUPAC_NUCLEOTIDES = set("ACGTRYSWKMBDHVN")
OUTPUT_FORMATS = ("fasta", "clustal", "phylip", "nexus")

# NCBI translation tables, codons ordered TTT, TTC, TTA, TTG, TCT, ... GGG.
# https://www.ncbi.nlm.nih.gov/Taxonomy/Utils/wprintgc.cgi
GENETIC_CODES: Dict[int, Tuple[str, str]] = {
    1: ("Standard", "FFLLSSSSYY**CC*WLLLLPPPPHHQQRRRRIIIMTTTTNNKKSSRRVVVVAAAADDEEGGGG"),
    2: ("Vertebrate Mitochondrial", "FFLLSSSSYY**CCWWLLLLPPPPHHQQRRRRIIMMTTTTNNKKSS**VVVVAAAADDEEGGGG"),
    3: ("Yeast Mitochondrial", "FFLLSSSSYY**CCWWTTTTPPPPHHQQRRRRIIMMTTTTNNKKSSRRVVVVAAAADDEEGGGG"),
    4: ("Mold Mitochondrial", "FFLLSSSSYY**CCWWLLLLPPPPHHQQRRRRIIIMTTTTNNKKSSRRVVVVAAAADDEEGGGG"),
    5: ("Invertebrate Mitochondrial", "FFLLSSSSYY**CCWWLLLLPPPPHHQQRRRRIIMMTTTTNNKKSSSSVVVVAAAADDEEGGGG"),
    6: ("Ciliate Nuclear", "FFLLSSSSYYQQCC*WLLLLPPPPHHQQRRRRIIIMTTTTNNKKSSRRVVVVAAAADDEEGGGG"),
    9: ("Echinoderm Mitochondrial", "FFLLSSSSYY**CCWWLLLLPPPPHHQQRRRRIIIMTTTTNNNKSSSSVVVVAAAADDEEGGGG"),
    10: ("Euplotid Nuclear", "FFLLSSSSYY**CCCWLLLLPPPPHHQQRRRRIIIMTTTTNNKKSSRRVVVVAAAADDEEGGGG"),
    11: ("Bacterial", "FFLLSSSSYY**CC*WLLLLPPPPHHQQRRRRIIIMTTTTNNKKSSRRVVVVAAAADDEEGGGG"),
    12: ("Alternative Yeast Nuclear", "FFLLSSSSYY**CC*WLLLSPPPPHHQQRRRRIIIMTTTTNNKKSSRRVVVVAAAADDEEGGGG"),
    13: ("Ascidian Mitochondrial", "FFLLSSSSYY**CCWWLLLLPPPPHHQQRRRRIIMMTTTTNNKKSSGGVVVVAAAADDEEGGGG"),
    14: ("Alternative Flatworm Mitochondrial", "FFLLSSSSYYY*CCWWLLLLPPPPHHQQRRRRIIIMTTTTNNNKSSSSVVVVAAAADDEEGGGG"),
    15: ("Blepharisma Macronuclear", "FFLLSSSSYY*QCC*WLLLLPPPPHHQQRRRRIIIMTTTTNNKKSSRRVVVVAAAADDEEGGGG"),
    16: ("Chlorophycean Mitochondrial", "FFLLSSSSYY*LCC*WLLLLPPPPHHQQRRRRIIIMTTTTNNKKSSRRVVVVAAAADDEEGGGG"),
    21: ("Trematode Mitochondrial", "FFLLSSSSYY**CCWWLLLLPPPPHHQQRRRRIIMMTTTTNNNKSSSSVVVVAAAADDEEGGGG"),
    22: ("Scenedesmus obliquus Mitochondrial", "FFLLSS*SYY*LCC*WLLLLPPPPHHQQRRRRIIIMTTTTNNKKSSRRVVVVAAAADDEEGGGG"),
    23: ("Thraustochytrium Mitochondrial", "FF*LSSSSYY**CC*WLLLLPPPPHHQQRRRRIIIMTTTTNNKKSSRRVVVVAAAADDEEGGGG"),
    24: ("Pterobranchia Mitochondrial", "FFLLSSSSYY**CCWWLLLLPPPPHHQQRRRRIIIMTTTTNNKKSSSKVVVVAAAADDEEGGGG"),
    25: ("Candidate Division SR1", "FFLLSSSSYY**CCGWLLLLPPPPHHQQRRRRIIIMTTTTNNKKSSRRVVVVAAAADDEEGGGG"),
    26: ("Pachysolen tannophilus Nuclear", "FFLLSSSSYY**CC*WLLLAPPPPHHQQRRRRIIIMTTTTNNKKSSRRVVVVAAAADDEEGGGG"),
    29: ("Mesodinium Nuclear", "FFLLSSSSYYYYCC*WLLLLPPPPHHQQRRRRIIIMTTTTNNKKSSRRVVVVAAAADDEEGGGG"),
    30: ("Peritrich Nuclear", "FFLLSSSSYYEECC*WLLLLPPPPHHQQRRRRIIIMTTTTNNKKSSRRVVVVAAAADDEEGGGG"),
    32: ("Balanophoraceae Plastid", "FFLLSSSSYY*WCC*WLLLLPPPPHHQQRRRRIIIMTTTTNNKKSSRRVVVVAAAADDEEGGGG"),
    33: ("Cephalodiscidae Mitochondrial", "FFLLSSSSYYY*CCWWLLLLPPPPHHQQRRRRIIIMTTTTNNKKSSSKVVVVAAAADDEEGGGG"),
}
_CODONS = [a + b + c for a in "TCAG" for b in "TCAG" for c in "TCAG"]


def codon_table(code: int = 1) -> Dict[str, str]:
    if code not in GENETIC_CODES:
        raise InputProblem(
            f"Unknown genetic code {code}. Available NCBI tables: {', '.join(map(str, GENETIC_CODES))}."
        )
    return dict(zip(_CODONS, GENETIC_CODES[code][1]))


# ------------------------------------------------------------------ reading

def read_text(source) -> str:
    """Text of a path, an open file, or '-' for standard input. Handles .gz and byte-order marks."""
    if hasattr(source, "read"):
        data = source.read()
        return data if isinstance(data, str) else data.decode("utf-8-sig", errors="replace")
    if str(source) == "-":
        return sys.stdin.read()
    path = Path(source).expanduser()
    if not path.is_file():
        raise InputProblem(f"File not found: {path}")
    raw = path.read_bytes()
    if raw[:2] == b"\x1f\x8b":
        raw = gzip.decompress(raw)
    return raw.decode("utf-8-sig", errors="replace")


def parse_fasta(text: str) -> Tuple[List[str], List[str]]:
    """Names (first word of each header) and sequences, in file order."""
    names: List[str] = []
    chunks: List[List[str]] = []
    for line in io.StringIO(text.lstrip("\ufeff"), newline=None):
        line = line.strip()
        if not line:
            continue
        if line.startswith(">"):
            words = line[1:].split()
            names.append(words[0] if words else f"sequence_{len(names) + 1}")
            chunks.append([])
        elif chunks:
            chunks[-1].append("".join(line.split()))
        else:
            raise InputProblem(
                "This does not look like a FASTA file: the first line should start with '>' and a sequence name."
            )
    if not names:
        raise InputProblem("The input is empty: no sequences were found.")
    return names, ["".join(c) for c in chunks]


def looks_like_nucleotides(seqs: Sequence[str]) -> bool:
    """True when at least 95% of all letters are A, C, G, T, U or N."""
    total = hits = 0
    for seq in seqs:
        for ch in seq.upper():
            if ch.isalpha():
                total += 1
                hits += ch in NUCLEOTIDES
    return total > 0 and hits / total >= 0.95


# ----------------------------------------------------------------- checking

@dataclass
class Prepared:
    """Input that is ready to align."""

    mode: str
    names: List[str]
    proteins: List[str]
    cds: List[str] | None = None
    notes: List[str] = field(default_factory=list)


def count(n: int, word: str = "sequence") -> str:
    return f"{n} {word}" + ("" if n == 1 else "s")


def _some(names: Sequence[str], limit: int = 5) -> str:
    more = len(names) - limit
    return ", ".join(names[:limit]) + (f" and {more} more" if more > 0 else "")


def _unique_names(names: Sequence[str]) -> Tuple[List[str], List[str]]:
    taken, out, renamed = set(names), [], []
    seen = set()
    for name in names:
        new = name
        k = 2
        while new in seen:
            candidate = f"{name}_{k}"
            k += 1
            if candidate not in taken:
                new = candidate
        if new != name:
            renamed.append(f"{name} -> {new}")
            taken.add(new)
        seen.add(new)
        out.append(new)
    return out, renamed


def prepare(
    names: Sequence[str],
    seqs: Sequence[str],
    mode: str = "auto",
    genetic_code: int = 1,
    skip_bad: bool = False,
) -> Prepared:
    """Clean and check the input. Every change made is recorded in ``notes``; every problem is listed at once."""
    if mode not in ("auto", "protein", "codon"):
        raise InputProblem(f"Unknown mode '{mode}'. Use auto, protein or codon.")
    if not names:
        raise InputProblem("The input is empty: no sequences were found.")

    notes: List[str] = []
    nucleotides = looks_like_nucleotides(seqs)
    if mode == "auto":
        mode = "codon" if nucleotides else "protein"
        if nucleotides:
            notes.append("The input looks like coding DNA/RNA, so codon mode is used. If it is protein, set the mode to protein.")
    elif mode == "protein" and nucleotides:
        notes.append("WARNING: the input looks like DNA/RNA but is being aligned as protein. Use --mode codon for CDS.")

    names, renamed = _unique_names(names)
    if renamed:
        notes.append(f"Repeated names were made unique: {_some(renamed)}.")

    table = codon_table(genetic_code) if mode == "codon" else {}
    kept_names, proteins, cds_out = [], [], []
    problems: List[Tuple[str, str]] = []
    gapped, starred, stops = [], [], []

    for name, raw in zip(names, seqs):
        seq = raw.upper()
        clean = seq.translate({ord(g): None for g in GAPS})
        if clean != seq:
            gapped.append(name)
        if mode == "protein":
            clean = clean.rstrip("*")
            if "*" in clean:
                starred.append(name)
                clean = clean.replace("*", "X")
            bad = sorted({c for c in clean if not ("A" <= c <= "Z")})
            if not clean:
                problems.append((name, "the sequence is empty"))
            elif bad:
                problems.append((name, f"unexpected characters: {' '.join(bad)}"))
            else:
                kept_names.append(name)
                proteins.append(clean)
            continue

        cds = clean.replace("U", "T")
        bad = sorted(set(cds) - IUPAC_NUCLEOTIDES)
        if not cds:
            problems.append((name, "the sequence is empty"))
            continue
        if bad:
            problems.append((name, f"not nucleotides: {' '.join(bad)}"))
            continue
        if len(cds) % 3:
            problems.append((name, f"length {len(cds)} is not a multiple of 3"))
            continue
        aas = [table.get(cds[i:i + 3], "X") for i in range(0, len(cds), 3)]
        if aas[-1] == "*":
            stops.append(name)
            aas.pop()
            cds = cds[:-3]
        if not aas:
            problems.append((name, "the sequence is only a stop codon"))
        elif "*" in aas:
            at = aas.index("*") + 1
            problems.append((name, f"stop codon {cds[3 * at - 3:3 * at]} inside the sequence, at codon {at}"))
        else:
            kept_names.append(name)
            proteins.append("".join(aas))
            cds_out.append(cds)

    if gapped:
        notes.append(f"Gap characters were removed from {count(len(gapped))} before aligning: {_some(gapped)}.")
    if starred:
        notes.append(f"WARNING: '*' inside a protein was replaced by X: {_some(starred)}.")
    if stops:
        notes.append(f"The final stop codon was removed from {count(len(stops))}, because programs such as HyPhy reject it.")
    if problems:
        listing = "\n".join(f"  {name}: {why}" for name, why in problems[:20])
        if len(problems) > 20:
            listing += f"\n  ... and {len(problems) - 20} more"
        if not (skip_bad and kept_names):
            hint = "Fix them, or add --skip-bad to leave them out."
            if mode == "codon" and any("stop codon" in why for _, why in problems) and genetic_code == 1:
                hint += "\nFor mitochondrial or other non-standard codes, set --genetic-code (2 = vertebrate mitochondrial)."
            if mode == "codon" and any("multiple of 3" in why for _, why in problems):
                hint += "\nCodon mode needs in-frame coding sequences; non-coding DNA is not supported."
            raise InputProblem(f"{len(problems)} of {count(len(names))} cannot be used:\n{listing}\n{hint}")
        notes.append(f"WARNING: {len(problems)} of {count(len(names))} left out:\n{listing}")
    if len(kept_names) == 1:
        notes.append("WARNING: only one sequence, so there is nothing to align.")
    return Prepared(mode, kept_names, proteins, cds_out if mode == "codon" else None, notes)


def codon_alignment(aligned_protein: str, cds: str) -> str:
    """Put the original codons back under an aligned protein."""
    out, k = [], 0
    for aa in aligned_protein:
        if aa == "-":
            out.append("---")
        else:
            out.append(cds[k:k + 3])
            k += 3
    return "".join(out)


# ------------------------------------------------------------------ writing

_STRONG = ("STA", "NEQK", "NHQK", "NDEQ", "QHRK", "MILV", "MILF", "HY", "FYW")
_WEAK = ("CSA", "ATV", "SAG", "STNK", "STPA", "SGND", "SNDEQK", "NDEQHK", "NEQHRK", "FVLIM", "HFY")


def conservation_marks(seqs: Sequence[str], protein: bool = True) -> str:
    marks = []
    for column in zip(*seqs):
        letters = set(column)
        if "-" in letters:
            marks.append(" ")
        elif len(letters) == 1:
            marks.append("*")
        elif protein and any(letters <= set(g) for g in _STRONG):
            marks.append(":")
        elif protein and any(letters <= set(g) for g in _WEAK):
            marks.append(".")
        else:
            marks.append(" ")
    return "".join(marks)


def format_alignment(names: Sequence[str], seqs: Sequence[str], fmt: str = "fasta", protein: bool = True) -> str:
    length = len(seqs[0]) if seqs else 0
    if fmt == "fasta":
        return "".join(
            f">{n}\n" + "".join(s[i:i + 60] + "\n" for i in range(0, length, 60)) for n, s in zip(names, seqs)
        )
    width = max(map(len, names))
    if fmt == "clustal":
        marks = conservation_marks(seqs, protein)
        out = ["CLUSTAL W multiple sequence alignment (made by BABAPPAlign)\n\n"]
        for i in range(0, length, 60):
            out += [f"{n:<{width}}    {s[i:i + 60]}\n" for n, s in zip(names, seqs)]
            out.append(" " * (width + 4) + marks[i:i + 60] + "\n\n")
        return "".join(out)
    if fmt == "phylip":  # relaxed names, two spaces: read by RAxML, IQ-TREE, PhyML and PAML
        return f" {len(names)} {length}\n" + "".join(f"{n:<{width}}  {s}\n" for n, s in zip(names, seqs))
    if fmt == "nexus":
        quoted = ["'" + n.replace("'", "''") + "'" for n in names]
        width = max(map(len, quoted))
        rows = "".join(f"    {n:<{width}}  {s}\n" for n, s in zip(quoted, seqs))
        kind = "protein" if protein else "dna"
        return (
            f"#NEXUS\nbegin data;\n  dimensions ntax={len(names)} nchar={length};\n"
            f"  format datatype={kind} missing=? gap=-;\n  matrix\n{rows}  ;\nend;\n"
        )
    raise InputProblem(f"Unknown format '{fmt}'. Choose from: {', '.join(OUTPUT_FORMATS)}.")
