"""BABAPPAlign: from sequences to a finished alignment. ``align`` is the function to use from Python."""

from __future__ import annotations

from dataclasses import dataclass, field
from pathlib import Path
from typing import Callable, List, Mapping, Sequence, Tuple, Union

from babappalign.sequences import Prepared, codon_alignment, format_alignment, parse_fasta, prepare, read_text

Source = Union[str, Path, Mapping[str, str], Sequence[Tuple[str, str]]]


@dataclass
class Alignment:
    """A finished alignment, in input order."""

    names: List[str]
    protein: List[str]
    codon: List[str] | None = None
    notes: List[str] = field(default_factory=list)
    settings: dict = field(default_factory=dict)

    @property
    def rows(self) -> List[str]:
        """The codon alignment in codon mode, otherwise the protein alignment."""
        return self.codon if self.codon is not None else self.protein

    def __len__(self) -> int:
        return len(self.names)

    def __iter__(self):
        return iter(zip(self.names, self.rows))

    def __str__(self) -> str:
        return self.text()

    def _repr_html_(self) -> str:  # what Jupyter and Colab show
        import html

        from babappalign.report import report_html

        height = min(900, 380 + 20 * len(self))
        page = html.escape(report_html(self), quote=True)
        return f'<iframe srcdoc="{page}" style="width:100%;height:{height}px;border:0"></iframe>'

    def text(self, fmt: str = "fasta", kind: str | None = None) -> str:
        """The alignment as fasta, clustal, phylip or nexus. ``kind`` picks 'protein' or 'codon'."""
        kind = kind or ("codon" if self.codon is not None else "protein")
        rows = self.codon if kind == "codon" else self.protein
        if rows is None:
            raise ValueError("There is no codon alignment: the input was protein.")
        return format_alignment(self.names, rows, fmt, protein=kind == "protein")

    def save(self, path, fmt: str = "fasta", kind: str | None = None) -> Path:
        path = Path(path)
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_text(self.text(fmt, kind), encoding="utf-8")
        return path

    def save_report(self, path, title: str = "Alignment") -> Path:
        """Write a web page that shows the alignment. It opens in any browser and needs no internet."""
        from babappalign.report import report_html

        path = Path(path)
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_text(report_html(self, title), encoding="utf-8")
        return path


def _records(source: Source) -> Tuple[List[str], List[str]]:
    if isinstance(source, Mapping):
        return [str(k) for k in source], list(source.values())
    if isinstance(source, (str, Path)):
        if isinstance(source, str) and source.lstrip().startswith(">"):
            return parse_fasta(source)
        return parse_fasta(read_text(source))
    pairs = list(source)
    return [str(n) for n, _ in pairs], [s for _, s in pairs]


def align(
    source: Source,
    mode: str = "auto",
    genetic_code: int = 1,
    skip_bad: bool = False,
    gap_open: float = -2.5,
    gap_extend: float = -0.7,
    order: str = "upgma",
    seed: int = 0,
    device: str = "auto",
    progress: Callable[[str, int, int], None] | None = None,
    refine: bool = False,
) -> Alignment:
    """Align protein or coding sequences.

    ``source`` is a FASTA file, FASTA text, a dict of name -> sequence, or a list of (name, sequence) pairs.
    ``refine`` aligns every sequence a second time to all others; this takes two to three times as long.
    ``progress`` is called with a stage name, the steps done and the steps in total.

    >>> from babappalign import align
    >>> alignment = align("input.fasta")            # doctest: +SKIP
    >>> alignment.save("aligned.fasta")             # doctest: +SKIP
    """
    return align_prepared(
        prepare(*_records(source), mode=mode, genetic_code=genetic_code, skip_bad=skip_bad),
        gap_open, gap_extend, order, seed, device, progress, refine,
    )


def align_prepared(
    data: Prepared,
    gap_open: float = -2.5,
    gap_extend: float = -0.7,
    order: str = "upgma",
    seed: int = 0,
    device: str = "auto",
    progress: Callable[[str, int, int], None] | None = None,
    refine: bool = False,
) -> Alignment:
    """Align input that ``prepare`` has already checked."""
    from babappalign import __version__
    from babappalign.babappascore import batched_score, embed_all, safe_load_model
    from babappalign.devices import resolve_device
    from babappalign.engine import progressive_alignment, write_rows
    from babappalign.weights import ensure_scorer

    def report(stage):
        return (lambda done, total: progress(stage, done, total)) if progress else None

    where = resolve_device(device)
    settings = dict(version=__version__, mode=data.mode, order=order, gap_open=gap_open, gap_extend=gap_extend,
                    refine=refine, device=str(where))
    if len(data.proteins) == 1:
        proteins = list(data.proteins)
    else:
        weights = ensure_scorer(report("Downloading BABAPPAScore (49 MB, once)"))
        scorer = safe_load_model(weights, where)
        embeddings = embed_all(data.proteins, where, report("Reading sequences with ESM-2"))
        embeddings = [e.to(where) for e in embeddings]
        # Codon mode uses three times the protein gap penalties, as published.
        scale = 3 if data.mode == "codon" else 1
        columns = progressive_alignment(
            embeddings, lambda a, b: batched_score(scorer, a, b, where), gap_open * scale, gap_extend * scale,
            order, seed, report("Aligning"), refine,
        )
        proteins = write_rows(columns, data.proteins)
    codons = None if data.cds is None else [codon_alignment(p, c) for p, c in zip(proteins, data.cds)]
    return Alignment(list(data.names), proteins, codons, list(data.notes), settings)
