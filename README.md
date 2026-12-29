# BABAPPAlign

**Multiple sequence alignment for proteins and coding DNA, scored by a protein language model instead of a fixed substitution matrix.**

[![Paper](https://img.shields.io/badge/paper-Bioinformatics%202026-1f5f8b)](https://doi.org/10.1093/bioinformatics/btag189)
[![PyPI](https://img.shields.io/pypi/v/babappalign)](https://pypi.org/project/babappalign/)
[![Open in Colab](https://colab.research.google.com/assets/colab-badge.svg)](https://colab.research.google.com/github/sinhakrishnendu/BABAPPAlign/blob/main/notebooks/BABAPPAlign.ipynb)
[![DOI](https://zenodo.org/badge/DOI/10.5281/zenodo.17934124.svg)](https://doi.org/10.5281/zenodo.17934124)

```bash
pip install babappalign
babappalign input.fasta
```

That is all. The result is `input.protein.aln.fasta`, next to your file. Coding DNA is recognised and also gives
`input.codon.aln.fasta`, with the reading frame intact.

**Prefer not to type commands?** Run `babappalign gui` for a page in your browser, or use the
[Colab notebook](https://colab.research.google.com/github/sinhakrishnendu/BABAPPAlign/blob/main/notebooks/BABAPPAlign.ipynb)
to install nothing at all.

The first run downloads two models: BABAPPAScore (49 MB) and ESM-2 (2.5 GB). After that BABAPPAlign works offline.

## When to use it

![Accuracy against sequence identity on SABRE](https://raw.githubusercontent.com/sinhakrishnendu/BABAPPAlign/main/docs/accuracy_by_identity.png)

- **Distantly related proteins.** Below about 25% identity, substitution matrices carry little signal and BABAPPAlign
  is much more accurate than MUSCLE 5 and MAFFT. Above 30% the three are level.
- **Codon alignments** for dN/dS and selection tests in HyPhy, PAML and similar programs: checking, translation,
  alignment and back-translation in one step.
- **Small and medium families**, up to roughly a hundred sequences of ordinary length. For thousands of sequences use
  FAMSA or MAFFT.

It does not align non-coding DNA or RNA.

## Examples

```bash
babappalign demo                                 # align two bundled examples
babappalign input.fasta --refine                 # more accurate, two to three times as long
babappalign cds.fasta --html                     # also write a page that shows the alignment
babappalign cds.fasta --genetic-code 2           # vertebrate mitochondrial genes
babappalign input.fasta -o aligned.phy --format phylip
cat species*.fasta | babappalign - -o aligned.fasta
```

From Python or Jupyter:

```python
from babappalign import align

alignment = align("cds.fasta")          # a file, FASTA text, a dict, or (name, sequence) pairs
alignment                               # Jupyter shows the alignment
alignment.save("cds.aln.fasta")
alignment.codon, alignment.protein      # rows, in input order
```

| Command | What it does |
| --- | --- |
| `babappalign input.fasta` | align a file |
| `babappalign gui` | point-and-click page, on your own computer |
| `babappalign demo` | align the bundled examples |
| `babappalign setup` | download the models now, for example before working offline |
| `babappalign doctor` | check the installation and say what is missing |

`babappalign --help` lists every option.

## What happens to your input

BABAPPAlign tells you about each change it makes.

| In the file | What BABAPPAlign does |
| --- | --- |
| Lowercase letters, Windows line ends, `.gz` | accepted |
| Gaps from an earlier alignment | removed before aligning |
| Two sequences with the same name | the second becomes `name_2` |
| Coding DNA | codon mode is chosen |
| Stop codon at the end | removed, because HyPhy rejects it |
| Stop codon inside, broken frame, empty sequence | stops and lists all of them; `--skip-bad` leaves them out |

## See the result

`--html` writes a page that opens in any browser, works offline and can be sent to a colleague:

![Alignment report](https://raw.githubusercontent.com/sinhakrishnendu/BABAPPAlign/main/docs/report.png)

## Accuracy

Core blocks, higher is better. `--refine` aligns every sequence a second time to all others. It is off by default because
the published method does not have it, and it takes two to three times as long.

**SABRE: distantly related proteins** (171 families)

| Aligner | Sum of pairs | Total column |
| --- | --- | --- |
| **BABAPPAlign `--refine`** | **0.794** | **0.671** |
| **BABAPPAlign** | 0.775 | 0.649 |
| MUSCLE 5 | 0.595 | 0.416 |
| MAFFT 7 (`--auto`) | 0.569 | 0.391 |

**BAliBASE 3: mostly closer relatives** (109 families)

| Aligner | Sum of pairs | Total column |
| --- | --- | --- |
| **BABAPPAlign** | **0.853** | 0.681 |
| MUSCLE 5 | 0.852 | **0.696** |
| MAFFT 7 (`--auto`) | 0.795 | 0.617 |
| FAMSA 2 | 0.773 | 0.583 |
| Clustal Omega | 0.745 | 0.526 |
| Kalign 3 | 0.721 | 0.501 |

On BAliBASE, BABAPPAlign is more accurate than MAFFT and level with MUSCLE 5. On the 64 families where both were run,
`--refine` raised the scores from 0.846 to 0.864 and from 0.683 to 0.718.

Both sets are random samples of the families that are quick to align on a laptop CPU, so large families are missing.
BAliBASE was kept out of the training of BABAPPAScore; the training families were not checked against SABRE. Scores of
every family and the scripts are in [benchmarks](benchmarks). The full evaluation of the published method is in the
[paper](https://doi.org/10.1093/bioinformatics/btag189).

## How it works

1. ESM-2 turns every residue into a vector that depends on its whole sequence.
2. BABAPPAScore, a small neural network trained on UniRef50 families with BAliBASE left out, scores each pair of
   residues.
3. Sequences join one at a time, in the order of a UPGMA clustering, by exact affine-gap dynamic programming.

In codon mode the proteins are aligned and the original codons are put back.

**Repeatability.** The same input on the same computer always gives the same alignment. Another computer or library
version can change the ESM-2 vectors slightly and so move a few residues. Of the 109 BAliBASE families, 86 gave exactly
the scores of the published run; the others differed a little in both directions, and the mean was the same.

**Coming from version 1.x?** Sequences now join in the published UPGMA order; 1.x used the order of the file. Add
`--order input` for the 1.x behaviour. See the [changelog](CHANGELOG.md).

## Installation notes

- Python 3.9 or newer on Linux, macOS or Windows. A GPU is optional: NVIDIA and Apple GPUs are used automatically.
- **Smaller install on Linux without an NVIDIA GPU.** Installing the CPU build of PyTorch first avoids several GB:
  `pip install torch --index-url https://download.pytorch.org/whl/cpu`
- **Conda:** `conda install -c conda-forge -c bioconda babappalign`
- **Computers without internet:** run `babappalign setup` on another computer, then copy `~/.cache/huggingface` and
  `~/.cache/babappalign`.
- Computed embeddings are kept in `~/.cache/babappalign` (at most 2 GB). `BABAPPALIGN_CACHE` moves that folder.

If something does not work, run `babappalign doctor` and
[open an issue](https://github.com/sinhakrishnendu/BABAPPAlign/issues) with its output.

## Citation

`babappalign --cite` prints this with a BibTeX entry.

> Sinha K. BABAPPAlign: a multiple sequence alignment engine with a learned residue-level scoring function.
> *Bioinformatics* 2026;42(5):btag189. https://doi.org/10.1093/bioinformatics/btag189

MIT License. Model weights: [10.5281/zenodo.18053200](https://doi.org/10.5281/zenodo.18053200).
