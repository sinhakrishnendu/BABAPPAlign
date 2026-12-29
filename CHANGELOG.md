# Changelog

## 2.0.0

### Changed results
- Sequences join the alignment in UPGMA order, as described in the paper. Versions 1.x on PyPI and Bioconda used the
  order of the input file; `--order input` still does. The scoring, gap penalties and dynamic programming are unchanged.
- Sequences longer than 1022 residues are embedded in overlapping windows, as in the paper.
- A stop codon at the end of a coding sequence is removed. Before, it stayed in the codon alignment as an extra column.

### Fixed
- Two sequences with the same name were scored with each other's embeddings, and codon mode wrote the wrong codons.
- Lowercase sequences stopped the program.
- Gaps in the input were treated as residues.
- The first sequence of a file that starts with a byte-order mark was dropped.
- Coding DNA given without `--mode codon` was aligned as if it were protein.
- Python 3.13 and newer received version 1.3.5 instead of the current one.

### More accurate, if you want it
- `--refine` aligns every sequence a second time to all others. It raised accuracy on both benchmarks tested and takes two
  to three times as long. It is off by default, so that results follow the paper.

### Easier to use
- The BABAPPAScore weights download by themselves and are checked.
- `babappalign gui`, `demo`, `setup` and `doctor`; a Colab notebook; `--html` reports; `from babappalign import align`.
- `-o`, `--format`, `--genetic-code`, `--skip-bad`, `--threads`, `--quiet`, `--version` and `--cite`.
- All input problems are listed at once, before any model is loaded. Progress is shown.
- `pandas`, `biopython`, `tqdm` and `fair-esm` are no longer needed.
- Scores are copied and aligned with array operations instead of Python loops.

### Removed
- The unused modules `column_model`, `embeddings` and `utils`.
