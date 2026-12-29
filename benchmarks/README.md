# Benchmarks

| File | What it is |
| --- | --- |
| `balibase_scores.csv` | scores of BAliBASE 3 families for BABAPPAlign 2.0 and five other aligners |
| `sabre_scores.csv` | scores of 171 SABRE families for BABAPPAlign 2.0, MUSCLE 5 and MAFFT |
| `plot_accuracy_by_identity.py` | draws the figure of the main README from `sabre_scores.csv` |
| `score_alignments.py` | scores a folder of alignments against references |
| `run_babappalign.py` | the script that made the BABAPPAlign alignments |
| `bali_score_py_v4.py` | the scoring script of the paper |
| `benchmark_msa_engine.py`, `sanity_*.py` | scripts of earlier versions |

## Columns

- `core_sp`, `core_tc`: core blocks (upper-case reference columns), the usual measure. These are in the main README.
- `full_sp`, `full_tc`: every reference column.
- `paper_sp`, `paper_tc`: as `bali_score_py_v4.py` computes them.
- `reflen`, `testlen`: columns of the reference and of the alignment that was scored.
- `identity` (SABRE): mean pairwise identity in the reference core, empty where fewer than 10 residue pairs are aligned.

| `method` | Setting |
| --- | --- |
| `babappalign` | default |
| `babappalign_refine` | `--refine` |
| `babappalign_refine_twice` | two rounds; no better than one, so not offered |
| `babappalign_input_order` | `--order input` |
| `babappalign_codon_gaps` | the tripled gap penalties of codon mode, applied to proteins |

MUSCLE 5.3, MAFFT 7.526 `--auto`, FAMSA 2.4.1, Clustal Omega 1.2.4 and Kalign 3.6.0 ran with their defaults.

## The scoring script of the paper

`bali_score_py_v4.py` shortens a test alignment to the number of columns of the reference before scoring it, so residues
beyond that column count as wrong. This lowers the scores of every aligner, and most for those that write longer
alignments. On all 386 families, MAFFT scores 0.718 with it and 0.742 without it. On the 109 families here BABAPPAlign
leads MAFFT either way: by 0.069 with it and by 0.060 without it (mean sum of pairs).

## How the families were chosen

All families of a benchmark were put in random order (seed 2026) and aligned in that order, leaving out those estimated
to need more than 12 seconds (SABRE) or 15 to 60 seconds (BAliBASE) on a 4-core CPU. Large families are therefore
missing or under-represented. The main README uses the 109 BAliBASE families that all aligners and the default setting
have in common; the other settings were run on 64 to 68 families.

One round of refinement was chosen on BAliBASE and then tested on SABRE.
