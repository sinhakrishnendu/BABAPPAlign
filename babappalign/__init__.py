"""BABAPPAlign: protein and codon multiple sequence alignment with a learned residue scorer."""

__author__ = "Krishnendu Sinha"
__license__ = "MIT"
__version__ = "2.0.0"

CITATION = (
    "Sinha K. BABAPPAlign: a multiple sequence alignment engine with a learned residue-level scoring function. "
    "Bioinformatics 2026;42(5):btag189. https://doi.org/10.1093/bioinformatics/btag189"
)
BIBTEX = """@article{sinha2026babappalign,
  author  = {Sinha, Krishnendu},
  title   = {{BABAPPAlign}: a multiple sequence alignment engine with a learned residue-level scoring function},
  journal = {Bioinformatics},
  year    = {2026},
  volume  = {42},
  number  = {5},
  pages   = {btag189},
  doi     = {10.1093/bioinformatics/btag189}
}"""


def __getattr__(name):  # keeps "import babappalign" and "babappalign --help" fast
    if name in ("align", "Alignment"):
        from babappalign import babappalign as pipeline

        return getattr(pipeline, name)
    raise AttributeError(f"module 'babappalign' has no attribute '{name}'")


__all__ = ["align", "Alignment", "CITATION", "BIBTEX", "__version__"]
