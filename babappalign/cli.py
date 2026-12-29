"""The ``babappalign`` command."""

from __future__ import annotations

import argparse
import os
import shutil
import sys
import time
from pathlib import Path

from babappalign import BIBTEX, CITATION, __version__

HELP = """\
Align protein or coding sequences.

  babappalign input.fasta          align a file; the result is written next to it
  babappalign demo                 align a bundled example, to see that everything works
  babappalign gui                  point-and-click page in your browser
  babappalign setup                download the models now, for example before working offline
  babappalign doctor               check this installation
"""
EPILOG = """\
Protein input gives  input.protein.aln.fasta
Coding input gives   input.protein.aln.fasta  and  input.codon.aln.fasta
Documentation and examples: https://github.com/sinhakrishnendu/BABAPPAlign
"""
DATA = Path(__file__).parent / "data"
EXTENSIONS = {"fasta": "fasta", "clustal": "aln", "phylip": "phy", "nexus": "nex"}


def say(text: str = "") -> None:
    print(text, file=sys.stderr, flush=True)


class Progress:
    """One line per stage: a live bar in a terminal, a single finished line in a log file."""

    def __init__(self, quiet: bool = False):
        self.quiet, self.stage, self.began = quiet, None, 0.0
        self.live = sys.stderr.isatty()

    def __call__(self, stage: str, done: int, total: int) -> None:
        if self.quiet:
            return
        now = time.time()
        if stage != self.stage:
            self.stage, self.began = stage, now
        took = now - self.began
        finished = done >= total
        percent = min(100, 100 * done // max(total, 1))
        if self.live:
            left = "" if finished or done < 2 else f", about {took / done * (total - done):.0f}s left"
            bar = "#" * (percent // 5)
            print(f"\r  {stage:<30} [{bar:<20}] {percent:3d}%{left:<22}", end="\n" if finished else "", file=sys.stderr,
                  flush=True)
        elif finished:
            say(f"  {stage}: done")


def _parser() -> argparse.ArgumentParser:
    p = argparse.ArgumentParser(
        prog="babappalign", description=HELP, epilog=EPILOG, formatter_class=argparse.RawDescriptionHelpFormatter,
        usage="babappalign input.fasta [options]",
    )
    p.add_argument("fasta", nargs="?", metavar="input.fasta", help="FASTA file (.gz is fine, '-' reads from a pipe)")
    p.add_argument("--version", action="version", version=f"BABAPPAlign {__version__}")
    p.add_argument("--cite", action="store_true", help="print the reference and its BibTeX entry")

    common = p.add_argument_group("common options")
    common.add_argument("--mode", choices=["auto", "protein", "codon"], default="auto",
                        help="default: auto, which tells protein from coding DNA")
    common.add_argument("-o", "--output", metavar="FILE",
                        help="write the main result here instead ('-' prints it); in codon mode that is the codon alignment")
    common.add_argument("--format", choices=list(EXTENSIONS), default="fasta", help="output format (default: fasta)")
    common.add_argument("--refine", action="store_true",
                        help="more accurate, takes two to three times as long: align every sequence a second time")
    common.add_argument("--html", action="store_true", help="also write a web page that shows the alignment")
    common.add_argument("--skip-bad", action="store_true", help="leave out unusable sequences instead of stopping")
    common.add_argument("--genetic-code", type=int, default=1, metavar="N",
                        help="NCBI table for codon mode (default: 1; 2 = vertebrate mitochondrial)")

    extra = p.add_argument_group("advanced options (the defaults are the published settings)")
    extra.add_argument("--gap-open", type=float, default=-2.5, metavar="X", help="default: -2.5")
    extra.add_argument("--gap-extend", type=float, default=-0.7, metavar="X", help="default: -0.7")
    extra.add_argument("--order", choices=["upgma", "input", "random"], default="upgma",
                       help="order of joining sequences (default: upgma, as published; versions 1.x used input)")
    extra.add_argument("--seed", type=int, default=0, metavar="N", help="for --order random")
    extra.add_argument("--device", choices=["auto", "cpu", "cuda", "mps"], default="auto",
                       help="default: auto (NVIDIA GPU, then Apple GPU, then CPU)")
    extra.add_argument("--threads", type=int, metavar="N", help="CPU threads (default: all)")
    extra.add_argument("-q", "--quiet", action="store_true", help="print only errors")
    extra.add_argument("--i", dest="interactive", action="store_true", help="ask for the file and mode")
    p.add_argument("--model", help=argparse.SUPPRESS)  # accepted so that commands written for older versions still run
    return p


def _ask(args) -> None:
    while True:
        args.fasta = input("Sequence FASTA file: ").strip().strip("'\"")
        if args.fasta and Path(args.fasta).expanduser().is_file():
            break
        say(f"File not found: {args.fasta}" if args.fasta else "Please type the path of a FASTA file.")
    while True:
        mode = input(f"Mode [auto/protein/codon] (default: {args.mode}): ").strip().lower() or args.mode
        if mode in ("auto", "protein", "codon"):
            args.mode = mode
            return
        say("Please type auto, protein or codon.")


def _stem(path: Path) -> str:
    return Path(path.name[:-3]).stem if path.name.lower().endswith(".gz") else path.stem


def _targets(args, codon: bool) -> dict:
    """Where each result goes. Checked before the slow part, so a typo in a folder name costs nothing."""
    ext = EXTENSIONS[args.format]
    main = "codon" if codon else "protein"
    if args.output == "-" or (args.fasta == "-" and not args.output):
        targets = {main: "-"}
        if args.html:
            targets["html"] = Path("alignment.html")
        return targets
    if args.output:
        out = Path(args.output).expanduser()
        targets = {main: out}
        if codon:
            targets["protein"] = out.with_name(f"{out.stem}.protein{out.suffix or '.' + ext}")
        base = out.with_suffix("")
    else:
        source = Path(args.fasta).expanduser()
        base = source.with_name(_stem(source))
        targets = {"protein": base.with_name(f"{base.name}.protein.aln.{ext}")}
        if codon:
            targets["codon"] = base.with_name(f"{base.name}.codon.aln.{ext}")
    if args.html:
        targets["html"] = base.with_name(f"{base.name}.html")
    return targets


def _check_writable(targets: dict) -> None:
    from babappalign.sequences import InputProblem

    for target in targets.values():
        if target == "-":
            continue
        folder = target.parent
        if target.is_dir():
            raise InputProblem(f"The output is a folder: {target}. Give a file name, for example -o {target}/aligned.fasta")
        if not folder.is_dir():
            raise InputProblem(f"The output folder does not exist: {folder}")
        if not os.access(folder, os.W_OK):
            raise InputProblem(f"Cannot write in {folder}. Choose another place with -o.")


def run(args) -> None:
    from babappalign.sequences import count, parse_fasta, prepare, read_text

    began = time.time()
    data = prepare(*parse_fasta(read_text(args.fasta)), mode=args.mode, genetic_code=args.genetic_code,
                   skip_bad=args.skip_bad)
    targets = _targets(args, data.mode == "codon")
    _check_writable(targets)
    if not args.quiet:
        longest = max(map(len, data.proteins))
        unit = "codons" if data.mode == "codon" else "residues"
        say(f"BABAPPAlign {__version__}: {count(len(data.names))}, longest {longest} {unit}, {data.mode} mode")
    for note in data.notes:
        if not args.quiet or note.startswith("WARNING"):
            say(f"  {note}")

    from babappalign.babappalign import align_prepared
    from babappalign.babappascore import esm2_is_cached
    from babappalign.devices import resolve_device

    if args.threads:
        import torch

        torch.set_num_threads(args.threads)
    device = resolve_device(args.device)
    if not args.quiet:
        say(f"  Running on: { {'cpu': 'CPU', 'cuda': 'NVIDIA GPU', 'mps': 'Apple GPU'}.get(device.type, device.type) }")
        if len(data.names) > 1 and not esm2_is_cached():
            say("  First run: downloading the ESM-2 language model (2.5 GB, once). Later runs work offline.")
    result = align_prepared(data, args.gap_open, args.gap_extend, args.order, args.seed, device, Progress(args.quiet),
                            args.refine)

    for kind in ("protein", "codon", "html"):
        target = targets.get(kind)
        if target is None:
            continue
        if target == "-":
            sys.stdout.write(result.text(args.format, kind))
        elif kind == "html":
            title = "Alignment" if args.fasta == "-" else _stem(Path(args.fasta))
            result.save_report(target, title)
        else:
            result.save(target, args.format, kind)
        if target != "-" and not args.quiet:
            what = {"protein": "Protein alignment", "codon": "Codon alignment", "html": "Report (open in a browser)"}[kind]
            say(f"  {what}: {target}")
    if not args.quiet:
        say(f"  Finished in {time.time() - began:.0f}s. If this helps your work, please cite doi:10.1093/bioinformatics/btag189")


def demo() -> None:
    here = Path("babappalign_demo")
    here.mkdir(exist_ok=True)
    for name in ("example_protein.fasta", "example_cds.fasta"):
        shutil.copyfile(DATA / name, here / name)
    say("Aligning two small examples in the folder babappalign_demo:\n")
    for name in ("example_protein.fasta", "example_cds.fasta"):
        say(f"$ babappalign babappalign_demo/{name} --html")
        run(_parser().parse_args([str(here / name), "--html"]))
        say()
    say("Open babappalign_demo/example_protein.html in a browser to look at the first one.")


def setup() -> None:
    import torch

    from babappalign.babappascore import esm2_is_cached, load_esm2
    from babappalign.weights import ensure_scorer, scorer_path

    ensure_scorer(lambda done, total, bar=Progress(): bar("Downloading BABAPPAScore", done, total))
    say(f"  BABAPPAScore is ready: {scorer_path()}")
    if not esm2_is_cached():
        say("  Downloading the ESM-2 language model (2.5 GB)...")
    load_esm2(torch.device("cpu"))
    say("  ESM-2 is ready. BABAPPAlign now works without internet.")


def doctor() -> int:
    """Report each part of the installation; the exit status is 0 only when an alignment can run."""
    import platform

    fine = True

    def line(ok, label, detail, fix=""):
        nonlocal fine
        fine = fine and bool(ok)
        say(f"  [{'ok' if ok else '!!'}] {label:<14} {detail}" + (f"\n       -> {fix}" if fix and not ok else ""))

    say(f"BABAPPAlign {__version__}")
    line(sys.version_info >= (3, 9), "Python", f"{platform.python_version()} on {platform.system()} {platform.machine()}")
    try:
        import scipy
        import torch
        import transformers

        from babappalign.babappascore import esm2_is_cached
        from babappalign.devices import best_available_device
        from babappalign.weights import get_cache_dir, scorer_is_ready, scorer_path

        line(True, "Libraries", f"torch {torch.__version__}, transformers {transformers.__version__}, scipy {scipy.__version__}")
        line(True, "Device", str(best_available_device()))
        line(scorer_is_ready(), "BABAPPAScore", str(scorer_path()), "run: babappalign setup")
        line(esm2_is_cached(), "ESM-2", "in the Hugging Face cache" if esm2_is_cached() else "not downloaded yet (2.5 GB)",
             "run: babappalign setup")
        free = shutil.disk_usage(get_cache_dir()).free / 1e9
        line(free > 4 or esm2_is_cached(), "Disk", f"{free:.0f} GB free", "ESM-2 needs about 3 GB")
    except ImportError as exc:
        line(False, "Libraries", str(exc), "reinstall with: pip install --upgrade babappalign")
    say("Everything is ready." if fine else "Follow the arrows above, then run babappalign doctor again.")
    return 0 if fine else 1


def main() -> None:
    from babappalign.sequences import InputProblem
    from babappalign.weights import DownloadProblem

    words = sys.argv[1:]
    try:
        if words and words[0] in ("demo", "setup", "doctor", "gui") and not Path(words[0]).exists():
            if words[0] == "gui":
                from babappalign.gui import main as gui

                gui(words[1:])
            elif words[0] == "doctor":
                raise SystemExit(doctor())
            else:
                {"demo": demo, "setup": setup}[words[0]]()
            return
        parser = _parser()
        args = parser.parse_args(words)
        if args.cite:
            print(f"{CITATION}\n\n{BIBTEX}")
            return
        if args.interactive:
            _ask(args)
        elif args.fasta is None:
            parser.print_help()
            raise SystemExit(2)
        if args.model:
            say("Note: --model is no longer needed; the published BABAPPAScore weights are always used.")
        run(args)
    except (InputProblem, DownloadProblem) as exc:
        raise SystemExit(f"\nbabappalign: {exc}")
    except KeyboardInterrupt:
        raise SystemExit("\nStopped.")
    except BrokenPipeError:
        os.dup2(os.open(os.devnull, os.O_WRONLY), sys.stdout.fileno())
        raise SystemExit(1)


def score() -> None:
    from babappalign.babappascore import cli

    cli()


if __name__ == "__main__":
    main()
