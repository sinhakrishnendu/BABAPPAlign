"""The command, the Python function and the browser page, with small stand-ins for the two neural networks."""

import json
import re
import subprocess
import sys
import threading
import time
import urllib.error
import urllib.request

import pytest
import torch

import babappalign
from babappalign import babappascore, cli, weights
from babappalign.sequences import parse_fasta


@pytest.fixture(autouse=True)
def small_networks(monkeypatch, tmp_path):
    letters = torch.randn(26, 1280, generator=torch.Generator().manual_seed(0))
    monkeypatch.setenv("BABAPPALIGN_CACHE", str(tmp_path / "cache"))
    monkeypatch.setattr(babappascore, "embed_sequence", lambda s, d: torch.stack([letters[ord(c) - 65] for c in s]))
    monkeypatch.setattr(babappascore, "esm2_is_cached", lambda: True)
    monkeypatch.setattr(babappascore, "safe_load_model",
                        lambda *a: lambda x, y: torch.nn.functional.cosine_similarity(x, y) * 8 - 2)
    monkeypatch.setattr(weights, "ensure_scorer", lambda *a: None)


def run(monkeypatch, *words):
    monkeypatch.setattr(sys, "argv", ["babappalign", *map(str, words)])
    cli.main()


PROTEINS = ">a\nMKVLAAGWTRE\n>b\nMKVLGWTRE\n>c\nMKVAAGWTRE\n"
CODING = ">a\nATGAAAGTTTGGCGTTAA\n>b\nATGAAATGGCGTTAA\n"


def test_starts_without_loading_pytorch():
    code = "import sys, babappalign.cli; assert 'torch' not in sys.modules"
    subprocess.run([sys.executable, "-c", code], check=True)
    out = subprocess.run([sys.executable, "-m", "babappalign", "--version"], capture_output=True, text=True, check=True)
    assert babappalign.__version__ in out.stdout


def test_protein_file(monkeypatch, tmp_path):
    (tmp_path / "x.fasta").write_text(PROTEINS)
    run(monkeypatch, tmp_path / "x.fasta", "--html")
    names, rows = parse_fasta((tmp_path / "x.protein.aln.fasta").read_text())
    assert names == ["a", "b", "c"] and len({len(r) for r in rows}) == 1
    assert [r.replace("-", "") for r in rows] == parse_fasta(PROTEINS)[1]
    assert "MKVLAAGWTRE" in (tmp_path / "x.html").read_text()


def test_coding_file(monkeypatch, tmp_path):
    (tmp_path / "x.fasta").write_text(CODING)
    run(monkeypatch, tmp_path / "x.fasta")
    names, rows = parse_fasta((tmp_path / "x.codon.aln.fasta").read_text())
    assert [r.replace("-", "") for r in rows] == ["ATGAAAGTTTGGCGT", "ATGAAATGGCGT"]
    assert (tmp_path / "x.protein.aln.fasta").is_file()


def test_refine(monkeypatch, tmp_path):
    (tmp_path / "x.fasta").write_text(PROTEINS)
    run(monkeypatch, tmp_path / "x.fasta", "--refine")
    _, rows = parse_fasta((tmp_path / "x.protein.aln.fasta").read_text())
    assert [r.replace("-", "") for r in rows] == parse_fasta(PROTEINS)[1]
    steps = []
    babappalign.align(PROTEINS, refine=True, progress=lambda *step: steps.append(step))
    assert steps[-1][1] == steps[-1][2] == 5


def test_output_choices(monkeypatch, tmp_path, capsys):
    (tmp_path / "x.fasta").write_text(PROTEINS)
    run(monkeypatch, tmp_path / "x.fasta", "-o", "-", "--format", "phylip", "--model", "babappascore")
    assert capsys.readouterr().out.startswith(" 3 ")
    with pytest.raises(SystemExit, match="folder does not exist"):
        run(monkeypatch, tmp_path / "x.fasta", "-o", tmp_path / "missing" / "y.fasta")
    with pytest.raises(SystemExit, match="File not found"):
        run(monkeypatch, tmp_path / "nothing.fasta")


def test_python_function(tmp_path):
    by_text, by_dict = babappalign.align(PROTEINS), babappalign.align(dict(zip(*parse_fasta(PROTEINS))))
    assert list(by_text) == list(by_dict) and len(by_text) == 3
    coding = babappalign.align(CODING)
    assert coding.rows is coding.codon and coding.save(tmp_path / "c.nex", "nexus").read_text().startswith("#NEXUS")


def test_embeddings_are_cached_and_damaged_files_are_replaced(monkeypatch):
    calls, original = [], babappascore.embed_sequence
    monkeypatch.setattr(babappascore, "embed_sequence", lambda s, d: calls.append(s) or original(s, d))
    first = babappascore.embed_all(["MKV", "MKL"], "cpu")
    assert torch.equal(first[0], babappascore.embed_all(["MKV"], "cpu")[0]) and len(calls) == 2
    for f in weights.get_cache_dir("embeddings").glob("*.npy"):
        f.write_bytes(b"broken")
    assert torch.equal(first[1], babappascore.embed_all(["MKL"], "cpu")[0]) and len(calls) == 3


def test_scorer_download_is_checked(monkeypatch, tmp_path):
    monkeypatch.undo()
    monkeypatch.setenv("BABAPPALIGN_CACHE", str(tmp_path))
    (tmp_path / "bad.pt").write_bytes(b"not the weights")
    monkeypatch.setattr(weights, "SCORER_URLS", ((tmp_path / "bad.pt").as_uri(),))
    with pytest.raises(weights.DownloadProblem, match="checksum"):
        weights.ensure_scorer()
    assert not weights.scorer_path().exists() and not list((tmp_path / "models").iterdir())


def test_long_sequences_use_the_published_windows():
    assert babappascore._window_starts(1022) == [0]
    assert babappascore._window_starts(1023) == [0, 1]
    assert babappascore._window_starts(3000) == [0, 894, 1788, 1978]


def test_browser_page():
    from babappalign.gui import make_server

    server, address = make_server()
    threading.Thread(target=server.serve_forever, daemon=True).start()
    root, key = address.split("?key=")
    try:
        with pytest.raises(urllib.error.HTTPError, match="403"):
            urllib.request.urlopen(root)
        assert b"Coding DNA" in urllib.request.urlopen(address).read()

        def align(fasta):
            body = json.dumps({"fasta": fasta, "title": "<b>"}).encode()
            urllib.request.urlopen(f"{root}align?key={key}", body)
            for _ in range(200):
                state = json.load(urllib.request.urlopen(f"{root}state?key={key}"))
                if state["status"] != "running":
                    return state
                time.sleep(0.05)

        assert "FASTA" in align("nonsense")["message"]
        assert align(PROTEINS)["status"] == "finished"
        page = urllib.request.urlopen(f"{root}result?key={key}").read().decode()
        assert "MKVLAAGWTRE" in page and "<b>" not in re.sub(r"<script>.*</script>", "", page, flags=re.S)
    finally:
        server.shutdown()
