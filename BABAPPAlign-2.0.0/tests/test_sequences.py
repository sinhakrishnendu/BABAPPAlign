import gzip

import pytest

from babappalign.sequences import (
    GENETIC_CODES, InputProblem, codon_alignment, codon_table, format_alignment, parse_fasta, prepare, read_text,
)


def test_reads_windows_files_and_gzip(tmp_path):
    text = b"\xef\xbb\xbf>a first\r\nMK V\r\nLA\r\n\r\n>b\r\nMKV\r\n"
    (tmp_path / "x.fa").write_bytes(text)
    (tmp_path / "x.fa.gz").write_bytes(gzip.compress(text))
    for name in ("x.fa", "x.fa.gz"):
        assert parse_fasta(read_text(tmp_path / name)) == (["a", "b"], ["MKVLA", "MKV"])


@pytest.mark.parametrize("text", ["", "MKV\n", "\n\n"])
def test_rejects_what_is_not_fasta(text):
    with pytest.raises(InputProblem):
        parse_fasta(text)


def test_repeated_names_become_unique():
    data = prepare(["s", "s", "s_2", "s"], ["MKW", "MKF", "MKL", "MKI"])
    assert data.names == ["s", "s_3", "s_2", "s_4"] and len(set(data.names)) == 4
    assert data.proteins == ["MKW", "MKF", "MKL", "MKI"]


def test_protein_cleaning():
    data = prepare(["a", "b"], ["mk-v.lw*", "MK*VLW"])
    assert data.proteins == ["MKVLW", "MKXVLW"]
    assert any("Gap" in n for n in data.notes) and any("replaced by X" in n for n in data.notes)


def test_mode_is_detected():
    assert prepare(["a", "b"], ["ATGGCGTTA", "ATGGCGTTG"]).mode == "codon"
    assert prepare(["a", "b"], ["MKVLAAGW", "MKVLSAGW"]).mode == "protein"
    assert any(n.startswith("WARNING") for n in prepare(["a"], ["ATGGCG"], mode="protein").notes)


def test_all_problems_are_listed_and_can_be_skipped():
    names, seqs = ["ok", "frame", "stop", "letters", "none"], ["ATGAAA", "ATGA", "ATGTAAATG", "ATGQQQ", ""]
    with pytest.raises(InputProblem) as error:
        prepare(names, seqs, mode="codon")
    for name in names[1:]:
        assert f"{name}:" in str(error.value)
    assert prepare(names, seqs, mode="codon", skip_bad=True).names == ["ok"]


def test_final_stop_and_genetic_codes():
    data = prepare(["a"], ["ATGTGGTAA"], mode="codon")
    assert (data.proteins, data.cds) == (["MW"], ["ATGTGG"])
    with pytest.raises(InputProblem):
        prepare(["a"], ["ATGTGATGG"], mode="codon")
    assert prepare(["a"], ["ATGTGATGG"], mode="codon", genetic_code=2).proteins == ["MWW"]
    with pytest.raises(InputProblem):
        codon_table(99)


def test_genetic_codes_match_biopython():
    tables = pytest.importorskip("Bio.Data.CodonTable").unambiguous_dna_by_id
    for number in GENETIC_CODES:
        for codon, aa in codon_table(number).items():
            assert aa == ("*" if codon in tables[number].stop_codons else tables[number].forward_table[codon])


def test_codons_go_back_under_the_protein():
    assert codon_alignment("M-W", "ATGTGG") == "ATG---TGG"


def test_formats():
    names, rows = ["a", "long_name"], ["MK-V" * 20, "MKLV" * 20]
    assert parse_fasta(format_alignment(names, rows)) == (names, rows)
    assert format_alignment(names, rows, "phylip").splitlines()[:2] == [" 2 80", "a          " + rows[0]]
    assert format_alignment(names, rows, "clustal").startswith("CLUSTAL")
    assert "ntax=2 nchar=80" in format_alignment(names, rows, "nexus")
