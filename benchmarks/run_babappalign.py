"""Align a random sample of benchmark families with the BABAPPAlign engine (real ESM-2, real scorer).

Families are visited in a fixed random order, leaving out those estimated to take longer than --cap seconds on a
4-core CPU. The run can be stopped and started again; finished families are skipped.
"""
import argparse, json, random, time
from pathlib import Path

import torch

p = argparse.ArgumentParser()
p.add_argument("--data", required=True)      # folder with in/ and ref/
p.add_argument("--out", required=True)
p.add_argument("--cap", type=float, default=60)
p.add_argument("--seconds", type=float, default=1e9)
p.add_argument("--only", nargs="*")
p.add_argument("--variants", nargs="+", default=["upgma"])
a = p.parse_args()
from babappalign import babappascore as S, engine as E
from babappalign.sequences import parse_fasta, format_alignment

out = Path(a.out); out.mkdir(parents=True, exist_ok=True)
cpu = torch.device("cpu"); model = S.safe_load_model(None, cpu); began = time.time()
families = sorted(f.name for f in (Path(a.data) / "in").iterdir())
random.Random(2026).shuffle(families)
VARIANTS = {"upgma": dict(order="upgma"), "input": dict(order="input"),
            "codon_gaps": dict(order="upgma", gap_open=3 * E.GAP_OPEN, gap_extend=3 * E.GAP_EXTEND),
            "refine": dict(refine=True)}
for fam in a.only or families:
    if time.time() - began > a.seconds: break
    names, seqs = parse_fasta((Path(a.data) / "in" / fam).read_text())
    seqs = [s.upper() for s in seqs]; L = [len(s) for s in seqs]
    cost = sum(max(L[:k]) * 1.1 * L[k] for k in range(1, len(L))) * 23e-6 + sum(L) * 3.5e-3
    todo = [v for v in a.variants if not (out / f"{fam}.{v}.json").exists()]
    if cost > a.cap and not a.only or not todo: continue
    t = time.time(); emb = S.embed_all(seqs, cpu); t_emb = time.time() - t
    for name in todo:
        t = time.time(); spent = [0.0]
        def score(x, y):
            u = time.time(); m = S.batched_score(model, x, y, cpu); spent[0] += time.time() - u; return m
        rows = E.write_rows(E.progressive_alignment(emb, score, **VARIANTS[name]), seqs)
        (out / f"{fam}.{name}.fasta").write_text(format_alignment(names, rows))
        (out / f"{fam}.{name}.json").write_text(json.dumps(dict(
            n=len(seqs), max_len=max(L), embed_s=t_emb, align_s=time.time() - t, scoring_s=spent[0])))
print("finished", len(list(out.glob("*.json"))), "runs", flush=True)
