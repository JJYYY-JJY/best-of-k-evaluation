"""Reconstruct private inputs outside the distribution, without running any models."""
from __future__ import annotations

import argparse
import csv
import json
from pathlib import Path
import shutil
import sys
import tempfile
from urllib.request import urlopen

from study.array_check import sha, verify_npz

ROOT = Path(__file__).resolve().parent
STUDY = ROOT / "study"
PUBLIC = ROOT / "inputs"


def source(path):
    return json.loads(path.read_text(encoding="utf-8"))


def qa(args, tmp, out):
    import numpy as np
    import pyarrow.parquet as pq
    out.mkdir()
    manifest = source(STUDY / "prospective_sources.json")
    reference = source(ROOT / "tables/auxiliary.json")["fresh"]
    for name, meta in manifest["datasets"].items():
        if args.qa_root:
            f = args.qa_root / name / meta["file"]
        else:
            f = tmp / (name + ".parquet")
            url = "https://huggingface.co/datasets/{}/resolve/{}/{}".format(
                meta["repository"], meta["revision"], meta["file"])
            with urlopen(url, timeout=120) as response, f.open("xb") as dest:
                shutil.copyfileobj(response, dest)
        if sha(f) != meta["sha256"]:
            raise ValueError(f"Unexpected test split for {name}")
        rows = pq.read_table(f, columns=["choices", "answerKey"]).to_pylist()
        if len(rows) != meta["n"]:
            raise ValueError(f"Wrong row count for {name}")
        labels = [r["choices"]["label"] for r in rows]
        if any(not 2 <= len(z) <= 5 or len(set(z)) != len(z) for z in labels):
            raise ValueError(f"Invalid choices for {name}")
        idx = [z.index(r["answerKey"]) for z, r in zip(labels, rows)]
        legal = np.arange(5)[None, :] < np.array([len(z) for z in labels])[:, None]
        y = (np.arange(5)[None, :] == np.array(idx)[:, None]).astype("<i8")
        for model in manifest["models"]:
            path = out / f"{name}_{model}.npz"
            with np.load(PUBLIC / "captures" / path.name, allow_pickle=False) as saved:
                if sorted(saved.files) != ["logits", "verifier"]:
                    raise ValueError("Expected only model outputs")
                np.savez_compressed(path, legal=legal, y=y, logits=saved["logits"],
                                    verifier=saved["verifier"])
            verify_npz(path, reference[path.name])
    print("Verified 4 local QA inputs", flush=True)


def panels(args, tmp, out):
    from study import code_data
    out.mkdir()
    raw = tmp / "coderm.tar.gz"
    if sha(args.coderm) != code_data.SOURCES["archive_sha256"]:
        raise ValueError("CodeRM execution archive checksum mismatch")
    try:
        raw.symlink_to(args.coderm.resolve())
    except OSError:
        shutil.copyfile(args.coderm, raw)
    labels = tmp / "coderm-labels"
    labels.mkdir()
    for key in code_data.SOURCES["labels"]:
        if args.labels:
            shutil.copyfile(args.labels / (key + ".json"), labels / (key + ".json"))
        code_data.compact(key, labels, fetch=not args.labels)
    rows = list(code_data.panels(tmp, out))
    ledger = out / "code_manifest.csv"
    with ledger.open("w", encoding="utf-8", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=rows[0].keys())
        writer.writeheader()
        writer.writerows(rows)
    if ledger.read_bytes() != (PUBLIC / "code/code_manifest.csv").read_bytes():
        raise ValueError("Reconstructed CodeRM manifest differs from the reference")
    for name, spec in source(STUDY / "code_arrays.json").items():
        verify_npz(out / name, spec)
    print("Verified 24 local CodeRM inputs", flush=True)


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--out", type=Path, required=True, help="new local directory")
    p.add_argument("--coderm", type=Path, help="local output.tar.gz from CodeRM")
    p.add_argument("--labels", type=Path, help="local compact annotation directory")
    p.add_argument("--qa-root", type=Path, help="local pinned test splits")
    p.add_argument("--qa-only", action="store_true", help="prepare only the four QA inputs")
    p.add_argument("--allow-download", action="store_true",
                   help="fetch missing QA and annotation sources, never execution results")
    args = p.parse_args()
    if not __debug__ or sys.version_info < (3, 11):
        p.error("Use Python 3.11+ with assertions enabled")
    if not args.qa_only and not args.coderm:
        p.error("Provide --coderm FILE or specify --qa-only")
    if args.coderm and not args.coderm.is_file():
        p.error("CodeRM execution archive does not exist")
    if not args.allow_download and (not args.qa_root or (not args.qa_only and not args.labels)):
        p.error("Offline preparation requires --qa-root and, for CodeRM, --labels")
    target = args.out.resolve()
    if target.is_relative_to(ROOT.parent) or target.exists() or args.out.is_symlink():
        p.error("Use a new directory outside the repository")
    target.parent.mkdir(parents=True, exist_ok=True)
    with tempfile.TemporaryDirectory(dir=target.parent) as work:
        tmp = Path(work)
        ready = tmp / "verified"
        ready.mkdir()
        qa(args, tmp, ready / "logits")
        if not args.qa_only:
            panels(args, tmp, ready / "code")
        ready.rename(target)
    print("Ready", target)


if __name__ == "__main__":
    main()
