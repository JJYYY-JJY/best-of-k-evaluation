"""Check the frozen submission and Table 2 using only Python 3.11+."""
import csv
import hashlib
import json
from zipfile import ZipFile, BadZipFile
from pathlib import Path
import subprocess
import sys
import tarfile
from statistics import mean

ROOT = Path(__file__).resolve().parents[1]
SUPPLEMENT = ROOT / "reproduction"
ARCHIVE = "arxiv/best-of-k-main-arxiv.tar.gz"
ARCHIVE_HASH = "88b39be5eed60b061420f3bf44d7be7f87f2ec24e5d3f1676b99f8aec144dd1c"
PDF_HASH = "0181eeef25b4c391ba2ed5811d7412ba6ec1c7364b82acfcc30781b2972a4da0"
SOURCES = {"main.tex", "figs/ambiguity.pdf", "figs/objectives.pdf",
           "figs/transfer.pdf", "figs/witness.pdf"}


def require(valid, message):
    if not valid:
        raise ValueError(message)


def paper():
    """Read each source in memory. Never extract or rewrite the archive."""
    expected = SOURCES | {ARCHIVE, "main.pdf"}
    seen = set()
    for line in (ROOT / "arxiv/SHA256SUMS").read_text(encoding="utf-8").splitlines():
        digest, name = line.split("  ", 1)
        require(name in expected - seen, f"Unexpected manifest entry {name!r}")
        seen.add(name)
        path = ROOT / name
        require(path.is_file() and not path.is_symlink(), f"Missing file {name}")
        require(hashlib.sha256(path.read_bytes()).hexdigest() == digest,
                f"Checksum mismatch for {name}")
        if name == ARCHIVE:
            require(digest == ARCHIVE_HASH, "Submission archive changed")
        if name == "main.pdf":
            require(digest == PDF_HASH, "Reviewed PDF changed")
    require(seen == expected, "Incomplete paper manifest")
    with tarfile.open(ROOT / ARCHIVE, "r:gz") as archive:
        members = archive.getmembers()
        require(len(members) == len(SOURCES) and {m.name for m in members} == SOURCES,
                "Unexpected submission files")
        for member in members:
            require(member.isfile(), f"Unexpected file type for {member.name}")
            with archive.extractfile(member) as f:
                require(f.read() == (ROOT / member.name).read_bytes(),
                        f"Source differs from the submission: {member.name}")
    print("PASS frozen archive, reviewed PDF, main.tex and four figures", flush=True)


def public_inputs():
    """Reject locally reconstructed data in the distributed inputs."""
    source = SUPPLEMENT / "inputs"
    panels = json.loads((source / "weaver/manifest.json").read_bytes())
    local = json.loads((SUPPLEMENT / "tables/auxiliary.json").read_bytes())["fresh"]
    expected = {source / "weaver" / f"{name}.npz" for name in panels}
    expected.update(source / "captures" / name for name in local)
    require(len(panels) == 7 and len(local) == 4, "Unexpected input manifest")
    require(set(source.rglob("*.npz")) == expected, "Unexpected or missing public arrays")
    for name, spec in local.items():
        path = source / "captures" / name
        with ZipFile(path) as z:
            require(sorted(z.namelist()) == ["logits.npy", "verifier.npy"],
                    f"Expected only model outputs in {name}")
            for member in z.namelist():
                require(hashlib.sha256(z.read(member)).hexdigest() == spec["npy"][member],
                        f"Model output mismatch for {name}")
    print("PASS 7 Weaver panels and 4 model captures without QA answer keys")


def cells(name):
    records = {}
    with (SUPPLEMENT / "tables" / name).open(encoding="utf-8", newline="") as stream:
        for row in csv.DictReader(stream):
            key = (row["domain"], row["panel"], row["score"])
            require(key not in records, f"Duplicate configuration {key}")
            records[key] = row
    return records


def table_two():
    """For an unbiased estimate X, MSE(X/2) = (Var(X) + Delta^2) / 4."""
    top = cells("top/top.csv")
    merged = cells("merged/merged.csv")
    require(len(top) == 135 and top.keys() == merged.keys(), "Population mismatch")
    columns = []
    for domain, size in (("choice", 95), ("code", 24), ("fresh", 16)):
        keys = [k for k in top if k[0] == domain]
        require(len(keys) == size, f"Wrong configuration count for {domain}")

        def avg(data, col):
            return 1e5 * mean(float(data[k][col]) for k in keys)

        zero = avg(top, "zero")
        columns.append((zero, avg(top, "affine26"), avg(top, "shrunk"),
                        (avg(merged, "direct24") + zero) / 4,
                        (avg(merged, "two_raw") + zero) / 4,
                        (avg(top, "unbiased") + zero) / 4))
    table = (ROOT / "main.tex").read_text(encoding="utf-8").split(
        r"\label{tab:shrink}", 1)[1].split(r"\bottomrule", 1)[0]
    printed = [line.strip().removesuffix(r"\\").split("&")[1:]
               for line in table.splitlines() if line.count("&") == 3][1:]
    calculated = [[f"{x:.3f}" for x in row] for row in zip(*columns)]
    require(printed == calculated, "Table 2 disagrees with the saved configurations")
    print("PASS Table 2, all 18 entries across 135 configurations")


if __name__ == "__main__":
    if sys.version_info < (3, 11):
        sys.exit("Python 3.11 or newer is required")
    try:
        paper()
        public_inputs()
        subprocess.run([sys.executable, "-B", str(SUPPLEMENT / "quickcheck.py"),
                        "--hashes-only"], check=True)
        table_two()
    except (OSError, ValueError, BadZipFile, tarfile.TarError, subprocess.CalledProcessError) as exc:
        sys.exit(f"Verification failed: {exc}")
