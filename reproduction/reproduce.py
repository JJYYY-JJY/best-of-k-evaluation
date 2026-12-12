"""Portable stage driver. Planning is the default. See DRIVER.md for data roles."""
import argparse
import csv
from dataclasses import dataclass
import hashlib
from importlib.util import find_spec
import json
import os
from pathlib import Path
import shutil
import subprocess
import sys

from study.array_check import verify_npz


ROOT = Path(__file__).resolve().parent
STUDY = ROOT / "study"


@dataclass(frozen=True)
class Stage:
    script: str
    deps: tuple = ()  # positional arguments, in study script order
    libs: tuple = ()
    outputs: tuple = ()


WEAVER = ("weaver", "validate")
BOTH = ("transfer", *WEAVER)
CAPPED = (*BOTH, "hard")
FRESH = ("prospective_curves.csv", "prospective_estimators.csv", "prospective_summary.csv")
STAGES = {
    "validate": Stage("validate", outputs=("frontiers.json", "words.json")),
    "weaver": Stage("fetch", outputs=("manifest.json",)),
    "replay": Stage("replay", WEAVER, outputs=("summary.csv", "decisions.csv")),
    "depth": Stage("depth", WEAVER, outputs=("fresh_summary.csv", "raw.csv")),
    "paired": Stage("paired", WEAVER, outputs=("paired.csv", "pairs_summary.csv")),
    "coderm": Stage("code_data", outputs=("coderm.tar.gz", "coderm-labels")),
    "transfer": Stage("transfer", ("coderm", *WEAVER),
                      outputs=("code_manifest.csv", "code_summary.csv", "tie_summary.csv")),
    "hard": Stage("hard_study", BOTH, outputs=("capped_cells.csv", "capped_summary.csv")),
    "blocks": Stage("verify_blocks", CAPPED, outputs=("thresholds.csv", "block_summary.csv")),
    "sharp": Stage("sharp", CAPPED, outputs=("sharp.csv", "pilot.csv", "mirror.csv")),
    "point": Stage("point_diagnostics", BOTH,
                   outputs=("vote_certificates.json", "pointwise_summary.csv", "ballot_summary.csv")),
    "controls": Stage("controls", (*CAPPED, "point"),
                      outputs=("enhanced_summary.csv", "certified_votes.json", "vote_brackets.csv")),
    "words": Stage("word_study", BOTH, ("word_law",), ("word_cells.csv", "witnesses")),
    "identity": Stage("identity", (*BOTH, "words"), ("word_law", "crossword"),
                      ("witness_check.csv", "observed_summary.csv")),
    "collision": Stage("collision", (*BOTH, "words"), outputs=("collision_cells.csv", "collision_summary.csv", "witness.json", "witness_proof.json")),
    "grouped": Stage("grouped", ("controls","fresh"), outputs=("policies.csv", "policy_summary.csv", "stress.csv")),
    "matched": Stage("matched", (*BOTH, "words", "identity", "fresh", "grouped"),
                      outputs=("matched.csv", "matched_summary.csv", "conditional_validation.csv",
                               "estimation.csv", "pilot_comparison.csv", "learned_rule.csv")),
    "visits": Stage("visits", (*BOTH, "identity", "matched"),
                    outputs=("order_all_visits.csv", "order_summary.csv")),
    "finite": Stage("finite", outputs=("common_depth.csv", "common_certificates.json")),
    "affine": Stage("affine", ("fresh",),
                    outputs=("affine.csv", "affine_certificates.json", "affine_fresh.csv")),
    "mixed": Stage("mixed", outputs=("mixed.csv", "mixed_certificates.json")),
    "disclosure": Stage("disclosure", (*BOTH, "identity", "matched"), ("weak",),
                        ("disclosure.csv", "disclosure_summary.csv")),
    "likelihood": Stage("likelihood", ("weaver", "identity", "disclosure"),
                        outputs=("likelihood.json",)),
    "prefix": Stage("prefix_sensitivity", (*BOTH, "fresh", "grouped"),
                    outputs=("prefix_sensitivity_cells.csv", "prefix_sensitivity_draws.csv",
                             "prefix_sensitivity_summary.csv")),
    "mixeval": Stage("mixed_transfer", (*BOTH, "fresh", "finite", "affine", "mixed", "prefix"),
                     outputs=("mixed_transfer.csv", "mixed_transfer_summary.csv")),
    "merged": Stage("merged", (*BOTH, "fresh", "finite", "affine", "mixed", "mixeval"),
                    ("merge",), ("merged.csv", "merged_summary.csv")),
    "cancel": Stage("cancellation", (*BOTH, "fresh", "merged"), ("merge",),
                    ("balanced.json", "balanced.csv", "balanced_summary.csv")),
    "skip": Stage("skip", (*BOTH, "fresh", "merged"), ("merge",),
                  ("skip.csv", "skip_summary.csv", "skip_certificate.json")),
    "top": Stage("topskip", (*BOTH, "fresh", "merged", "skip"), ("merge",),
                 ("top.csv", "top_summary.csv", "top_certificate.json")),
    "shrink": Stage("shrinkage", ("mixeval", "merged", "top"),
                    outputs=("shrinkage.csv", "shrinkage_cells.csv", "regret.csv")),
    "third": Stage("constructive", (*BOTH, "fresh", "grouped", "mixeval", "top", "shrink"),
                   ("merge",), ("third.csv", "third_cells.csv", "third_summary.csv")),
    "fresh": Stage("replay_logits", outputs=FRESH),
    "gpu": Stage("prospective", outputs=FRESH),
}
ARCHIVE = ("replay", "depth", "paired", "blocks", "sharp", "controls")
GROUPS = {"archive": ARCHIVE, "paper": (*ARCHIVE, "identity", "collision", "fresh",
                                       "grouped", "matched", "visits", "finite", "affine",
                                       "mixed", "disclosure", "likelihood", "prefix",
                                       "mixeval", "merged", "cancel", "skip", "top", "shrink", "third")}
# Only these outputs are passed to other stages. The source scripts require
# byte-exact JSON/CSV serialization at the first three boundaries.
FROZEN = {
    "validate": ("frontiers.json",),
    "weaver": ("manifest.json",),
    "transfer": ("code_manifest.csv",),
    "hard": ("capped_cells.csv",),
    "point": ("vote_certificates.json",),
    "words": ("word_cells.csv", "witnesses"),
    "controls": ("enhanced_cells.csv",),
    "fresh": ("prospective_estimators.csv", "prospective_curves.csv"),
}
DIGESTS = {
    "validate": "6c91b917ad74e311a3ef905406d03fa57fe1afbedcab0e590288beaa72995aa6",
    "weaver": "15c47e692a66adb74391a5b2e66addbef84a39c421f69837ddaa2e891ba67556",
    "transfer": "c127f9e95f446b061761c5a932d74527f05267909ed22bd72e40044fc8964143",
}


def resolve(targets, frozen):
    """Return topological order. A frozen node cuts off its own dependencies."""
    order = []

    def visit(name):
        if name in GROUPS:
            for target in GROUPS[name]:
                visit(target)
            return
        if name not in STAGES:
            raise ValueError(f"Unknown stage {name!r}")
        if name not in order:
            if name not in frozen:
                for dep in STAGES[name].deps:
                    visit(dep)
            order.append(name)

    for name in targets:
        visit(name)
    unused = set(frozen).difference(order)
    if unused:
        raise ValueError(f"Unused frozen stage(s) {sorted(unused)}")
    return order


def _path(s):
    return Path(s).expanduser().resolve()


def _require(path, directory=False):
    valid = path.is_dir() if directory else path.is_file()
    if not valid:
        raise ValueError(f"Missing {'directory' if directory else 'file'} {path}")
    return path


def _sha(path, expected):
    with _require(path).open("rb") as stream:
        digest = hashlib.file_digest(stream, "sha256").hexdigest()
    if digest != expected:
        raise ValueError(f"SHA-256 mismatch for {path.name}: {digest}, expected {expected}")


def _json(path):
    return json.loads(_require(path).read_text(encoding="utf-8"))


def _boundary(name, folder):
    for entry in FROZEN[name]:
        _require(folder / entry, entry == "witnesses")
    first = folder / FROZEN[name][0]
    if name in DIGESTS:
        if not (name == 'weaver' and hashlib.sha256(first.read_bytes()).hexdigest() ==
                '14bdb0d43bffbdad8669736a0474b842eb0b5bb2f74a00e79e47f6633b64e890'):
            _sha(first, DIGESTS[name])
    if name == "weaver":
        for panel in _json(first):
            _require(folder / (panel + ".npz"))
    if name == "transfer":
        expected = _json(STUDY / "code_arrays.json")
        with first.open(newline="", encoding="utf-8") as f:
            names = [row["cell"] + ".npz" for row in csv.DictReader(f)]
        if sorted(names) != sorted(expected) or len(names) != 24:
            raise ValueError("Expected 24 CodeRM panels")
        for filename in names:
            verify_npz(_require(folder / filename), expected[filename])
    if name == "words":
        witness = _json(folder / "witnesses" / "w001.json")
        if not witness.get("exact", {}).get("plan", {}).get("basis"):
            raise ValueError("The downstream examples require the exact w001 witness. Use the bundled search records.")


def _check_labels(folder, spec):
    for key, meta in spec["labels"].items():
        data = _json(folder / (key + ".json"))
        raw = json.dumps(data["labels"], separators=(",", ":")).encode()
        if (data["path"] != meta["path"] or data["sha"] != meta["sha"]
                or hashlib.sha256(raw).hexdigest() != meta["label_sha256"]):
            raise ValueError(f"Incorrect compact labels for {key}")


def _check_logits(folder):
    entries = _json(ROOT / "tables/auxiliary.json")["fresh"]
    if len(entries) != 4:
        raise ValueError("Expected four saved logit archives")
    for name, spec in entries.items():
        verify_npz(_require(folder / name), spec)


def _gpu_inputs(args):
    config = _json(STUDY / "prospective_sources.json")
    if not args.model_root:
        raise ValueError("gpu requires --model-root or MODEL_ROOT (local checkpoints)")
    for name, model in config["models"].items():
        for part in model["files"]:
            path = _require(args.model_root / name / part["file"])
            if path.stat().st_size != part["size"]:
                raise ValueError(f"Wrong model file size for {path.name}")
    if args.qa_root:
        for key, spec in config["datasets"].items():
            _sha(args.qa_root / key / spec["file"], spec["sha256"])
    elif not args.allow_download:
        raise ValueError("Provide --qa-root or QA_ROOT, or permit QA download explicitly")


def _needs_download(name, args):
    return (name == "weaver" or (name == "coderm" and not args.labels)
            or (name == "gpu" and not args.qa_root))


def _preflight(order, args):
    if sys.version_info < (3, 11):
        raise ValueError("Use Python 3.11 or newer")
    run = [k for k in order if k not in args.frozen]
    if args.work.resolve().is_relative_to(STUDY.resolve()):
        raise ValueError("Choose a work directory outside study/")
    if run:
        shim = _require(STUDY / "logging_api.py").read_text(encoding="utf-8")
        if "PORTABLE = True" not in shim:
            raise ValueError("Install the bundled progress adapter as study/logging_api.py")
    packages = set()
    for name in order:
        if name in args.frozen:
            _boundary(name, args.frozen[name])
            if name == "fresh" and any(s in run for s in ("matched", "affine", "prefix", "mixeval", "merged", "cancel", "skip", "top", "third")):
                _check_logits(args.frozen[name])
            continue
        if _needs_download(name, args) and not args.allow_download:
            raise ValueError(f"{name} would access the network. Supply local inputs or --allow-download")
        spec = STAGES[name]
        _require(STUDY / (spec.script + ".py"))
        if os.path.lexists(args.work / name):
            raise ValueError(f"Stage directory already exists: {args.work / name}. Choose a new --work")
        packages.add("numpy")
        if name not in ("weaver", "coderm"):
            packages.add("scipy")
        for lib in spec.libs:
            _require(STUDY / (lib + ".cpp"))
            if not shutil.which("c++"):
                raise ValueError("The native analysis stages need c++ on PATH with C++17 and __int128")
        if name == "weaver":
            _require(STUDY / "sources.json")
            packages.add("pyarrow")
        if name == "coderm":
            if not args.coderm:
                raise ValueError("Provide the original --coderm FILE or use --frozen transfer=DIR")
            meta = _json(STUDY / "code_sources.json")
            _sha(args.coderm, meta["archive_sha256"])
            if args.labels:
                _check_labels(args.labels, meta)
        if name in ("fresh", "gpu"):
            for config in ("primary_rule.json", "prospective_sources.json"):
                _require(STUDY / config)
            if name == "fresh":
                if not args.logits:
                    raise ValueError("fresh requires --logits DIR with the four saved NPZs")
                _check_logits(args.logits)
            else:
                _gpu_inputs(args)
                packages.update(("torch", "transformers", "accelerate", "pyarrow", "huggingface_hub"))
    missing = sorted(key for key in packages if find_spec(key) is None)
    if missing:
        raise ValueError("Missing Python packages: " + ", ".join(missing))


def _environment(name, args):
    env = os.environ.copy()
    threads = "2" if name=="gpu" else "1"
    env.update(OPENBLAS_NUM_THREADS="1", MKL_NUM_THREADS=threads, OMP_NUM_THREADS=threads,
               HF_HUB_DISABLE_IMPLICIT_TOKEN="1", HF_HUB_DISABLE_TELEMETRY="1",
               HF_HUB_DISABLE_XET="1", HF_HUB_DISABLE_PROGRESS_BARS="1",
               TOKENIZERS_PARALLELISM="false")
    if not _needs_download(name, args):
        env.update(HF_HUB_OFFLINE="1", TRANSFORMERS_OFFLINE="1")
    if name == "gpu":
        env["MODEL_ROOT"] = str(args.model_root)
        env["HF_HOME"] = str(args.work / "gpu" / "hub")
        if args.qa_root:
            env["QA_ROOT"] = str(args.qa_root)
        else:
            env.pop("QA_ROOT", None)
            env.pop("HF_HUB_OFFLINE", None)
            env.pop("TRANSFORMERS_OFFLINE", None)
    return env


def _execute(name, inputs, args):
    spec = STAGES[name]
    cwd = args.work / name
    cwd.mkdir(parents=True, exist_ok=False)
    out = cwd / "out"
    out.mkdir()
    extra = []
    if name in ("fresh", "gpu"):
        (cwd / "study").mkdir()
        for file in ("primary_rule.json", "prospective_sources.json"):
            shutil.copyfile(STUDY / file, cwd / "study" / file)
        if name == "fresh":
            extra.append(args.logits)
    if name == "coderm":
        archive = out / "coderm.tar.gz"
        try:
            archive.symlink_to(args.coderm)
        except OSError:
            shutil.copyfile(args.coderm, archive)
        if args.labels:
            dest = out / "coderm-labels"
            dest.mkdir()
            for key in _json(STUDY / "code_sources.json")["labels"]:
                shutil.copyfile(args.labels / (key + ".json"), dest / (key + ".json"))
            _check_labels(dest, _json(STUDY / "code_sources.json"))
            # No acquisition script needed. The transfer stage rechecks the labels.
            return out
        extra.append(out)
    env = _environment(name, args)
    with (cwd / "stage.log").open("x", encoding="utf-8") as log:
        def call(command):
            print("Starting", name, "->", log.name, flush=True)
            subprocess.run(command, cwd=cwd, env=env, stdout=log, stderr=subprocess.STDOUT,
                           check=True, shell=False)
        for lib in spec.libs:
            mode = "-dynamiclib" if sys.platform == "darwin" else "-shared"
            call(["c++", "-std=c++17", "-O3", "-fPIC", mode,
                  str(STUDY / (lib + ".cpp")), "-o", str(out / (lib + ".so"))])
        paths = [inputs[dep] for dep in spec.deps] + extra
        # Ignore PYTHONPATH and PYTHONOPTIMIZE, keep study imports local, leave
        # packaged sources untouched. All scripts and argument roles are fixed.
        call([sys.executable, "-E", "-B", "-u", str(STUDY / (spec.script+".py")),
              *map(str, paths)])
    for file in spec.outputs:
        _require(out / file, file in ("witnesses", "coderm-labels"))
    return out


def _parse(argv):
    parser = argparse.ArgumentParser(description=__doc__, allow_abbrev=False)
    parser.add_argument("targets", nargs="*", help=", ".join([*STAGES, *GROUPS]))
    mode = parser.add_mutually_exclusive_group()
    mode.add_argument("--plan", action="store_true", help="print stage order only (default)")
    mode.add_argument("--check", action="store_true", help="offline input checks, no stages")
    mode.add_argument("--run", action="store_true", help="execute explicitly named targets")
    parser.add_argument("--work", type=_path, default=ROOT / "build")
    parser.add_argument("--frozen", metavar="STAGE=DIR", action="append", default=[],
                        help="reuse one stage's output directory, repeatable")
    parser.add_argument("--bundled", action="store_true",
                        help="use the supplied numeric inputs, design certificates and word proposals")
    parser.add_argument("--local-inputs", type=_path, metavar="DIR",
                        help="directory created by prepare_inputs.py for CodeRM and QA")
    parser.add_argument("--coderm", type=_path, metavar="FILE", help="original CodeRM tar.gz")
    parser.add_argument("--labels", type=_path, metavar="DIR", help="compact CodeRM labels")
    parser.add_argument("--logits", type=_path, metavar="DIR", help="saved logits for fresh")
    parser.add_argument("--model-root", type=_path, default=os.getenv("MODEL_ROOT") or None)
    parser.add_argument("--qa-root", type=_path, default=os.getenv("QA_ROOT") or None)
    parser.add_argument("--allow-download", action="store_true",
                        help="permit explicit source stages to fetch missing input classes")
    args = parser.parse_args(argv)
    if args.run and not args.targets:
        parser.error("Name at least one stage to run")
    frozen = {}
    for pair in args.frozen:
        key, sep, folder = pair.partition("=")
        if not sep or key not in FROZEN or key in frozen or not folder:
            parser.error("Use a distinct STAGE=DIR from " + ", ".join(FROZEN))
        frozen[key] = _path(folder)
    if args.local_inputs and not args.bundled:
        parser.error("--local-inputs requires --bundled")
    if args.bundled:
        local = args.local_inputs or (ROOT.parent.parent / "local-inputs")
        required = set(resolve(args.targets or ["paper", "gpu"], frozen))
        choices = {"weaver": "weaver", "validate": "designs", "transfer": "code", "words": "words"}
        for key, path in reversed(list(choices.items())):
            if key in required and key not in frozen:
                frozen[key] = (local if key == "transfer" else ROOT / "inputs") / path
                required = set(resolve(args.targets or ['paper', 'gpu'], frozen))
        if not args.logits:
            args.logits = local / "logits"
    args.frozen = frozen
    return args


def main(argv=None):
    args = _parse(argv)
    order = resolve(args.targets or ["paper", "gpu"], args.frozen)
    for name in order:
        spec = STAGES[name]
        if name in args.frozen:
            print(f"{name:10} frozen {args.frozen[name]}")
            continue
        deps = ", ".join(spec.deps) or "none"
        action = spec.script + ".py"
        if name == "coderm" and args.labels:
            action = "stage verified local labels"
        extras = (" [build " + ", ".join(spec.libs) + "]") if spec.libs else ""
        if _needs_download(name, args):
            extras += " [download permitted]" if args.allow_download else " [download blocked]"
        print(f"{name:10} {action} <- {deps}{extras} -> {args.work / name / 'out'}")
    if not (args.run or args.check):
        return {}
    try:
        _preflight(order, args)
    except (ValueError, FileNotFoundError) as error:
        if args.bundled and ("transfer" in order or "fresh" in order):
            raise ValueError(f"{error}. For local data, see prepare_inputs.py and DRIVER.md.") from error
        raise
    if all(name in args.frozen for name in order):
        print("All targets are frozen. No stage will be computed. See DRIVER.md for rebuild commands.")
    if args.check:
        print("Preflight passed. No stage executed.")
        return {}
    results = {}
    needed = {k for name in order if name not in args.frozen for k in STAGES[name].deps}
    for name in order:
        if name in args.frozen:
            results[name] = args.frozen[name]
        else:
            result = _execute(name, results, args)
            if name in needed and name in FROZEN:
                _boundary(name, result)
            results[name] = result
            (result.parent / "complete.json").write_text(
                json.dumps(dict(stage=name, python=sys.version.split()[0],
                                dependencies=list(STAGES[name].deps)), indent=2) + "\n",
                encoding="utf-8")
    return results


def replay_logits(source, work):
    """Run only the four-file verified CPU replay and return its output directory."""
    return main(["--run", "fresh", "--logits", os.fspath(source),
                 "--work", os.fspath(work)])["fresh"]


if __name__ == "__main__":
    try:
        main()
    except (OSError, ValueError, KeyError, subprocess.CalledProcessError) as exc:
        sys.exit(f"Reproduction stopped: {exc}")
