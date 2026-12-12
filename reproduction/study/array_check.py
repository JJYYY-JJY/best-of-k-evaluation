"""Compare an NPZ to the recorded container or each uncompressed NPY member."""
import hashlib
from zipfile import ZipFile, BadZipFile


def sha(path):
    with path.open("rb") as stream:
        return hashlib.file_digest(stream, "sha256").hexdigest()


def _compare(path, spec):
    if sha(path) == spec["sha256"]:
        return
    # ZIP compression may differ across platforms. Verify all payloads instead.
    with ZipFile(path) as z:
        if sorted(z.namelist()) == sorted(spec["npy"]) and all(
            hashlib.sha256(z.read(k)).hexdigest() == h for k, h in spec["npy"].items()
        ):
            return
    raise ValueError(f"Array mismatch in {path.name}")


def verify_npz(path, spec):
    try:
        _compare(path, spec)
    except BadZipFile as exc:
        raise ValueError(f"Invalid ZIP data for {path.name}") from exc
