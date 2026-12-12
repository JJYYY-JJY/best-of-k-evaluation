"""Standalone progress adapter for the study scripts. No persistence or network."""
import sys
from contextlib import contextmanager

PORTABLE = True


class _Progress:
    def __init__(self, phase, total, unit, **options):
        self.name, self.total, self.current = phase, total, 0
        print(f"[{phase}] {total} {unit}", file=sys.stderr, flush=True)

    def step(self, value, **metrics):
        self.current = value
        if value == self.total:
            print(f"[{self.name}] {value}/{self.total}", file=sys.stderr, flush=True)

    def row(self, table, **values):
        # The scientific scripts write their own tables and print summaries.
        pass

    @contextmanager
    def phase(self, name, **options):
        yield _Progress(name, **options)


class _Logger:
    progress = staticmethod(_Progress)


# Legacy import name used by the unmodified scripts. This is a local object.
events = _Logger()
