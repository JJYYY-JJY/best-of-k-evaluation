"""Resume a completed GPU capture without repeating inference."""
import json
from array_check import verify_npz
from pathlib import Path
import shutil
import sys
from logging_api import events
import prospective_analysis

SAVED = json.loads((Path(__file__).resolve().parents[1] / "tables/auxiliary.json").read_bytes())["fresh"]


def main(source):
    stage = events.progress(phase='verify', total=len(SAVED), unit='arrays', interval=0)
    root = Path('out')
    root.mkdir(exist_ok=True)
    for i, (name, spec) in enumerate(SAVED.items(), 1):
        p = source/name
        verify_npz(p, spec)
        print('VERIFIED', name)
        if p.resolve() != (root/name).resolve():
            shutil.copyfile(p,root/name)
        stage.step(i)
    with stage.phase('evaluate',total=16,unit='configurations') as log:
        prospective_analysis.run(root,log)


if __name__ == '__main__':
    main(Path(sys.argv[1]))
