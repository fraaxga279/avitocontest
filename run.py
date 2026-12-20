import argparse
import os
import subprocess
import sys
from pathlib import Path
from tempfile import TemporaryDirectory

SRC = Path(__file__).resolve().parent / "src"


def run(raw, output):
    output.mkdir(parents=True, exist_ok=False)
    env = dict(os.environ, VECLIB_MAXIMUM_THREADS="1", PYTHONHASHSEED="42")
    with TemporaryDirectory(dir=output) as cache:

        def stage(script, *args):
            print(script.name, flush=True)
            subprocess.run(
                [sys.executable, "-u", script, *args], cwd=cache, env=env, check=True
            )

        stage(SRC / "prepare.py", raw)
        stage(SRC / "train.py")
        stage(SRC / "network.py")
        stage(SRC / "corrections.py")
        stage(SRC / "lexical.py")
        stage(SRC / "session.py")
        stage(SRC / "predict.py", raw, output)
        stage(
            raw / "pack_submission.py",
            output / "submission.csv",
            "--candidates",
            raw / "test.csv.gz",
            "--output",
            output / "submission-top10.txt",
        )


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--data", type=Path, default=Path("data"))
    parser.add_argument("--output", type=Path, default=Path("output"))
    args = parser.parse_args()
    run(args.data.resolve(), args.output.resolve())
