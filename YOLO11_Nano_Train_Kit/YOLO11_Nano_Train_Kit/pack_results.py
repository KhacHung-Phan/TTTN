"""Package selected metrics/plots without copying the dataset."""

import argparse
from pathlib import Path
from zipfile import ZIP_DEFLATED, ZipFile


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--run", required=True)
    parser.add_argument("--include-weights", action="store_true")
    parser.add_argument("--nano-dir", default=None, help="Optional directory of Nano benchmark logs")
    args = parser.parse_args()
    run = Path(args.run).resolve()
    if not (run / "results.csv").is_file():
        raise FileNotFoundError("No results.csv found. Pass the exact completed train run directory.")
    output = run.parent / f"{run.name}_send_back.zip"
    allowed = {".json", ".yaml", ".csv", ".png", ".txt", ".log"}
    with ZipFile(output, "w", ZIP_DEFLATED) as bundle:
        for path in sorted(run.iterdir()):
            if path.is_file() and path.suffix in allowed:
                bundle.write(path, arcname=f"{run.name}/{path.name}")
        evaluation = run / "evaluation"
        if evaluation.is_dir():
            for path in sorted(evaluation.rglob("*")):
                if path.is_file() and path.suffix in allowed:
                    bundle.write(path, arcname=f"{run.name}/{path.relative_to(run)}")
        if args.include_weights:
            weights = run / "weights" / "best.pt"
            if weights.is_file():
                bundle.write(weights, arcname=f"{run.name}/weights/best.pt")
        if args.nano_dir:
            nano = Path(args.nano_dir).resolve()
            for path in sorted(nano.iterdir()):
                if path.is_file() and path.suffix in allowed:
                    bundle.write(path, arcname=f"nano_benchmark/{path.name}")
    print("Send this file back:", output)


if __name__ == "__main__":
    main()
