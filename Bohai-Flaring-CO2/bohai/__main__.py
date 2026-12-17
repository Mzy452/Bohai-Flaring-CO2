import argparse
import json
import platform
from importlib.metadata import version
from pathlib import Path

from . import CRS, SEED
from .analysis import analyse
from .fetch import verify


def main():
    parser = argparse.ArgumentParser(
        description="Reproduce the Bohai offshore flaring analysis"
    )
    parser.add_argument("--data-dir", type=Path, default=Path("data"))
    parser.add_argument("--output-dir", type=Path, default=Path("outputs"))
    parser.add_argument("--no-figures", action="store_true")
    args = parser.parse_args()
    if args.output_dir.resolve().is_relative_to(args.data_dir.resolve()):
        parser.error("Output must be outside the input data directory")
    hashes = verify(args.data_dir)
    platforms, tables = analyse(args.data_dir)
    dest = args.output_dir / "tables"
    dest.mkdir(parents=True, exist_ok=True)
    for name, frame in tables.items():
        frame.to_csv(dest / f"{name}.csv", index=False, float_format="%.12g")
    print(tables["table2_summary"].T.to_string(header=False))
    if not args.no_figures:
        from .figures import draw

        draw(platforms, tables, args.output_dir / "figures")
    packages = [
        "pandas",
        "numpy",
        "scipy",
        "geopandas",
        "shapely",
        "pyproj",
        "pypdf",
        "pyogrio",
        "openpyxl",
    ]
    if not args.no_figures:
        packages.extend(["matplotlib", "cartopy"])
    record = {
        "inputs": hashes,
        "python": platform.python_version(),
        "packages": {p: version(p) for p in packages},
        "crs": CRS,
        "seed": SEED,
        "bootstrap": 5000,
        "draws": 200000,
        "figures": not args.no_figures,
        "tables": list(tables),
    }
    if hashes != verify(args.data_dir):
        raise RuntimeError("Source data changed during analysis")
    (args.output_dir / "run.json").write_text(
        json.dumps(record, indent=2) + "\n", encoding="utf-8"
    )


if __name__ == "__main__":
    main()
