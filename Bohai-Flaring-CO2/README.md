# Bohai Sea offshore gas flaring


Analysis code for *Attributing Satellite-Observed Gas Flaring to Offshore Infrastructure Reveals Concentrated Flaring-Related CO₂ Emissions in the Bohai Sea*.

This repository links World Bank flare sites to fixed platform footprints, aggregates flared gas by attribution unit (AU), estimates flaring-related CO₂, and compares site volumes with a Sentinel-2 inventory. The study period is 2012–2025. The independent comparison covers 2016–2024.

## Run the analysis

Use Python 3.12 in a new virtual environment. Run these commands from the repository root.

```sh
python -m venv .venv
```

Activate the environment with `.\.venv\Scripts\Activate.ps1` in Windows PowerShell or `source .venv/bin/activate` in Bash. Then run

```sh
python -m pip install -r requirements.txt
python -m bohai.fetch
python -m bohai
python -m unittest discover -s tests -v
```

The download command verifies the seven input files against [the SHA-256 manifest](bohai/sources.json). It skips existing files after verification and stops on unrecognised content. If a host is inaccessible, place the original file at its manifest path under `data/` and rerun the command. All input files stay outside version control.

For an existing data directory, use `python -m bohai --data-dir /path/to/data --output-dir /path/to/results`. The directories must be separate. Use `--no-figures` to reproduce all numerical tables without fetching basemap features. Cartopy caches [Natural Earth](https://www.naturalearthdata.com/) 1:10m land and coastline layers on first use. A repeated run replaces files with the same output names. Use a separate output directory for each input version.

Please cite the original data providers when using their data. Their terms apply separately to each source.
