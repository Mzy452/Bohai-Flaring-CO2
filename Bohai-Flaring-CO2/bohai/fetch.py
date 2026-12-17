import argparse
import hashlib
import json
import ssl
import time
from http.client import IncompleteRead
from pathlib import Path
from urllib.request import Request, urlopen

import certifi

MANIFEST = Path(__file__).with_name("sources.json")


def verify(data, download=False):
    sources = json.loads(MANIFEST.read_text(encoding="utf-8"))
    hashes = {}
    for relative, item in sources.items():
        path = data / relative
        if not path.is_file() and not download:
            raise FileNotFoundError(
                f"{path} is missing. Run python -m bohai.fetch or supply the original file."
            )
        if path.is_file():
            content = path.read_bytes()
        else:
            print(f"Fetching {relative}", flush=True)
            request = Request(
                item["url"], headers={"User-Agent": "Bohai-Flaring-CO2/1.0"}
            )
            context = ssl.create_default_context()
            context.load_verify_locations(cafile=certifi.where())
            for attempt in range(3):
                try:
                    with urlopen(request, timeout=90, context=context) as response:
                        content = response.read()
                    break
                except (IncompleteRead, OSError):
                    if attempt == 2:
                        raise
                    time.sleep(2**attempt)
        digest = hashlib.sha256(content).hexdigest()
        if digest not in {item["sha256"], item.get("alternate_sha256")}:
            raise ValueError(
                f"Checksum mismatch for {relative}. Expected {item['sha256']}, received {digest}."
            )
        if not path.is_file():
            path.parent.mkdir(parents=True, exist_ok=True)
            with path.open("xb") as stream:
                stream.write(content)
        hashes[relative] = digest
    return hashes


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--data-dir", type=Path, default=Path("data"))
    args = parser.parse_args()
    print(f"Verified {len(verify(args.data_dir, download=True))} input files.")
