"""Versioned public inputs. A partial download never replaces a verified file."""

import hashlib
from pathlib import Path
from tempfile import NamedTemporaryFile
from urllib.request import urlopen


DATA_URL = "https://archive.ics.uci.edu/static/public/228/sms+spam+collection.zip"
ZIP_SHA = "1587ea43e58e82b14ff1f5425c88e17f8496bfcdb67a583dbff9eefaf9963ce3"
DATA_SHA = "7d039a24a6083ed9ef0f806ebad56bbb976e3aeb8de05669173bfdc4996c239d"
MODEL = "google/bert_uncased_L-2_H-128_A-2"
REVISION = "30b0a37ccaaa32f332884b96992754e246e48c5f"
MODEL_FILES = {
    "config.json": "508e1f01aae55d73355cbdd82609be2f43ba5a0d3428837adbe56cf8391f8b39",
    "vocab.txt": "07eced375cec144d27c900241f3e339478dec958f92fddbc551f295c992038a3",
    "model.safetensors": "7fb69ad9f6866d8983183c930e33828f326470bf6ad8bbb2ad4ed957a92e9414",
}
MINI_MODEL = "google/bert_uncased_L-4_H-256_A-4"
MINI_REVISION = "387825ce42dbb39b87911cdf8e383ee3b25184f8"
MINI_FILES = {
    "config.json": "61716a972c73e9cc1d6f1165e27e577c1f4012a3cc480e431f427a78d5071ece",
    "vocab.txt": MODEL_FILES["vocab.txt"],
    "pytorch_model.bin": "01671831dfec6818302153919efbfd6ee4ad91dd9fba7f3649bdd6cb7b0f16e4",
}


def verified_file(path: Path, url: str, digest: str) -> Path:
    if path.is_file() and hashlib.sha256(path.read_bytes()).hexdigest() == digest:
        return path
    path.parent.mkdir(parents=True, exist_ok=True)
    with NamedTemporaryFile(dir=path.parent, delete=False) as tmp:
        temp_path = Path(tmp.name)
    try:
        checksum = hashlib.sha256()
        with urlopen(url, timeout=60) as response, temp_path.open("wb") as target:
            while chunk := response.read(1 << 20):
                target.write(chunk)
                checksum.update(chunk)
        if checksum.hexdigest() != digest:
            raise ValueError(f"Checksum mismatch for {path.name}")
        temp_path.replace(path)
    finally:
        temp_path.unlink(missing_ok=True)
    return path


def corpus_asset(cache: Path) -> Path:
    return verified_file(cache / "uci-sms.zip", DATA_URL, ZIP_SHA)


def model_assets(cache: Path, *, mini=False) -> Path:
    model, revision, files = (MINI_MODEL, MINI_REVISION, MINI_FILES) if mini else (MODEL, REVISION, MODEL_FILES)
    directory = cache / revision
    for name, digest in files.items():
        url = f"https://huggingface.co/{model}/resolve/{revision}/{name}"
        verified_file(directory / name, url, digest)
    return directory
