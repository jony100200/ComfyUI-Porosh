"""Download only the published small detector, with exact size and SHA-384 verification."""
from pathlib import Path
from urllib.request import urlopen
import hashlib
import shutil

base = "https://storage.openvinotoolkit.org/repositories/open_model_zoo/2023.0/models_bin/1/face-detection-retail-0004/FP32/"
target = Path(__file__).parent / "models"
FILES = {
    "xml": (105340, "1933e7a49baafaf809c4d4c89d6380f018cccdd3be9f96360bc5de3f3008412fbb262236e06fddb3ecdbb5a6a990d010"),
    "bin": (2352984, "a2b4fa6dc07a37fb70d3ff11c207e19c167d45b6db5392e7e759b924df8ce16dbcdb8edff682c38820cc2e54bf6fdabf"),
}
def valid(path, size, digest):
    return path.is_file() and path.stat().st_size == size and hashlib.sha384(path.read_bytes()).hexdigest() == digest

def main():
    target.mkdir(exist_ok=True)
    for ext, (size, digest) in FILES.items():
        name = "face-detection-retail-0004." + ext
        dest = target / name
        if valid(dest, size, digest):
            print("Verified existing:", dest)
            continue
        temp = dest.with_suffix(dest.suffix + ".partial")
        try:
            with urlopen(base + name, timeout=30) as response, temp.open("wb") as out:
                payload = response.read(size + 1)
                out.write(payload)
            if not valid(temp, size, digest):
                raise RuntimeError("Detector download failed integrity validation: " + name)
            temp.replace(dest)
            print("Verified:", dest)
        finally:
            temp.unlink(missing_ok=True)
if __name__ == "__main__":
    main()
