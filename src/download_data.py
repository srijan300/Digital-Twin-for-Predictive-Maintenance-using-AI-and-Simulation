"""Download real NASA C-MAPSS and XJTU-SY datasets from verified public sources."""

import os
import requests

CMAPSS_BASE_URL = (
    "https://raw.githubusercontent.com/hankroark/"
    "Turbofan-Engine-Degradation/master/CMAPSSData/"
)
CMAPSS_FILES = [
    "train_FD001.txt",
    "test_FD001.txt",
    "RUL_FD001.txt",
    "train_FD003.txt",
    "test_FD003.txt",
    "RUL_FD003.txt",
]

XJTU_SY_FILES = {
    "bearing1.mat": (
        "https://data.mendeley.com/public-files/datasets/mpn45f4gxc/"
        "files/b8028638-93d9-4c82-8aa4-c3c3b5cab273/file_downloaded"
    ),
    "bearing15.mat": (
        "https://data.mendeley.com/public-files/datasets/mpn45f4gxc/"
        "files/5339c91d-3dd9-4905-98b9-cb1e8b62b1a7/file_downloaded"
    ),
}


def download_file(url: str, dest_path: str) -> None:
    """Stream a file from URL to disk if not already present."""
    if os.path.exists(dest_path) and os.path.getsize(dest_path) > 0:
        print(f"Already exists: {dest_path} ({os.path.getsize(dest_path):,} bytes)")
        return
    print(f"Downloading {url} -> {dest_path}")
    with requests.get(url, stream=True, timeout=60) as resp:
        resp.raise_for_status()
        with open(dest_path, "wb") as f:
            for chunk in resp.iter_content(chunk_size=1024 * 1024):
                if chunk:
                    f.write(chunk)
    print(f"Saved {dest_path} ({os.path.getsize(dest_path):,} bytes)")


def main() -> None:
    os.makedirs("dataset/raw/cmapss", exist_ok=True)
    os.makedirs("dataset/raw/xjtu_sy", exist_ok=True)

    for fname in CMAPSS_FILES:
        download_file(CMAPSS_BASE_URL + fname, os.path.join("dataset/raw/cmapss", fname))

    for fname, url in XJTU_SY_FILES.items():
        download_file(url, os.path.join("dataset/raw/xjtu_sy", fname))


if __name__ == "__main__":
    main()
