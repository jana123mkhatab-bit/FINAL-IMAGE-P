"""Stream individual videos/frames from remote ZIP archives via HTTP Range requests.

Allows inspecting and analyzing VideoSham, CSVTED, and DAVIS 2017 directly from
their official public URLs without downloading multi-gigabyte archives to disk.
"""

from __future__ import annotations

from contextlib import contextmanager
import io
from pathlib import Path
import tempfile
from typing import Dict, Iterator, List, Optional
import urllib.request
import zipfile

REMOTE_ARCHIVES: Dict[str, Dict[str, str]] = {
    "VideoSham": {
        "unedited_part1": "https://github.com/adobe-research/VideoSham-dataset/releases/download/v1.0/Unedited-Part1.zip",
        "unedited_part2": "https://github.com/adobe-research/VideoSham-dataset/releases/download/v1.0/Unedited-Part2.zip",
        "processed_part1": "https://github.com/adobe-research/VideoSham-dataset/releases/download/v1.0/Processed-Part1.zip",
        "processed_part2": "https://github.com/adobe-research/VideoSham-dataset/releases/download/v1.0/Processed-Part2.zip",
    },
    "CSVTED": {
        "original": "https://huggingface.co/datasets/CardiffVisualComputing/CSVTED/resolve/main/Original.zip",
        "spatial_tampering": "https://huggingface.co/datasets/CardiffVisualComputing/CSVTED/resolve/main/Spatial-Tampering.zip",
        "eop_deletion": "https://huggingface.co/datasets/CardiffVisualComputing/CSVTED/resolve/main/EOP-Frame-Deletion.zip",
        "eop_duplication": "https://huggingface.co/datasets/CardiffVisualComputing/CSVTED/resolve/main/EOP-Frame-Duplication.zip",
        "eop_insertion": "https://huggingface.co/datasets/CardiffVisualComputing/CSVTED/resolve/main/EOP-Frame-Insertion.zip",
        "frame_deletion": "https://huggingface.co/datasets/CardiffVisualComputing/CSVTED/resolve/main/Frame-Deletion.zip",
        "frame_duplication": "https://huggingface.co/datasets/CardiffVisualComputing/CSVTED/resolve/main/Frame-Duplication.zip",
        "frame_insertion": "https://huggingface.co/datasets/CardiffVisualComputing/CSVTED/resolve/main/Frame-Insertion.zip",
    },
    "DAVIS2017": {
        "trainval_480p": "https://data.vision.ee.ethz.ch/csergi/share/davis/DAVIS-2017-trainval-480p.zip",
    },
}


class HTTPRangeFile(io.RawIOBase):
    """Seekable read-only file-like object backed by HTTP Range requests."""

    def __init__(self, url: str, timeout: int = 30) -> None:
        self.url = url
        self.timeout = timeout
        self._pos = 0
        req = urllib.request.Request(url, method="HEAD", headers={"User-Agent": "Mozilla/5.0"})
        with urllib.request.urlopen(req, timeout=timeout) as resp:
            self.url = resp.geturl()  # follow redirect once (important for GitHub/HF CDN)
            length = resp.headers.get("Content-Length")
            if not length:
                raise ValueError(f"Server did not provide Content-Length for {url}")
            self._size = int(length)

    def readable(self) -> bool:
        return True

    def seekable(self) -> bool:
        return True

    def seek(self, offset: int, whence: int = io.SEEK_SET) -> int:
        if whence == io.SEEK_SET:
            new_pos = offset
        elif whence == io.SEEK_CUR:
            new_pos = self._pos + offset
        elif whence == io.SEEK_END:
            new_pos = self._size + offset
        else:
            raise ValueError(f"Invalid whence: {whence}")
        if new_pos < 0:
            raise ValueError("Negative seek position")
        self._pos = min(new_pos, self._size)
        return self._pos

    def tell(self) -> int:
        return self._pos

    def read(self, size: int = -1) -> bytes:
        if self._pos >= self._size:
            return b""
        if size is None or size < 0:
            end = self._size - 1
        else:
            end = min(self._size - 1, self._pos + size - 1)
        if end < self._pos:
            return b""

        req = urllib.request.Request(
            self.url,
            headers={
                "Range": f"bytes={self._pos}-{end}",
                "User-Agent": "Mozilla/5.0",
            },
        )
        with urllib.request.urlopen(req, timeout=self.timeout) as resp:
            data = resp.read()
        self._pos += len(data)
        return data

    def readinto(self, b: bytearray) -> int:
        data = self.read(len(b))
        n = len(data)
        b[:n] = data
        return n


def list_remote_zip_entries(
    url: str,
    extensions: Optional[set[str]] = None,
) -> List[str]:
    """List files inside a remote ZIP archive without downloading the full archive."""
    with HTTPRangeFile(url) as fh:
        with zipfile.ZipFile(fh) as zf:
            names = [
                n
                for n in zf.namelist()
                if not n.endswith("/") and "__MACOSX" not in n
            ]
    if extensions is not None:
        exts = {e.lower() for e in extensions}
        names = [n for n in names if Path(n).suffix.lower() in exts]
    return names


@contextmanager
def stream_remote_zip_member(url: str, member_name: str) -> Iterator[Path]:
    """Stream a single file from a remote ZIP into a temporary file, then delete it."""
    suffix = Path(member_name).suffix or ".bin"
    with tempfile.TemporaryDirectory() as tmp_dir:
        tmp_path = Path(tmp_dir) / (Path(member_name).name or f"streamed{suffix}")
        with HTTPRangeFile(url) as fh:
            with zipfile.ZipFile(fh) as zf:
                with zf.open(member_name) as src, tmp_path.open("wb") as dst:
                    while True:
                        chunk = src.read(1024 * 1024)
                        if not chunk:
                            break
                        dst.write(chunk)
        yield tmp_path
