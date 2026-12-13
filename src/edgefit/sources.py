"""Resolve model inputs from a local path or an opt-in URL.

Network access is denied by default. Callers must pass ``allow_download=True``
explicitly, and a SHA-256 may be pinned for provenance. Downloads are streamed
with a hard size cap and written to a cache directory.
"""
import hashlib
import ipaddress
import os
import re
import socket
import tempfile
import urllib.parse
import urllib.request
from dataclasses import dataclass
from pathlib import Path
from typing import Optional

DEFAULT_MAX_BYTES = 2 * 1024 ** 3  # 2 GiB
_CHUNK = 1024 * 256
_KINDS = {
    ".onnx": "onnx",
    ".pt": "torch",
    ".pth": "torch",
    ".safetensors": "safetensors",
    ".ckpt": "torch",
    ".tflite": "tflite",
    ".keras": "keras",
    ".h5": "keras",
    ".pb": "tf",
}


class SourceError(Exception):
    pass


@dataclass
class ModelSource:
    origin: str
    path: Path
    sha256: str
    size_bytes: int
    kind: str
    downloaded: bool = False

    def as_dict(self) -> dict:
        return {
            "origin": self.origin,
            "path": str(self.path),
            "sha256": self.sha256,
            "size_bytes": self.size_bytes,
            "kind": self.kind,
            "downloaded": self.downloaded,
        }


def detect_kind(path) -> str:
    p = Path(path)
    suffix = p.suffix.lower()
    if suffix in _KINDS:
        return _KINDS[suffix]
    # ONNX archives and extensionless files: sniff the protobuf header for "onnx".
    try:
        head = p.read_bytes()[:64]
        if b"onnx" in head.lower():
            return "onnx"
    except OSError:
        pass
    return "unknown"


def sha256_file(path) -> str:
    h = hashlib.sha256()
    with open(path, "rb") as fh:
        for chunk in iter(lambda: fh.read(_CHUNK), b""):
            h.update(chunk)
    return h.hexdigest()


def _reject_private_host(host: str) -> None:
    if not host:
        raise SourceError("URL has no host")
    if host.lower() in {"localhost", "localhost.localdomain"}:
        raise SourceError(f"Refusing to download from private host: {host}")
    try:
        infos = socket.getaddrinfo(host, None)
    except OSError as e:
        raise SourceError(f"Cannot resolve host '{host}': {e}")
    for info in infos:
        addr = info[4][0]
        try:
            ip = ipaddress.ip_address(addr)
        except ValueError:
            continue
        if ip.is_private or ip.is_loopback or ip.is_link_local or ip.is_reserved:
            raise SourceError(f"Refusing to download from private address: {addr}")


def _safe_filename(url: str) -> str:
    name = Path(urllib.parse.urlparse(url).path).name or "model.onnx"
    name = re.sub(r"[^A-Za-z0-9._-]", "_", name)
    return name or "model.onnx"


class _SafeRedirectHandler(urllib.request.HTTPRedirectHandler):
    """Re-validate every redirect hop so a public URL cannot pivot to a private host."""

    max_redirections = 5

    def redirect_request(self, req, fp, code, msg, headers, newurl):
        parsed = urllib.parse.urlparse(newurl)
        if parsed.scheme != "https":
            raise SourceError("Refusing redirect to a non-https URL")
        _reject_private_host(parsed.hostname or "")
        return super().redirect_request(req, fp, code, msg, headers, newurl)


def _opener():
    return urllib.request.build_opener(_SafeRedirectHandler())


def _download(url: str, dest: Path, max_bytes: int, timeout: float = 30.0) -> int:
    parsed = urllib.parse.urlparse(url)
    if parsed.scheme != "https":
        raise SourceError("Only https:// downloads are allowed")
    _reject_private_host(parsed.hostname or "")
    req = urllib.request.Request(url, headers={"User-Agent": "edgefit/quantizer"})
    total = 0
    try:
        with _opener().open(req, timeout=timeout) as resp:
            declared = resp.headers.get("Content-Length")
            if declared and int(declared) > max_bytes:
                raise SourceError(f"Download exceeds max size ({declared} > {max_bytes} bytes)")
            with open(dest, "wb") as fh:
                while True:
                    chunk = resp.read(_CHUNK)
                    if not chunk:
                        break
                    total += len(chunk)
                    if total > max_bytes:
                        raise SourceError(f"Download exceeded max size of {max_bytes} bytes")
                    fh.write(chunk)
    except SourceError:
        dest.unlink(missing_ok=True)
        raise
    except Exception as e:  # network and HTTP errors
        dest.unlink(missing_ok=True)
        raise SourceError(f"Download failed: {e}")
    return total


def resolve_source(
    source: str,
    allow_download: bool = False,
    expected_sha256: Optional[str] = None,
    max_bytes: int = DEFAULT_MAX_BYTES,
    cache_dir: Optional[str] = None,
    timeout: float = 30.0,
) -> ModelSource:
    """Return a :class:`ModelSource` for a local path or an explicitly allowed URL."""
    source = str(source)
    if not source:
        raise SourceError("Empty model source")
    parsed = urllib.parse.urlparse(source)
    if parsed.scheme in ("http", "https"):
        if not allow_download:
            raise SourceError(
                "URL input requires --allow-download (network egress is denied by default)"
            )
        origin = source
        dest_dir = Path(cache_dir) if cache_dir else Path(
            os.environ.get("XDG_CACHE_HOME", Path.home() / ".cache")
        ) / "edgefit" / "models"
        dest_dir.mkdir(parents=True, exist_ok=True)
        dest = dest_dir / _safe_filename(source)
        size = _download(source, dest, max_bytes, timeout)
        digest = sha256_file(dest)
        if expected_sha256 and digest.lower() != expected_sha256.lower():
            dest.unlink(missing_ok=True)
            raise SourceError(
                f"SHA-256 mismatch for {source}: expected {expected_sha256}, got {digest}"
            )
        return ModelSource(origin, dest, digest, size, detect_kind(dest), downloaded=True)

    p = Path(source).expanduser()
    if not p.is_file():
        raise SourceError(f"File not found: {source}")
    size = p.stat().st_size
    if size > max_bytes:
        raise SourceError(f"File exceeds max size ({size} > {max_bytes} bytes)")
    digest = sha256_file(p)
    if expected_sha256 and digest.lower() != expected_sha256.lower():
        raise SourceError(f"SHA-256 mismatch for {source}: expected {expected_sha256}, got {digest}")
    return ModelSource(str(p), p.resolve(), digest, size, detect_kind(p), downloaded=False)


def ensure_onnx(src: ModelSource, output_dir: Optional[str] = None) -> Path:
    """Convert known formats to ONNX. v0.1 supports native ONNX only."""
    if src.kind == "onnx":
        return src.path
    raise SourceError(
        f"Format '{src.kind}' is not converted in this release; provide an ONNX file. "
        "PyTorch/TFLite import is planned for quantizer 0.4."
    )


def temporary_artifact(suffix: str = ".onnx") -> Path:
    fd, name = tempfile.mkstemp(prefix="edgefit-", suffix=suffix)
    os.close(fd)
    return Path(name)
