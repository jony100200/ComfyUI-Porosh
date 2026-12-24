"""Small immutable safetensors cache. No model loading, global RAM cache or pickle."""
from contextlib import contextmanager
import json
import os
from pathlib import Path
import tempfile

if __package__:
    from ..core.tensor_validation import validate_cpu_values
    from .reference_manifest import require_digest
else:
    from core.tensor_validation import validate_cpu_values
    from ReferenceLibrary.reference_manifest import require_digest

MAX_HEADER = 16 * 1024
DEFAULT_ENTRY_BYTES = 128 * 1024**2
DEFAULT_TOTAL_BYTES = 2 * 1024**3
MAX_ENTRIES = 4096


class CacheUnavailable(RuntimeError):
    """A valid result may proceed uncached if storage is full or busy."""


@contextmanager
def _writer_lock(root):
    # OS locks release on process exit; no stale lock-directory recovery needed.
    with (root / '.writer.lock').open('a+b') as f:
        if os.fstat(f.fileno()).st_size == 0:
            f.write(b'0')
            f.flush()
        f.seek(0)
        if os.name == 'nt':
            import msvcrt
            lock = lambda: msvcrt.locking(f.fileno(), msvcrt.LK_NBLCK, 1)
            unlock = lambda: msvcrt.locking(f.fileno(), msvcrt.LK_UNLCK, 1)
        else:
            import fcntl
            lock = lambda: fcntl.flock(f, fcntl.LOCK_EX | fcntl.LOCK_NB)
            unlock = lambda: fcntl.flock(f, fcntl.LOCK_UN)
        try:
            lock()
        except OSError as exc:
            raise CacheUnavailable('Cache writer busy') from exc
        try:
            yield
        finally:
            f.seek(0)
            unlock()


class TensorCache:
    """Caller owns CPU tensors. Bound committed bytes; one temporary entry is allowed."""

    def __init__(self, root, max_entry_bytes=DEFAULT_ENTRY_BYTES,
                 max_total_bytes=DEFAULT_TOTAL_BYTES):
        if type(max_entry_bytes) is not int or not 1 <= max_entry_bytes <= DEFAULT_ENTRY_BYTES:
            raise ValueError("Invalid cache entry budget")
        if type(max_total_bytes) is not int or max_total_bytes < max_entry_bytes:
            raise ValueError('Invalid total cache budget')
        self.max_total_bytes = max_total_bytes
        self.root = Path(root).resolve()
        self.root.mkdir(parents=True, exist_ok=True)
        self.max_entry_bytes = max_entry_bytes

    def _path(self, key):
        return self.root / (require_digest(key) + ".safetensors")

    def _check_tensor(self, tensor, *, metadata_tensor=False):
        import torch
        if (not isinstance(tensor, torch.Tensor) or tensor.device.type != "cpu"
                or tensor.layout != torch.strided or tensor.is_nested
                or tensor.dtype not in ((torch.float16, torch.bfloat16, torch.float32,
                                         torch.int64, torch.int32, torch.int16, torch.uint8, torch.bool)
                                        if metadata_tensor else (torch.float16, torch.bfloat16, torch.float32))
                or not 1 <= tensor.ndim <= 5 or tensor.numel() == 0):
            raise ValueError("Expected a nonempty CPU floating-point tensor")
        if tensor.numel() * tensor.element_size() > self.max_entry_bytes:
            raise ValueError("Tensor exceeds cache entry budget")
        if not tensor.is_contiguous():
            raise ValueError("Caller must supply contiguous storage")
        validate_cpu_values(tensor)

    def _open_checked(self, key):
        path = self._path(key)
        if path.is_symlink():
            raise ValueError("Symlink cache entry refused")
        try:
            with path.open("rb") as f:
                size = os.fstat(f.fileno()).st_size
                prefix = f.read(8)
                if len(prefix) != 8:
                    raise ValueError("Truncated cache header")
                header = int.from_bytes(prefix, "little")
                if not 2 <= header <= MAX_HEADER or size > self.max_entry_bytes + MAX_HEADER + 8:
                    raise ValueError("Cache file exceeds budget or invalid header")
        except FileNotFoundError:
            return None
        return path

    def get(self, key):
        from safetensors import safe_open
        path = self._open_checked(key)
        if path is None:
            return None
        with safe_open(str(path), framework="pt", device="cpu") as f:
            if f.metadata() != {"porosh_cache": "1", "key": key} or list(f.keys()) != ["value"]:
                raise ValueError("Invalid cache entry metadata")
            tensor = f.get_tensor("value")
            self._check_tensor(tensor)
            return tensor

    def get_bundle(self, key):
        """Read one bounded atomic bundle. No pickle or arbitrary object loading."""
        from safetensors import safe_open
        path = self._open_checked(key)
        if path is None:
            return None
        with safe_open(str(path), framework="pt", device="cpu") as f:
            meta = f.metadata() or {}
            keys = list(f.keys())
            if (set(meta) != {"porosh_cache", "key", "structure"}
                    or meta["porosh_cache"] != "2" or meta["key"] != key
                    or not 1 <= len(keys) <= 32):
                raise ValueError("Invalid bundle metadata")
            tensors = {name: f.get_tensor(name) for name in keys}
            self._check_bundle(tensors)
            return json.loads(meta["structure"]), tensors

    def _check_bundle(self, tensors):
        if not 1 <= len(tensors) <= 32:
            raise ValueError("Invalid bundle tensor count")
        total = 0
        for name, tensor in tensors.items():
            if not isinstance(name, str) or not name.isascii() or not name.isalnum() or len(name) > 32:
                raise ValueError("Invalid tensor name")
            self._check_tensor(tensor, metadata_tensor=True)
            total += tensor.numel() * tensor.element_size()
            if total > self.max_entry_bytes:
                raise ValueError("Bundle exceeds entry budget")

    def put_bundle(self, key, structure, tensors):
        self._check_bundle(tensors)
        raw = json.dumps(structure, separators=(",", ":"), ensure_ascii=True, allow_nan=False)
        if len(raw) > MAX_HEADER // 2:
            raise ValueError("Bundle structure exceeds header budget")
        with _writer_lock(self.root):
            return self._publish(key, tensors,
                {"porosh_cache": "2", "key": key, "structure": raw}, self.get_bundle)

    def _usage(self):
        count = total = 0
        with os.scandir(self.root) as entries:
            for entry in entries:
                if not entry.name.endswith('.safetensors'):
                    continue
                try:
                    require_digest(entry.name[:-12])
                except ValueError:
                    continue
                if not entry.is_file(follow_symlinks=False):
                    raise ValueError('Invalid cache directory entry')
                count += 1
                total += entry.stat(follow_symlinks=False).st_size
                if count >= MAX_ENTRIES or total > self.max_total_bytes:
                    raise CacheUnavailable('Cache capacity reached')
        return total

    def put(self, key, tensor):
        self._check_tensor(tensor)
        with _writer_lock(self.root):
            return self._publish(key, {"value": tensor},
                                 {"porosh_cache": "1", "key": key}, self.get)

    def _publish(self, key, tensors, metadata, reader):
        from safetensors.torch import save_file
        path = self._path(key)
        if path.exists() or path.is_symlink():
            reader(key)
            return False
        used = self._usage()
        fd, tmp = tempfile.mkstemp(prefix=".porosh-", suffix=".tmp", dir=self.root)
        os.close(fd)
        try:
            save_file({name: tensor.detach() for name, tensor in tensors.items()}, tmp,
                      metadata=metadata)
            with open(tmp, "rb") as f:
                if int.from_bytes(f.read(8), "little") > MAX_HEADER:
                    raise ValueError("Cache header exceeds budget")
            if used + os.path.getsize(tmp) > self.max_total_bytes:
                raise CacheUnavailable('Cache byte budget reached')
            with open(tmp, "rb+") as f:
                f.flush()
                os.fsync(f.fileno())
            try:
                # Atomic no-overwrite publication on the same filesystem.
                os.link(tmp, path)
            except FileExistsError:
                reader(key)
                return False
            except OSError as exc:
                # Windows rename is atomic and refuses existing destinations.
                # Some local filesystems support rename but not hard links.
                if os.name != "nt":
                    raise CacheUnavailable("Cache publication unavailable") from exc
                try:
                    os.rename(tmp, path)
                except FileExistsError:
                    reader(key)
                    return False
                except OSError as rename_error:
                    raise CacheUnavailable("Cache publication unavailable") from rename_error
            return True
        finally:
            Path(tmp).unlink(missing_ok=True)

    def get_or_encode(self, key, encode):
        """Sequential cache reuse. Callback must produce a contiguous CPU tensor.

        On a race, use the already-published entry; no global lock or GPU owner.
        """
        cached = self.get(key)
        if cached is not None:
            return cached, True
        tensor = encode()
        try:
            if self.put(key, tensor):
                return tensor, False
        except CacheUnavailable:
            return tensor, False
        cached = self.get(key)
        if cached is None:
            raise RuntimeError("Cache entry disappeared during publication")
        return cached, True
