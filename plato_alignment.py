"""Bounded closed-form alignment for already token-aligned encoder states.

No tokenizer conversion, model downloads, or implied image/video quality parity.
Calibration is offline; runtime applies a single affine transform.
"""
from dataclasses import dataclass
import math

if __package__:
    from .reference_contract import EncoderIdentity
else:
    from reference_contract import EncoderIdentity

MAX_WORK_BYTES = 256 * 1024**2
MAX_ROWS = 262144
MAX_DIM = 8192


def _check_identity(donor, target):
    if not isinstance(donor, EncoderIdentity) or not isinstance(target, EncoderIdentity):
        raise ValueError("Explicit donor and target identities required")


def _matrix(x):
    import torch
    if (not isinstance(x, torch.Tensor) or x.ndim != 2 or x.device.type != "cpu"
            or x.layout != torch.strided or x.is_nested
            or x.dtype not in (torch.float16, torch.bfloat16, torch.float32, torch.float64)
            or not 2 <= x.shape[0] <= MAX_ROWS or not 1 <= x.shape[1] <= MAX_DIM):
        raise ValueError("Expected bounded paired CPU hidden-state rows")
    return x


def _finite(t):
    import torch
    if not torch.isfinite(t).all().item():
        raise ValueError("Nonfinite alignment values")


@dataclass(frozen=True, slots=True)
class AlignmentMap:
    donor: EncoderIdentity
    target: EncoderIdentity
    weight: object
    bias: object
    token_contract: str

    def __post_init__(self):
        import torch
        _check_identity(self.donor, self.target)
        if not isinstance(self.token_contract, str) or not 1 <= len(self.token_contract) <= 256:
            raise ValueError("Explicit token alignment contract required")
        w, b = self.weight, self.bias
        if (not isinstance(w, torch.Tensor) or not isinstance(b, torch.Tensor)
                or w.ndim != 2 or b.ndim != 1 or b.shape[0] != w.shape[1]
                or not all(1 <= n <= MAX_DIM for n in w.shape)
                or w.dtype != torch.float32 or b.dtype != torch.float32
                or w.device.type != "cpu" or b.device.type != "cpu"
                or (w.numel()+b.numel())*4 > MAX_WORK_BYTES):
            raise ValueError("Invalid alignment map")
        _finite(w)
        _finite(b)

    def apply(self, states, donor, target, token_contract):
        import torch
        if (donor != self.donor or target != self.target
                or token_contract != self.token_contract):
            raise ValueError("Alignment identity or token contract mismatch")
        if (not isinstance(states, torch.Tensor) or states.ndim < 2
                or states.ndim > 3 or states.shape[-1] != self.weight.shape[0]
                or states.device.type != "cpu" or not states.is_contiguous()
                or states.dtype not in (torch.float16, torch.bfloat16, torch.float32)):
            raise ValueError("Unsupported donor states")
        rows = states.numel() // states.shape[-1]
        if not 0 < rows <= MAX_ROWS:
            raise ValueError("Invalid donor row count")
        # Preserve FP32 outputs; callers decide any lower precision separately.
        if rows * (states.shape[-1] + self.weight.shape[1]) * 4 > MAX_WORK_BYTES:
            raise ValueError("Alignment application exceeds work budget")
        with torch.inference_mode():
            flat = states.detach().view(rows, -1)
            out = torch.empty((rows, self.weight.shape[1]), dtype=torch.float32)
            for i in range(0, rows, 256):
                chunk = flat[i:i+256].float()
                _finite(chunk)
                torch.addmm(self.bias, chunk, self.weight, out=out[i:i+256])
                _finite(out[i:i+256])
        return out.view(*states.shape[:-1], self.weight.shape[1])


def fit_alignment(source, target, donor_id, target_id, token_contract,
                  *, method="procrustes", ridge=1e-3):
    """Fit an affine map from paired, already aligned hidden-state samples.

    Dense calibration workspace is conservatively estimated; real large
    calibration requires explicit admission/profiling, not a node side effect.
    """
    import torch
    _check_identity(donor_id, target_id)
    x, y = _matrix(source), _matrix(target)
    if x.shape[0] != y.shape[0] or method not in ("procrustes", "ridge"):
        raise ValueError("Incompatible calibration inputs")
    if method == "ridge" and (not math.isfinite(ridge) or ridge <= 0):
        raise ValueError("Ridge regularization must be positive")
    n, a = x.shape
    b = y.shape[1]
    # Conservative admission estimate, not a backend allocator guarantee.
    estimated = 8 * (3*n*(a+b) + 8*a*b + 4*a*a + 4*b*b)
    if estimated > MAX_WORK_BYTES:
        raise ValueError("Calibration exceeds work budget")
    with torch.inference_mode():
        x, y = x.detach().double(), y.detach().double()
        _finite(x)
        _finite(y)
        mx, my = x.mean(0), y.mean(0)
        xc, yc = x - mx, y - my
        cross = xc.T @ yc
        if method == "ridge":
            gram = xc.T @ xc
            gram.diagonal().add_(ridge)
            w = torch.linalg.solve(gram, cross)
        else:
            u, s, vh = torch.linalg.svd(cross, full_matrices=False)
            w = u @ vh
            # Least-squares scalar for the semi-orthogonal map.
            energy = (xc @ w).square().sum()
            if energy <= 0:
                raise ValueError("Degenerate donor calibration")
            w.mul_(s.sum() / energy)
        bias = my - mx @ w
        return AlignmentMap(donor_id, target_id, w.float().contiguous(),
                            bias.float().contiguous(), token_contract)


def import_plato_key(path, expected_sha256, donor_id, target_id, token_contract,
                     expected_metadata):
    """Import the four-tensor affine key format, not LoRA or token remapping.

    The exact file digest and encoder pairing must come from an independently
    checked admission manifest. Metadata names/dimensions alone are insufficient.
    """
    from pathlib import Path
    from safetensors import safe_open
    import torch
    if __package__:
        from .reference_contract import file_digest, require_digest
    else:
        from reference_contract import file_digest, require_digest
    _check_identity(donor_id, target_id)
    require_digest(expected_sha256)
    if not isinstance(expected_metadata, dict) or not expected_metadata:
        raise ValueError("Expected upstream key metadata is required")
    path = Path(path).resolve(strict=True)
    before = path.stat()
    limit = MAX_WORK_BYTES // 2
    if before.st_size > limit:
        raise ValueError("Key file exceeds import budget")
    with path.open("rb") as f:
        header = f.read(8)
        if len(header) != 8 or not 2 <= int.from_bytes(header, "little") <= 65536:
            raise ValueError("Key header exceeds import budget")
    if file_digest(path, limit) != expected_sha256:
        raise ValueError("Key content fingerprint mismatch")
    with safe_open(str(path), framework="pt", device="cpu") as f:
        meta = f.metadata() or {}
        if (meta.get("format") != "platos_key_v1"
                or any(meta.get(k) != v for k, v in expected_metadata.items())
                or set(f.keys()) != {"R", "scale", "donor_mean", "target_mean"}):
            raise ValueError("Unsupported key format or metadata")
        # Layer selection / tokenizer alignment must be resolved before applying.
        shape = f.get_slice("R").get_shape()
        if (len(shape) != 2 or not all(1 <= n <= MAX_DIM for n in shape)
                or shape[0] * shape[1] * 8 > MAX_WORK_BYTES):
            raise ValueError("Key matrix exceeds import budget")
        expected = {"scale": [1], "donor_mean": [shape[0]], "target_mean": [shape[1]]}
        if any(f.get_slice(k).get_shape() != v for k, v in expected.items()):
            raise ValueError("Key tensor geometry mismatch")
        tensors = [f.get_tensor(k) for k in ("R", "scale", "donor_mean", "target_mean")]
        if any(t.dtype not in (torch.float16, torch.bfloat16, torch.float32) for t in tensors):
            raise ValueError("Unsupported key precision")
        for t in tensors:
            _finite(t)
        R, scale, mu_d, mu_t = tensors
        with torch.inference_mode():
            w = R.float() * scale.float()
            bias = mu_t.float() - mu_d.float() @ w
    after = path.stat()
    if (before.st_size, before.st_mtime_ns, before.st_ctime_ns, before.st_ino) != (
            after.st_size, after.st_mtime_ns, after.st_ctime_ns, after.st_ino):
        raise ValueError("Key changed during import")
    return AlignmentMap(donor_id, target_id, w.contiguous(), bias.contiguous(), token_contract)
