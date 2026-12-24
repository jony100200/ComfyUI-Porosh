"""Bounded offline fitting and runtime projection for token-aligned encoder states."""
from dataclasses import dataclass, replace
import math

if __package__:
    from ..ReferenceLibrary.reference_manifest import EncoderIdentity
else:
    from ReferenceLibrary.reference_manifest import EncoderIdentity

MAX_WORK_BYTES = 256 * 1024**2
MAX_ROWS = 262144
MAX_DIM = 8192
MAX_PROJECTION_INPUT = 16384
MAX_LAYERS = 64


def _check_identity(donor, target):
    if not isinstance(donor, EncoderIdentity) or not isinstance(target, EncoderIdentity):
        raise ValueError("Explicit donor and target identities required")


def _matrix(x, min_rows=2):
    import torch
    if (not isinstance(x, torch.Tensor) or x.ndim != 2 or x.device.type != "cpu"
            or x.layout != torch.strided or x.is_nested
            or x.dtype not in (torch.float16, torch.bfloat16, torch.float32, torch.float64)
            or not min_rows <= x.shape[0] <= MAX_ROWS or not 1 <= x.shape[1] <= MAX_DIM):
        raise ValueError("Expected bounded paired CPU hidden-state rows")
    return x


def _finite(t):
    import torch
    # CPU: one reduction, without full-size temporary Boolean masks.
    # Keep the established accelerator path unless explicitly configured otherwise.
    if t.numel() == 0:
        return
    if t.device.type == "cpu" and t.is_floating_point():
        lo, hi = torch.aminmax(t)
        valid = (torch.isfinite(lo) & torch.isfinite(hi)).item()
    else:
        valid = torch.isfinite(t).all().item()
    if not valid:
        raise ValueError("Nonfinite alignment values")


@dataclass(frozen=True, slots=True)
class AlignmentMap:
    donor: EncoderIdentity
    target: EncoderIdentity
    weight: object
    bias: object
    token_contract: str
    flatten_layers: bool = False
    preserve_dtype: bool = False
    key_digest: str | None = None

    def __post_init__(self):
        import torch
        _check_identity(self.donor, self.target)
        if not isinstance(self.token_contract, str) or not 1 <= len(self.token_contract) <= 256:
            raise ValueError("Explicit token alignment contract required")
        w, b = self.weight, self.bias
        if (not isinstance(w, torch.Tensor) or not isinstance(b, torch.Tensor)
                or w.ndim not in (2, 3) or b.shape != w.shape[:-2] + w.shape[-1:]
                or not (1 <= w.shape[-2] <= MAX_PROJECTION_INPUT and 1 <= w.shape[-1] <= MAX_DIM)
                or (w.ndim == 3 and not 1 <= w.shape[0] <= MAX_LAYERS)
                or w.dtype != torch.float32 or b.dtype != torch.float32
                or w.device.type not in ("cpu", "cuda", "xpu") or b.device != w.device
                or (w.numel()+b.numel())*4 > MAX_WORK_BYTES):
            raise ValueError("Invalid alignment map")
        for layer in (w.unbind(0) if w.ndim == 3 else (w,)):
            _finite(layer)
        _finite(b)

    def on_device(self, device):
        """Prepare once per admitted route; reuse this instance for subsequent prompts."""
        import torch
        device = torch.device(device)
        if device.type not in ("cpu", "cuda", "xpu"):
            raise ValueError("Unsupported projection device")
        weight = self.weight.to(device)
        return self if weight is self.weight else replace(self, weight=weight, bias=self.bias.to(device))

    def apply(self, states, donor, target, token_contract):
        import torch
        if (donor != self.donor or target != self.target
                or token_contract != self.token_contract):
            raise ValueError("Alignment identity or token contract mismatch")
        if (not isinstance(states, torch.Tensor) or not 2 <= states.ndim <= 4
                or states.device != self.weight.device or states.layout != torch.strided
                or states.dtype not in (torch.float16, torch.bfloat16, torch.float32)):
            raise ValueError("Unsupported donor states")
        dimensions = self.weight.shape
        a, b = dimensions[-2:]
        if states.numel() > MAX_WORK_BYTES // 4:
            raise ValueError("Alignment input exceeds work budget")
        if self.weight.ndim == 2 and states.ndim == 4:
            states = states.transpose(1, 2).flatten(2)
        elif self.weight.ndim == 3 and states.ndim == 3 and states.shape[-1] == dimensions[0] * a:
            states = states.unflatten(-1, (dimensions[0], a)).transpose(1, 2)
        if (states.shape[-1] != a or (self.weight.ndim == 3
                and (states.ndim != 4 or states.shape[1] != dimensions[0]))):
            raise ValueError("Donor shape does not match projection layers and width")
        rows = states.numel() // a
        if not 0 < rows <= MAX_ROWS:
            raise ValueError("Invalid donor row count")
        if rows * (a + b) * 4 > MAX_WORK_BYTES:
            raise ValueError("Alignment application exceeds work budget")
        with torch.inference_mode():
            if self.weight.ndim == 2:
                out = _project(states, self.weight, self.bias)
            else:
                batch, layers, tokens, _ = states.shape
                if states.device.type == "cpu":
                    shape = (batch, tokens, layers, b) if self.flatten_layers else (batch, layers, tokens, b)
                    out = torch.empty(shape, device=states.device, dtype=states.dtype if self.preserve_dtype else torch.float32)
                    for i, (weight, bias) in enumerate(zip(self.weight, self.bias)):
                        dst = out[:, :, i] if self.flatten_layers else out[:, i]
                        dst.copy_(_project(states[:, i], weight, bias))
                    if self.flatten_layers:
                        out = out.flatten(-2)
                else:
                    flat = states.transpose(0, 1).reshape(layers, batch*tokens, a).float()
                    out = torch.baddbmm(self.bias[:, None, :], flat, self.weight)
                    out = out.view(layers, batch, tokens, b).transpose(0, 1)
                    if self.flatten_layers:
                        out = out.transpose(1, 2).flatten(-2)
            if self.preserve_dtype:
                out = out.to(states.dtype)
            if states.device.type == "cpu":
                _finite(states)
                _finite(out)
            elif not (torch.isfinite(states).all() & torch.isfinite(out).all()).item():
                raise ValueError("Nonfinite alignment values")
            return out


def _project(states, weight, bias):
    import torch
    flat = states.reshape(-1, weight.shape[0]).float()
    return torch.addmm(bias, flat, weight).view(*states.shape[:-1], weight.shape[-1])


def align_token_states(states, donor_spans, target_spans):
    """Align independently tokenized UTF-8 byte spans, with bounded workspace."""
    if __package__:
        from .token_span_plan import compile_span_plan, apply_span_plan
    else:
        from Encoders.token_span_plan import compile_span_plan, apply_span_plan
    return apply_span_plan(states, compile_span_plan(donor_spans, target_spans, MAX_ROWS),
                           work_bytes=MAX_WORK_BYTES)


def fit_alignment(source, target, donor_id, target_id, token_contract,
                  *, method="procrustes", ridge=1e-3):
    """Fit a map from in-memory paired states through the streaming fitter."""
    x, y = _matrix(source), _matrix(target)
    if x.shape[0] != y.shape[0]:
        raise ValueError("Incompatible calibration inputs")
    return fit_alignment_batches(((x, y),), donor_id, target_id, token_contract, method=method, ridge=ridge)


def fit_alignment_batches(batches, donor_id, target_id, token_contract,
                          *, method="procrustes", ridge=1e-3, work_bytes=MAX_WORK_BYTES):
    """Merge centered statistics from already aligned CPU rows. Run offline."""
    import torch
    _check_identity(donor_id, target_id)
    if method not in ("procrustes", "ridge") or type(work_bytes) is not int or work_bytes < 1:
        raise ValueError("Invalid calibration method or work budget")
    if method == "ridge" and (not math.isfinite(ridge) or ridge <= 0):
        raise ValueError("Ridge regularization must be positive")
    n = 0
    energy = 0.
    with torch.inference_mode():
        for source, target in batches:
            source, target = _matrix(source, 1), _matrix(target, 1)
            a, b = source.shape[1], target.shape[1]
            if source.shape[0] != target.shape[0] or (n and cross.shape != (a, b)):
                raise ValueError("Incompatible calibration inputs")
            if not n:
                # Gram/solver or cross/SVD dominate the budget. Prompt count does not.
                matrix_work = 3*a*a + 3*a*b if method == "ridge" else 8*a*b + 4*min(a,b)**2
                if method == "procrustes" and a > b:
                    matrix_work += a*a
                if 8 * (matrix_work + 512*(a+b)) > work_bytes:
                    raise ValueError("Calibration exceeds work budget")
                if 4 * (a+1) * b > MAX_WORK_BYTES:
                    raise ValueError("Result exceeds projection budget")
                mx, my = torch.zeros(a, dtype=torch.float64), torch.zeros(b, dtype=torch.float64)
                cross = torch.zeros((a, b), dtype=torch.float64)
                gram = torch.zeros((a, a), dtype=torch.float64) if method == "ridge" or a > b else None
            for i in range(0, source.shape[0], 256):
                x = source[i:i+256].detach().to(dtype=torch.float64, copy=True)
                y = target[i:i+256].detach().to(dtype=torch.float64, copy=True)
                _finite(x)
                _finite(y)
                k = x.shape[0]
                if n + k > MAX_ROWS:
                    raise ValueError("Calibration row count exceeds budget")
                bx, by = x.mean(0), y.mean(0)
                x.sub_(bx)
                y.sub_(by)
                dx, dy = bx - mx, by - my
                correction = n * k / (n + k)
                cross.addmm_(x.T, y).addr_(dx, dy, alpha=correction)
                if gram is None:
                    energy += x.square().sum().item() + correction * dx.dot(dx).item()
                else:
                    gram.addmm_(x.T, x).addr_(dx, dx, alpha=correction)
                mx.add_(dx, alpha=k / (n + k))
                my.add_(dy, alpha=k / (n + k))
                n += k
        if n < 2:
            raise ValueError("Calibration requires at least two paired rows")
        if method == "ridge":
            gram.diagonal().add_(ridge)
            w = torch.linalg.solve(gram, cross)
        else:
            u, s, vh = torch.linalg.svd(cross, full_matrices=False)
            w = u @ vh
            if gram is not None:
                energy = ((gram @ w) * w).sum().item()
            if energy <= 0:
                raise ValueError("Degenerate donor calibration")
            w.mul_(s.sum() / energy)
        bias = my - mx @ w
        return AlignmentMap(donor_id, target_id, w.float().contiguous(),
                            bias.float().contiguous(), token_contract)


def import_alignment_key(path, expected_sha256, donor_id, target_id, token_contract,
                     expected_metadata):
    """Import a pinned H3 or PlatoKeys affine projection.

    The exact file digest and encoder pairing must come from an independently
    checked admission manifest. Metadata names/dimensions alone are insufficient.
    """
    from pathlib import Path
    from safetensors import safe_open
    if __package__:
        from ..ReferenceLibrary.reference_manifest import file_digest, require_digest
    else:
        from ReferenceLibrary.reference_manifest import file_digest, require_digest
    _check_identity(donor_id, target_id)
    require_digest(expected_sha256)
    if not isinstance(expected_metadata, dict) or not expected_metadata:
        raise ValueError("Expected key metadata is required")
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
        if any(meta.get(k) != v for k, v in expected_metadata.items()):
            raise ValueError("Unsupported key format or metadata")
        w, bias, flatten, preserve = _read_affine(f, meta)
    after = path.stat()
    if (before.st_size, before.st_mtime_ns, before.st_ctime_ns, before.st_ino) != (
            after.st_size, after.st_mtime_ns, after.st_ctime_ns, after.st_ino):
        raise ValueError("Key changed during import")
    return AlignmentMap(donor_id, target_id, w, bias, token_contract, flatten, preserve, expected_sha256)


def _read_affine(file, meta):
    import torch
    keys = set(file.keys())
    plato = meta.get("plato.format_version") == "1"
    if plato:
        required = {"weight", "mu_x", "mu_y"}
        if not required <= keys or keys - required - {"scale", "source_token_rms", "target_token_rms"}:
            raise ValueError("Plato key requires unsupported conditioning tensors")
        name, source_mean, target_mean = "weight", "mu_x", "mu_y"
    else:
        if (meta.get("format") not in ("platos_key_v1", "platos_key_v3_streaming_ridge")
                or keys != {"R", "scale", "donor_mean", "target_mean"}):
            raise ValueError("Unsupported key format or metadata")
        name, source_mean, target_mean = "R", "donor_mean", "target_mean"
    matrix = file.get_slice(name)
    shape = tuple(matrix.get_shape())
    if len(shape) not in ((2, 3) if plato else (2,)):
        raise ValueError("Unsupported key matrix rank")
    layers = shape[:-2]
    a, b = shape[-2:][::-1] if plato else shape
    if (not all(1 <= d <= MAX_DIM for d in (a, b))
            or (layers and not 1 <= layers[0] <= MAX_LAYERS)
            or math.prod(layers) * (a + 1) * b * 4 > MAX_WORK_BYTES):
        raise ValueError("Key matrix exceeds import budget")
    for key, size in ((source_mean, layers + (a,)), (target_mean, layers + (b,))):
        if tuple(file.get_slice(key).get_shape()) != size:
            raise ValueError("Key tensor geometry mismatch")
    if plato:
        for key, count in (("d_source", a), ("d_target", b), ("num_layers", math.prod(layers))):
            if key in meta and meta[key] != str(count):
                raise ValueError(f"Key metadata disagrees with {key}")
        flatten = meta.get("plato.flatten_layers", "false")
        if flatten not in ("true", "false"):
            raise ValueError("Invalid flatten_layers metadata")
    else:
        for key, count in (("d_donor", a), ("d_target", b)):
            if key in meta and meta[key] != str(count):
                raise ValueError(f"Key metadata disagrees with {key}")
        flatten = "false"
    allowed = (torch.float16, torch.bfloat16, torch.float32)

    def read(tensor):
        if tensor.dtype not in allowed:
            raise ValueError("Unsupported key precision")
        _finite(tensor)
        return tensor.float()

    # PlatoKeys stores the fitted scale in the weight. H3 applies its scalar separately.
    multiplier = 1.0
    if not plato:
        if file.get_slice("scale").get_shape() != [1]:
            raise ValueError("Key tensor geometry mismatch")
        multiplier = read(file.get_tensor("scale")).item()
    else:
        for key in keys & {"scale", "source_token_rms", "target_token_rms"}:
            sizes = ([1], [math.prod(layers)]) if key == "scale" else ([1],)
            if file.get_slice(key).get_shape() not in sizes:
                raise ValueError("Key tensor geometry mismatch")
            read(file.get_tensor(key))
    with torch.inference_mode():
        mx, my = read(file.get_tensor(source_mean)), read(file.get_tensor(target_mean))
        weight = torch.empty(layers + (a, b), dtype=torch.float32)
        bias = torch.empty(layers + (b,), dtype=torch.float32)
        for i in range(math.prod(layers)):
            source = read(matrix[i] if layers else file.get_tensor(name))
            w, out = (weight[i], bias[i]) if layers else (weight, bias)
            w.copy_(source.T if plato else source).mul_(multiplier)
            x, y = (mx[i], my[i]) if layers else (mx, my)
            torch.addmv(y, w.T, x, alpha=-1, out=out)
    return weight, bias, flatten == "true", plato or meta.get("format") == "platos_key_v3_streaming_ridge"
