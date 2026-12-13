"""Target profiles: JSON descriptions of what a deployment target supports."""
import json
from dataclasses import asdict, dataclass, field
from pathlib import Path
from typing import List

PRECISION_BYTES = {"fp32": 4.0, "fp16": 2.0, "int8": 1.0, "int4": 0.5}
_DIR = Path(__file__).parent / "profiles"


class ProfileError(Exception):
    pass


@dataclass
class Profile:
    name: str
    description: str = ""
    precision: str = "fp32"
    peak_tops: float = 1.0
    utilization: float = 0.3
    max_model_mb: float = 1024
    max_rank: int = 5
    min_opset: int = 11
    max_opset: int = 21
    allow_dynamic_shapes: bool = False
    unsupported_dtypes: List[str] = field(default_factory=list)
    warn_io_dtypes: List[str] = field(default_factory=list)
    supported_ops: List[str] = field(default_factory=list)
    fragile_ops: List[str] = field(default_factory=list)
    # Open-hardware metadata (schema v2, all optional and backward compatible).
    category: str = "generic"
    hardware: str = ""
    power_budget_uw: float = 0.0
    memory_kb: float = 0.0
    clock_hz: float = 0.0
    macs_per_cycle: float = 0.0
    supported_dtypes: List[str] = field(default_factory=list)
    verified: bool = False
    notes: str = ""

    @property
    def bytes_per_param(self) -> float:
        return PRECISION_BYTES[self.precision]

    @property
    def is_open_hardware(self) -> bool:
        return self.category == "openhw"


def _from_dict(d: dict, source: str) -> Profile:
    d = dict(d)
    parent = d.pop("extends", None)
    if parent:
        base = asdict(load_builtin(parent))
        base.update(d)
        d = base
    if "name" not in d:
        raise ProfileError(f"Profile {source}: missing 'name'")
    known = set(Profile.__dataclass_fields__)
    extra = set(d) - known
    if extra:
        raise ProfileError(f"Profile {source}: unknown keys {sorted(extra)}")
    p = Profile(**d)
    if p.precision not in PRECISION_BYTES:
        raise ProfileError(f"Profile {source}: precision must be one of {sorted(PRECISION_BYTES)}")
    if not p.supported_ops:
        raise ProfileError(f"Profile {source}: 'supported_ops' must not be empty")
    if p.peak_tops <= 0 or not (0 < p.utilization <= 1):
        raise ProfileError(f"Profile {source}: peak_tops must be >0 and utilization in (0,1]")
    return p


def builtin_names() -> List[str]:
    return sorted(f.stem for f in _DIR.glob("*.json"))


def load_builtin(name: str) -> Profile:
    f = _DIR / f"{name}.json"
    if not f.is_file():
        raise ProfileError(f"Unknown target '{name}'. Available: {', '.join(builtin_names())}")
    return _from_dict(json.loads(f.read_text()), str(f))


def load_file(path) -> Profile:
    p = Path(path)
    if not p.is_file():
        raise ProfileError(f"Profile file not found: {path}")
    try:
        return _from_dict(json.loads(p.read_text()), str(p))
    except json.JSONDecodeError as e:
        raise ProfileError(f"Profile {path}: invalid JSON ({e})")


def open_hardware_names() -> List[str]:
    return [n for n in builtin_names() if load_builtin(n).is_open_hardware]


def list_profiles() -> List[Profile]:
    return [load_builtin(n) for n in builtin_names()]
