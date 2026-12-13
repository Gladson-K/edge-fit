"""Interactive CLI wizard for quantization and profiling."""
from typing import Callable, List, Optional

from .pipeline import run_pipeline
from .profiles import builtin_names, load_builtin
from .quant.registry import available_methods


class WizardAbort(Exception):
    pass


def _ask(prompt: str, default: str, input_fn: Callable[[str], str], output_fn: Callable[[str], None]) -> str:
    try:
        value = input_fn(f"{prompt} [{default}]: ").strip()
    except EOFError:
        raise WizardAbort("input closed")
    return value or default


def _choose(
    title: str,
    labels: List[str],
    default_idx: int,
    input_fn: Callable[[str], str],
    output_fn: Callable[[str], None],
) -> int:
    output_fn(f"\n{title}")
    for i, label in enumerate(labels, 1):
        mark = "*" if i - 1 == default_idx else " "
        output_fn(f" {mark} {i}) {label}")
    raw = _ask("Select", str(default_idx + 1), input_fn, output_fn)
    try:
        idx = int(raw) - 1
    except ValueError:
        raise WizardAbort(f"not a number: {raw}")
    if not (0 <= idx < len(labels)):
        raise WizardAbort(f"out of range: {raw}")
    return idx


def run_wizard(
    input_fn: Callable[[str], str] = input,
    output_fn: Callable[[str], None] = print,
    output_dir: Optional[str] = None,
) -> int:
    output_fn("EdgeFit quantization wizard (Ctrl-C to cancel)")
    try:
        source = _ask("Model path or https URL", "", input_fn, output_fn)
        if not source:
            raise WizardAbort("a model path or URL is required")
        allow_download = False
        sha256 = None
        if source.startswith("http://") or source.startswith("https://"):
            output_fn("Network egress is disabled by default.")
            allow = _ask("Allow this download? (yes/no)", "no", input_fn, output_fn).lower()
            if allow not in ("yes", "y"):
                raise WizardAbort("download not allowed")
            allow_download = True
            sha256 = _ask("Pinned SHA-256 (optional)", "", input_fn, output_fn) or None

        targets = builtin_names()
        default_target = targets.index("npu-int8") if "npu-int8" in targets else 0
        t_idx = _choose("Deployment target:", targets, default_target, input_fn, output_fn)
        target = load_builtin(targets[t_idx])

        methods = available_methods()
        if not methods:
            raise WizardAbort("no quantization methods available; install 'edgefit[quant]'")
        labels = [f"{m.id:<10} {m.label}" for m in methods]
        default_method = next((i for i, m in enumerate(methods) if m.id == "w8a8"), 0)
        m_idx = _choose("Quantization method:", labels, default_method, input_fn, output_fn)
        method = methods[m_idx]

        calib = "none"
        if method.needs_calibration:
            c_idx = _choose(
                "Calibration:",
                ["random synthetic (fast, NOT accuracy evidence)", "path to .npz/.npy directory"],
                0, input_fn, output_fn,
            )
            if c_idx == 0:
                calib = "random"
            else:
                calib = _ask("Calibration path", "", input_fn, output_fn)

        do_validate = _ask("Validate accuracy vs FP32? (yes/no)", "yes", input_fn, output_fn).lower() in ("yes", "y")
        do_profile = _ask("Profile layers after quantization? (yes/no)", "yes", input_fn, output_fn).lower() in ("yes", "y")
        runs = 3
        if do_profile:
            raw = _ask("Profile runs", "3", input_fn, output_fn)
            try:
                runs = max(1, int(raw))
            except ValueError:
                raise WizardAbort(f"not a number: {raw}")
        out = output_dir or _ask("Output directory", ".", input_fn, output_fn)

        output_fn(
            f"\nRunning {method.id} on {source} for target {target.name} "
            f"(calibration={calib}, validate={do_validate}, profile={do_profile})"
        )
        result = run_pipeline(
            source=source,
            method=method.id,
            profile=target,
            output_dir=out,
            calib=calib,
            validate=do_validate,
            allow_download=allow_download,
            sha256=sha256,
            profile_runs=runs if do_profile else None,
        )
    except WizardAbort as e:
        output_fn(f"wizard: {e}")
        return 2
    except Exception as e:
        output_fn(f"error: {e}")
        return 2

    q = result["quant"]
    output_fn("")
    output_fn(f"Wrote model: {q.output}")
    output_fn(f"Wrote report: {result['quant_report']}")
    if q.accuracy:
        cos = q.accuracy.get("min_cosine")
        output_fn(f"Accuracy min cosine: {cos}")
    elif q.accuracy_error:
        output_fn(f"Accuracy unavailable: {q.accuracy_error}")
    if result["profile"]:
        output_fn(f"Wrote profile: {result['profile_report']}")
        output_fn(f"Host mean latency: {result['profile'].wall_ms_mean} ms")
    elif result.get("profile_error"):
        output_fn(f"Profiling unavailable: {result['profile_error']}")
    return 0
