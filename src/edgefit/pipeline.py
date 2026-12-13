"""End-to-end quantize + validate + profile pipeline shared by CLI and wizard."""
from pathlib import Path
from typing import Optional

from .profiles import Profile
from .profiling import ProfileError, profile_model
from .quant import quantize
from .report_profile import render_profile_json, render_profile_markdown, render_quant_text


def run_pipeline(
    source: str,
    method: str,
    profile: Optional[Profile] = None,
    output_dir: Optional[str] = None,
    calib: str = "random",
    sample_count: int = 8,
    seed: int = 0,
    validate: bool = True,
    allow_download: bool = False,
    sha256: Optional[str] = None,
    profile_runs: Optional[int] = None,
    threads: int = 1,
    report: bool = True,
) -> dict:
    out_dir = Path(output_dir) if output_dir else Path.cwd()
    out_dir.mkdir(parents=True, exist_ok=True)
    stem = Path(source).stem if not source.startswith("http") else "model"
    out_model = out_dir / f"{stem}.{method}.onnx"

    q = quantize(
        source,
        output=str(out_model),
        method_id=method,
        profile=profile,
        calib=calib,
        sample_count=sample_count,
        seed=seed,
        validate=validate,
        allow_download=allow_download,
        sha256=sha256,
    )

    prof = None
    profile_md = None
    profile_json = None
    profile_error = None
    if profile_runs and profile_runs > 0:
        sensitive = set(getattr(profile, "fragile_ops", []) or [])
        try:
            prof = profile_model(
                q.output,
                runs=profile_runs,
                warmup=1,
                threads=threads,
                seed=seed,
                sensitive_ops=sensitive or None,
            )
        except ProfileError as e:
            profile_error = str(e)
        if prof and report:
            profile_md = Path(q.output).with_suffix(".profile.md")
            profile_md.write_text(render_profile_markdown(prof, q), encoding="utf-8")
            profile_json = Path(q.output).with_suffix(".profile.json")
            profile_json.write_text(render_profile_json(prof, q), encoding="utf-8")

    quant_md = None
    if report:
        quant_md = Path(q.output).with_suffix(".quant.md")
        quant_md.write_text(render_quant_text(q), encoding="utf-8")

    return {
        "quant": q,
        "profile": prof,
        "profile_error": profile_error,
        "quant_report": str(quant_md) if quant_md else None,
        "profile_report": str(profile_md) if profile_md else None,
        "profile_json": str(profile_json) if profile_json else None,
    }
