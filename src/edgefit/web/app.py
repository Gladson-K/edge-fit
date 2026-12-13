"""Local FastAPI backend for the EdgeFit web UI.

Security posture: loopback-first, no outbound network access from the API,
bounded uploads, neutral output names, ONNX external data disabled, and
short-lived per-request job directories. There is intentionally no auth, so do
not expose this server to an untrusted network.
"""
import asyncio
import mimetypes
import os
import re
import secrets
import shutil
import tempfile
import threading
import time
from dataclasses import asdict
from pathlib import Path

from fastapi import FastAPI, File, Form, HTTPException, UploadFile
from fastapi.encoders import jsonable_encoder
from fastapi.responses import FileResponse, JSONResponse
from fastapi.staticfiles import StaticFiles

from .. import __version__
from ..analyzer import ModelError, analyze_model
from ..pipeline import run_pipeline
from ..profiles import ProfileError, builtin_names, list_profiles, load_builtin
from ..quant import QuantError
from ..quant.registry import all_methods, get_method
from ..report import render_markdown
from ..rules import evaluate
from ..sources import SourceError

STATIC_DIR = Path(__file__).parent / "static"
_TOKEN = re.compile(r"^[0-9a-f]{32}$")
_ARTIFACT_SUFFIXES = {".onnx", ".md", ".json"}
_SEM = threading.BoundedSemaphore(max(1, int(os.environ.get("EDGEFIT_WEB_MAX_CONCURRENT", "2"))))

app = FastAPI(
    title="EdgeFit",
    version=__version__,
    description="Local ONNX deployability analysis, quantization and profiling.",
    docs_url="/api/docs",
    redoc_url=None,
)
if STATIC_DIR.is_dir():
    app.mount("/static", StaticFiles(directory=str(STATIC_DIR)), name="static")


def _max_upload() -> int:
    return max(1, int(os.environ.get("EDGEFIT_WEB_MAX_UPLOAD_MB", "512"))) * 1024 * 1024


def _job_ttl() -> int:
    return max(60, int(os.environ.get("EDGEFIT_WEB_JOB_TTL_S", "3600")))


def _job_root() -> Path:
    root = Path(os.environ.get("EDGEFIT_WEB_JOB_DIR", Path(tempfile.gettempdir()) / "edgefit-jobs"))
    root.mkdir(parents=True, exist_ok=True)
    return root


def _cleanup() -> None:
    root = _job_root()
    cutoff = time.time() - _job_ttl()
    try:
        entries = list(root.iterdir())
    except OSError:
        return
    for entry in entries:
        try:
            if entry.is_dir() and entry.stat().st_mtime < cutoff:
                shutil.rmtree(entry, ignore_errors=True)
        except OSError:
            continue


def _new_job() -> Path:
    job = _job_root() / secrets.token_hex(16)
    job.mkdir(mode=0o700)
    return job


async def _save_upload(upload: UploadFile, dest: Path) -> int:
    name = (upload.filename or "").lower()
    if name and not name.endswith(".onnx"):
        raise HTTPException(400, "Upload an .onnx model file")
    limit = _max_upload()
    total = 0
    try:
        with dest.open("wb") as fh:
            while True:
                chunk = await upload.read(1024 * 1024)
                if not chunk:
                    break
                total += len(chunk)
                if total > limit:
                    raise HTTPException(413, f"Upload exceeds {limit // (1024 * 1024)} MiB")
                fh.write(chunk)
    finally:
        await upload.close()
    if total == 0:
        raise HTTPException(400, "Empty upload")
    return total


def _profile_dict(p) -> dict:
    return {
        "name": p.name,
        "description": p.description,
        "hardware": p.hardware,
        "precision": p.precision,
        "category": p.category,
        "max_model_mb": p.max_model_mb,
        "power_budget_uw": p.power_budget_uw,
        "verified": p.verified,
        "supported_ops": len(p.supported_ops),
    }


def _artifacts(job: Path) -> list:
    out = []
    for path in sorted(job.iterdir()):
        if path.is_file() and path.name != "model.onnx" and path.suffix in _ARTIFACT_SUFFIXES:
            out.append({
                "name": path.name,
                "url": f"/api/jobs/{job.name}/{path.name}",
                "size_bytes": path.stat().st_size,
            })
    return out


def _clean_message(exc, job=None) -> str:
    msg = str(exc)
    if job is not None:
        msg = msg.replace(str(job), "model").replace(job.name, "job")
    return msg[:500]


def _run_guarded(fn, **kwargs):
    with _SEM:
        return fn(**kwargs)


@app.get("/", include_in_schema=False)
def index():
    page = STATIC_DIR / "index.html"
    if not page.is_file():
        raise HTTPException(500, "Web UI assets are missing")
    return FileResponse(page)


@app.get("/api/health")
def health():
    return {
        "status": "ok",
        "version": __version__,
        "max_upload_mb": _max_upload() // (1024 * 1024),
        "job_ttl_s": _job_ttl(),
    }


@app.get("/api/targets")
def targets():
    return [_profile_dict(p) for p in list_profiles()]


@app.get("/api/hardware")
def hardware(category: str = ""):
    profiles = list_profiles()
    if category:
        profiles = [p for p in profiles if p.category == category]
    return [_profile_dict(p) for p in profiles]


@app.get("/api/methods")
def methods():
    return [m.as_dict() for m in all_methods()]


@app.post("/api/analyze")
async def analyze(file: UploadFile = File(...), target: str = Form("npu-int8")):
    _cleanup()
    if target not in builtin_names():
        raise HTTPException(400, f"Unknown target '{target}'")
    prof = load_builtin(target)
    job = _new_job()
    try:
        src = job / "model.onnx"
        await _save_upload(file, src)
        stats = await asyncio.to_thread(analyze_model, src)
        report = evaluate(stats, prof, "model.onnx")
        return JSONResponse(jsonable_encoder({
            "report": report.to_dict(),
            "markdown": render_markdown(report),
        }))
    except HTTPException:
        raise
    except (ModelError, ProfileError, SourceError) as e:
        raise HTTPException(400, _clean_message(e, job))
    except Exception as e:  # model parsing and rule failures are user-facing
        raise HTTPException(400, f"Analysis failed: {_clean_message(e, job)}")
    finally:
        shutil.rmtree(job, ignore_errors=True)


@app.post("/api/run")
async def run(
    file: UploadFile = File(...),
    method: str = Form("w8a8"),
    target: str = Form(""),
    calib: str = Form("random"),
    samples: int = Form(8),
    profile_level: str = Form("basic"),
    do_validate: bool = Form(True, alias="validate"),
):
    _cleanup()
    if profile_level not in {"off", "basic", "detailed"}:
        raise HTTPException(400, "profile_level must be off, basic or detailed")
    if calib not in {"random", "none"}:
        raise HTTPException(400, "calib must be random or none (upload calibration data via the CLI)")
    try:
        method_obj = get_method(method)
    except QuantError as e:
        raise HTTPException(400, str(e))
    if not method_obj.available():
        raise HTTPException(400, f"Method '{method}' is unavailable: {method_obj.reason()}")
    prof = None
    if target:
        if target not in builtin_names():
            raise HTTPException(400, f"Unknown target '{target}'")
        prof = load_builtin(target)
    runs = {"off": 0, "basic": 3, "detailed": 10}[profile_level]
    job = _new_job()
    try:
        src = job / "model.onnx"
        await _save_upload(file, src)
        result = await asyncio.to_thread(
            _run_guarded,
            run_pipeline,
            source=str(src),
            method=method,
            profile=prof,
            output_dir=str(job),
            calib=calib,
            sample_count=max(2, min(samples, 32)),
            validate=do_validate,
            profile_runs=runs,
            threads=1,
            report=True,
        )
        quant = result["quant"]
        quant_payload = asdict(quant)
        quant_payload["source"] = "model.onnx"
        quant_payload["output"] = Path(quant.output).name
        prof_rep = result.get("profile")
        prof_payload = prof_rep.to_dict() if prof_rep else None
        if prof_payload:
            prof_payload["model"] = Path(prof_payload["model"]).name
        return JSONResponse(jsonable_encoder({
            "job": job.name,
            "quant": quant_payload,
            "profile": prof_payload,
            "profile_error": result.get("profile_error"),
            "artifacts": _artifacts(job),
        }))
    except HTTPException:
        shutil.rmtree(job, ignore_errors=True)
        raise
    except (ModelError, ProfileError, QuantError, SourceError) as e:
        shutil.rmtree(job, ignore_errors=True)
        raise HTTPException(400, _clean_message(e, job))
    except Exception as e:
        shutil.rmtree(job, ignore_errors=True)
        raise HTTPException(500, f"Pipeline failed: {_clean_message(e, job)}")


@app.get("/api/jobs/{token}/{name}")
def artifact(token: str, name: str):
    _cleanup()
    if not _TOKEN.match(token):
        raise HTTPException(404, "Job not found")
    if Path(name).name != name or Path(name).suffix not in _ARTIFACT_SUFFIXES:
        raise HTTPException(404, "Artifact not found")
    job = (_job_root() / token).resolve()
    if job.parent != _job_root().resolve():
        raise HTTPException(404, "Job not found")
    path = job / name
    if not path.is_file():
        raise HTTPException(404, "Artifact not found")
    try:
        os.utime(job, None)
    except OSError:
        pass
    media = mimetypes.guess_type(path.name)[0] or "application/octet-stream"
    return FileResponse(path, media_type=media, filename=path.name)


def serve(host: str = "127.0.0.1", port: int = 8000, log_level: str = "info") -> None:
    try:
        import uvicorn
    except ImportError as e:
        raise RuntimeError("The web UI requires: pip install 'edgefit[web]'") from e
    uvicorn.run("edgefit.web.app:app", host=host, port=port, log_level=log_level)
