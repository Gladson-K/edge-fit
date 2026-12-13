"""Command-line interface."""
import argparse
import json
import sys
from pathlib import Path

from . import __version__
from .analyzer import ModelError, analyze_model
from .fixshape import fix_shapes, parse_shape_arg
from .pipeline import run_pipeline
from .profiles import (
    ProfileError,
    builtin_names,
    list_profiles,
    load_builtin,
    load_file,
)
from .profiling import ProfileError as ExecProfileError
from .profiling import profile_model
from .quant import QuantError, quantize
from .quant.registry import all_methods, available_methods
from .quant.validate import evaluate_accuracy
from .report import render_compare, render_json, render_markdown, render_text
from .report_profile import (
    render_profile_json,
    render_profile_markdown,
    render_profile_text,
    render_quant_json,
    render_quant_markdown,
    render_quant_text,
)
from .rules import evaluate
from .sources import SourceError
from .wizard import run_wizard

RENDER = {"text": render_text, "json": render_json, "md": render_markdown}
QRENDER = {"text": render_quant_text, "json": render_quant_json, "md": render_quant_markdown}
PRENDER = {"text": render_profile_text, "json": render_profile_json, "md": render_profile_markdown}


def _profile(args, default=None):
    if getattr(args, "profile", None):
        return load_file(args.profile)
    target = getattr(args, "target", None)
    if target:
        return load_builtin(target)
    return load_builtin(default) if default else None


def cmd_analyze(args) -> int:
    prof = _profile(args)
    rep = evaluate(analyze_model(args.model), prof, Path(args.model).name)
    out = RENDER[args.format](rep)
    if args.output:
        Path(args.output).write_text(out, encoding="utf-8")
        print(f"Wrote {args.output}")
    else:
        sys.stdout.write(out if out.endswith("\n") else out + "\n")
    if args.fail_under is not None and rep.score < args.fail_under:
        print(f"FAIL: score {rep.score} < {args.fail_under}", file=sys.stderr)
        return 1
    sev = {x.severity for x in rep.findings}
    if (args.fail_on == "error" and "error" in sev) or (args.fail_on == "warn" and sev & {"error", "warn"}):
        print(f"FAIL: findings at or above '{args.fail_on}' present", file=sys.stderr)
        return 1
    return 0


def cmd_compare(args) -> int:
    stats = analyze_model(args.model)
    names = [t.strip() for t in args.targets.split(",")] if args.targets else builtin_names()
    reps = [evaluate(stats, load_builtin(n), Path(args.model).name) for n in names]
    sys.stdout.write(render_compare(Path(args.model).name, reps))
    return 0


def cmd_targets(args) -> int:
    for n in builtin_names():
        p = load_builtin(n)
        print(f"{n:<22} {p.precision:<5} {len(p.supported_ops):>3} ops  {p.category:<8} {p.description}")
    return 0


def cmd_fix_shapes(args) -> int:
    shapes = dict(parse_shape_arg(s) for s in (args.shape or []))
    if not shapes and args.batch is None:
        raise ModelError("Nothing to do: pass --batch N and/or --shape name=dims")
    n = fix_shapes(args.input, args.output, shapes, args.batch)
    print(f"Pinned {n} dimension(s); wrote {args.output}")
    return 0


def cmd_demo(args) -> int:
    from .samples import make_cnn, make_transformer_block
    d = Path(args.dir)
    d.mkdir(parents=True, exist_ok=True)
    for p in (make_cnn(d / "cnn_static.onnx"), make_cnn(d / "cnn_dynamic.onnx", True),
              make_transformer_block(d / "transformer_block.onnx")):
        print(f"Wrote {p}")
    print(f"\nTry: edgefit analyze {d / 'transformer_block.onnx'} --target npu-int8")
    return 0


def cmd_quantize(args) -> int:
    prof = _profile(args)
    q = quantize(
        args.model,
        output=args.output,
        method_id=args.method,
        profile=prof,
        calib=args.calib,
        sample_count=args.samples,
        validate=not args.no_validate,
        allow_download=args.allow_download,
        sha256=args.sha256,
    )
    out = QRENDER[args.format](q)
    if args.report:
        Path(args.report).write_text(out, encoding="utf-8")
        print(f"Wrote {args.report}")
    else:
        sys.stdout.write(out if out.endswith("\n") else out + "\n")
    if args.fail_on_accuracy is not None:
        if not q.accuracy or q.accuracy.get("min_cosine") is None:
            print("FAIL: accuracy could not be measured", file=sys.stderr)
            return 1
        if q.accuracy["min_cosine"] < args.fail_on_accuracy:
            print(f"FAIL: min cosine {q.accuracy['min_cosine']:.6f} < {args.fail_on_accuracy}", file=sys.stderr)
            return 1
    return 0


def cmd_profile(args) -> int:
    prof = _profile(args)
    acc = None
    if args.reference:
        acc = evaluate_accuracy(args.reference, args.model, samples=args.samples, seed=args.seed)
    rep = profile_model(
        args.model,
        runs=args.runs,
        warmup=args.warmup,
        threads=args.threads,
        seed=args.seed,
        sensitive_ops=prof.fragile_ops if prof else None,
        keep_profile=args.keep_profile,
    )
    out = PRENDER[args.format](rep, accuracy=acc)
    if args.output:
        Path(args.output).write_text(out, encoding="utf-8")
        print(f"Wrote {args.output}")
    else:
        sys.stdout.write(out if out.endswith("\n") else out + "\n")
    return 0


def cmd_run(args) -> int:
    prof = _profile(args)
    runs = {"off": 0, "basic": 3, "detailed": 10}[args.profile_level]
    result = run_pipeline(
        source=args.model,
        method=args.method,
        profile=prof,
        output_dir=args.output_dir,
        calib=args.calib,
        sample_count=args.samples,
        validate=not args.no_validate,
        allow_download=args.allow_download,
        sha256=args.sha256,
        profile_runs=runs,
        threads=args.threads,
    )
    q = result["quant"]
    sys.stdout.write(render_quant_text(q))
    if result["profile"]:
        sys.stdout.write("\n" + render_profile_text(result["profile"], q))
    elif result.get("profile_error"):
        sys.stdout.write(f"\nProfiling unavailable: {result['profile_error']}\n")
    gate_failed = False
    if args.fail_on_accuracy is not None:
        if not q.accuracy or q.accuracy.get("min_cosine") is None:
            print("FAIL: accuracy could not be measured", file=sys.stderr)
            gate_failed = True
        elif q.accuracy["min_cosine"] < args.fail_on_accuracy:
            print(f"FAIL: min cosine {q.accuracy['min_cosine']:.6f} < {args.fail_on_accuracy}", file=sys.stderr)
            gate_failed = True
    if args.fail_on_latency is not None and result["profile"]:
        if result["profile"].wall_ms_mean > args.fail_on_latency:
            print(
                f"FAIL: host latency {result['profile'].wall_ms_mean} ms > {args.fail_on_latency}",
                file=sys.stderr,
            )
            gate_failed = True
    return 1 if gate_failed else 0


def cmd_methods(args) -> int:
    methods = all_methods() if args.all else available_methods()
    print(f"{'ID':<12} {'WEIGHTS':<9} {'ACTS':<9} {'CALIB':<8} {'STATUS':<13} AVAILABLE")
    for m in methods:
        print(
            f"{m.id:<12} {m.weights:<9} {m.activations:<9} "
            f"{'yes' if m.needs_calibration else 'no':<8} {m.stability:<13} "
            f"{'yes' if m.available() else 'no (' + m.reason() + ')'}"
        )
    return 0


def cmd_hardware(args) -> int:
    profiles = list_profiles()
    if args.category:
        profiles = [p for p in profiles if p.category == args.category]
    if args.json:
        sys.stdout.write(json.dumps([
            {
                "name": p.name, "category": p.category, "hardware": p.hardware,
                "precision": p.precision, "max_model_mb": p.max_model_mb,
                "power_budget_uw": p.power_budget_uw, "verified": p.verified,
                "description": p.description,
            }
            for p in profiles
        ], indent=2) + "\n")
        return 0
    print(f"{'NAME':<24} {'CATEGORY':<9} {'PREC':<5} {'MAX_MB':>8} {'POWER_uW':>10} VERIFIED")
    for p in profiles:
        print(
            f"{p.name:<24} {p.category:<9} {p.precision:<5} {p.max_model_mb:>8g} "
            f"{p.power_budget_uw:>10g} {'yes' if p.verified else 'no'}"
        )
    return 0


def cmd_serve(args) -> int:
    try:
        from .web.app import serve
    except ImportError as e:
        raise ModelError("The web UI requires: pip install 'edgefit[web]'") from e
    loopback = {"127.0.0.1", "localhost", "::1"}
    if args.host not in loopback and not args.allow_public:
        raise ModelError(
            "Refusing to bind a non-loopback address without --allow-public; "
            "this server has no authentication"
        )
    try:
        serve(host=args.host, port=args.port, log_level=args.log_level)
    except RuntimeError as e:
        raise ModelError(str(e)) from e
    return 0


def build_parser():
    p = argparse.ArgumentParser(prog="edgefit", description="Pre-flight deployability analysis and quantization for edge AI models.")
    p.add_argument("--version", action="version", version=f"edgefit {__version__}")
    sub = p.add_subparsers(dest="cmd", required=True)

    a = sub.add_parser("analyze", help="analyze a model against one target")
    a.add_argument("model")
    g = a.add_mutually_exclusive_group()
    g.add_argument("-t", "--target", default="npu-int8", help="built-in target (see `edgefit targets`)")
    g.add_argument("--profile", help="path to a custom profile JSON")
    a.add_argument("-f", "--format", choices=list(RENDER), default="text")
    a.add_argument("-o", "--output", help="write report to file")
    a.add_argument("--fail-on", choices=["none", "warn", "error"], default="none", help="exit 1 on findings (CI)")
    a.add_argument("--fail-under", type=int, metavar="SCORE", help="exit 1 if score is below SCORE (CI)")
    a.set_defaults(fn=cmd_analyze)

    c = sub.add_parser("compare", help="compare a model across targets")
    c.add_argument("model")
    c.add_argument("--targets", help="comma-separated targets (default: all built-in)")
    c.set_defaults(fn=cmd_compare)

    t = sub.add_parser("targets", help="list built-in targets")
    t.set_defaults(fn=cmd_targets)

    f = sub.add_parser("fix-shapes", help="pin dynamic input shapes")
    f.add_argument("input")
    f.add_argument("output")
    f.add_argument("--batch", type=int, help="pin dim 0 of dynamic inputs")
    f.add_argument("--shape", action="append", metavar="NAME=D1,D2,...", help="pin a full input shape (repeatable)")
    f.set_defaults(fn=cmd_fix_shapes)

    d = sub.add_parser("demo", help="write sample models to try EdgeFit on")
    d.add_argument("dir", nargs="?", default="edgefit_demo")
    d.set_defaults(fn=cmd_demo)

    q = sub.add_parser("quantize", help="quantize a model with the selected method")
    q.add_argument("model", help="local path or https URL (URL needs --allow-download)")
    q.add_argument("-o", "--output", help="output .onnx path")
    q.add_argument("--method", default="w8a8", help="see `edgefit methods`")
    gq = q.add_mutually_exclusive_group()
    gq.add_argument("-t", "--target", help="built-in target profile")
    gq.add_argument("--profile", help="custom profile JSON")
    q.add_argument("--calib", default="random", help="random | path.npz | directory | none")
    q.add_argument("--samples", type=int, default=8, help="calibration/validation samples")
    q.add_argument("--no-validate", action="store_true", help="skip accuracy comparison vs FP32")
    q.add_argument("--allow-download", action="store_true", help="allow https model download")
    q.add_argument("--sha256", help="pinned SHA-256 for downloaded artefacts")
    q.add_argument("-f", "--format", choices=list(QRENDER), default="text")
    q.add_argument("--report", help="write report to file")
    q.add_argument("--fail-on-accuracy", type=float, metavar="MIN_COSINE", help="exit 1 if below threshold")
    q.set_defaults(fn=cmd_quantize)

    pr = sub.add_parser("profile", help="run and profile per-layer execution")
    pr.add_argument("model")
    pr.add_argument("--runs", type=int, default=3)
    pr.add_argument("--warmup", type=int, default=1)
    pr.add_argument("--threads", type=int, default=1)
    pr.add_argument("--seed", type=int, default=0)
    pr.add_argument("-t", "--target", help="target profile for sensitive-op marking")
    pr.add_argument("--reference", help="FP32 model for accuracy comparison")
    pr.add_argument("--samples", type=int, default=4)
    pr.add_argument("-f", "--format", choices=list(PRENDER), default="text")
    pr.add_argument("-o", "--output", help="write report to file")
    pr.add_argument("--keep-profile", action="store_true", help="keep raw ONNX Runtime profile JSON")
    pr.set_defaults(fn=cmd_profile)

    r = sub.add_parser("run", help="quantize, validate and profile in one step")
    r.add_argument("model")
    r.add_argument("--method", default="w8a8")
    gr = r.add_mutually_exclusive_group()
    gr.add_argument("-t", "--target", help="built-in target profile")
    gr.add_argument("--profile", help="custom profile JSON")
    r.add_argument("--calib", default="random")
    r.add_argument("--samples", type=int, default=8)
    r.add_argument("--no-validate", action="store_true")
    r.add_argument("--profile-level", choices=["off", "basic", "detailed"], default="basic")
    r.add_argument("--threads", type=int, default=1)
    r.add_argument("--output-dir", help="directory for model and reports")
    r.add_argument("--allow-download", action="store_true")
    r.add_argument("--sha256")
    r.add_argument("--fail-on-accuracy", type=float, metavar="MIN_COSINE")
    r.add_argument("--fail-on-latency", type=float, metavar="MS")
    r.set_defaults(fn=cmd_run)

    m = sub.add_parser("methods", help="list quantization methods")
    m.add_argument("--all", action="store_true", help="include planned/unsupported methods")
    m.set_defaults(fn=cmd_methods)

    h = sub.add_parser("hardware", help="list hardware/target profiles")
    h.add_argument("--category", help="filter by category (e.g. openhw, npu, mcu, cpu)")
    h.add_argument("--json", action="store_true")
    h.set_defaults(fn=cmd_hardware)

    w = sub.add_parser("wizard", help="interactive menu for quantize + profile")
    w.add_argument("--output-dir", help="directory for model and reports")
    w.set_defaults(fn=lambda a: run_wizard(output_dir=a.output_dir))

    s = sub.add_parser("serve", help="run the local web UI + JSON API")
    s.add_argument("--host", default="127.0.0.1", help="bind address (loopback by default)")
    s.add_argument("--port", type=int, default=8000)
    s.add_argument("--allow-public", action="store_true", help="allow a non-loopback bind (no auth!)")
    s.add_argument("--log-level", default="info", choices=["critical", "error", "warning", "info", "debug", "trace"])
    s.set_defaults(fn=cmd_serve)
    return p


def main(argv=None) -> int:
    args = build_parser().parse_args(argv)
    try:
        return args.fn(args)
    except (ModelError, ProfileError, QuantError, SourceError, ExecProfileError) as e:
        print(f"error: {e}", file=sys.stderr)
        return 2


def entry():
    sys.exit(main())
