"""Command-line interface."""
import argparse
import sys
from pathlib import Path

from . import __version__
from .analyzer import ModelError, analyze_model
from .fixshape import fix_shapes, parse_shape_arg
from .profiles import ProfileError, builtin_names, load_builtin, load_file
from .report import render_compare, render_json, render_markdown, render_text
from .rules import evaluate

RENDER = {"text": render_text, "json": render_json, "md": render_markdown}


def _profile(args):
    return load_file(args.profile) if args.profile else load_builtin(args.target)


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
        print(f"{n:<10} {p.precision:<5} {len(p.supported_ops):>3} ops  {p.description}")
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


def build_parser():
    p = argparse.ArgumentParser(prog="edgefit", description="Pre-flight deployability analysis for edge AI models.")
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
    return p


def main(argv=None) -> int:
    args = build_parser().parse_args(argv)
    try:
        return args.fn(args)
    except (ModelError, ProfileError) as e:
        print(f"error: {e}", file=sys.stderr)
        return 2


def entry():
    sys.exit(main())
