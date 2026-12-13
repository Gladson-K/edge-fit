# EdgeFit: Business Analysis

> Status: working hypotheses for validation. Nothing here is market research data; no market-size
> figures are claimed. Section 9 lists what must be verified with real users before investing further.

## 1. Problem

Teams deploying neural networks to edge hardware (phone/automotive/IoT NPUs, MCUs) follow a painful loop:

1. Train and export a model (usually to ONNX).
2. Push it into a vendor toolchain (converter, quantizer, compiler).
3. Fail late with a cryptic error (unsupported op, dynamic shape, bad dtype, memory overflow).
4. Hand-edit the model or re-export, then repeat. Each cycle costs minutes to hours, and the first failure
   often hides the next five.

Model architecture decisions (e.g. choosing LayerNorm/GELU-heavy transformers, or dynamic shapes) are made
**before** anyone knows whether the target can run them. By the time it is discovered, schedules have slipped.

## 2. Target customers

| Segment | Who | Pain | Buying power |
|---|---|---|---|
| Primary | ML/embedded engineers at companies shipping on-device AI (automotive, robotics, mobile, wearables, industrial) | Slow deploy iteration, many targets | Team/Dept budget |
| Secondary | Model-zoo / AI-platform teams who onboard many models | Repeated manual triage per model | Platform budget |
| Tertiary | Hardware/SDK vendors | Support burden from "why does my model fail" tickets | Partnership |
| Community | Students, hobbyists, TinyML makers | Learning what runs where | Free tier |

**Beachhead:** ML engineers onboarding third-party/research models (e.g. from open model hubs) onto NPUs, since
they hit unfamiliar architectures constantly and benefit most from fast triage.

## 3. Solution and unique angle

EdgeFit is a **vendor-neutral pre-flight analyzer**: one command, before any vendor toolchain, answering
*"will this model deploy on target X, what breaks, what is the fix, and roughly how big/fast?"*

What makes it different from the alternatives:

- **Before the toolchain, not inside it.** Vendor converters only report problems for their own hardware, late.
- **Target profiles as data.** Capabilities live in plain JSON, so teams encode their own hardware/SDK
  limits, share them, and version them. Profiles are the long-term moat (community and vendor-contributed).
- **Actionable output.** Every finding carries a concrete fix, not just an error.
- **CI-native.** `--fail-on` / `--fail-under` turn deployability into a regression gate, so architecture
  changes that break deployment are caught in the pull request.
- **Multi-target comparison.** One command ranks a model across targets to guide hardware selection.

## 4. Competitive landscape (qualitative)

| Alternative | What it does | Gap EdgeFit fills |
|---|---|---|
| Vendor SDK converters/compilers | Convert and compile for one vendor | Late failures, single-vendor, cryptic errors |
| Model viewers (e.g. Netron) | Visualize graphs | No deployability judgment |
| ONNX checker / runtime tooling | Validate the format / run models | Doesn't know target hardware limits |
| Hosted edge-ML platforms | End-to-end train/deploy, often proprietary | Heavyweight, lock-in; EdgeFit is a lightweight, local, scriptable linter |
| Internal scripts at big teams | Ad-hoc op-support checks | Unmaintained, not shared, no scoring/CI integration |

Risk: a vendor or platform could add a similar feature to their own tool. Mitigation: neutrality across vendors,
and community-owned profiles that no single vendor will build.

## 5. Business model (open core)

- **Free / open source (MIT):** CLI, built-in illustrative profiles, JSON/Markdown reports, custom profiles.
  Goal: adoption and a de-facto profile format.
- **Paid, team tier (planned):** shared profile registry with versioning, org dashboards and trend tracking,
  GitHub/GitLab PR comments, policy gates, SSO/audit.
- **Paid, vendor tier (planned):** vendor-verified profiles (maintained and tested against real silicon/SDKs),
  support SLAs.
- **Services:** onboarding/porting consulting for teams with urgent deployment deadlines, which doubles as customer discovery.

Pricing should be set only after interviews; a per-seat or per-repo subscription for the team tier is the default hypothesis.

## 6. Go-to-market

1. Publish on PyPI and GitHub with strong README and a reproducible demo (`edgefit demo`).
2. Write "why did my model fail on the NPU" technical posts using real failure cases; these are searched for.
3. Contribute community profiles and invite hardware users to PR their own targets.
4. Provide a ready GitHub Action to put EdgeFit in CI, since that is the stickiest touchpoint.
5. Direct outreach to teams onboarding many models; offer free triage reports in exchange for feedback.

## 7. Success metrics

| Stage | Metric |
|---|---|
| Validate | 10+ interviews; 5 teams run it on a real model; ≥3 say they would pay or adopt in CI |
| Adopt | Weekly active CLI users, repos with EdgeFit in CI, community-contributed profiles |
| Trust | Agreement rate between EdgeFit verdict and real toolchain result on a benchmark model set |
| Monetize | Team-tier trials converting to paid |

**Trust is the critical metric.** A pre-flight tool is only valuable if its verdicts match reality, so a
benchmark suite comparing predictions with actual vendor-toolchain outcomes is the highest-priority follow-up.

## 8. Risks and mitigations

| Risk | Impact | Mitigation |
|---|---|---|
| Profiles inaccurate/outdated vs real SDKs | Loss of trust | Version profiles, mark verified vs community, benchmark against real toolchains |
| ONNX-only scope excludes PyTorch/TFLite-first teams | Smaller reach | Roadmap: TFLite and PyTorch export inputs |
| Vendors build competing features | Commoditization | Neutrality + community profile ecosystem |
| Heuristic latency estimates misread as benchmarks | Wrong decisions | Clearly labeled "compute-bound lower bound" everywhere |
| Small, specialist audience | Slow growth | Open-source adoption, services revenue to fund early stage |

## 9. Assumptions to validate (before scaling investment)

1. Teams really lose significant time to late toolchain failures (quantify hours per model).
2. They would run a pre-flight check if its verdicts were trustworthy.
3. Profiles can be maintained accurately enough, and by whom (community vs vendors).
4. CI gating is something teams will adopt rather than treat as noise.
5. A team tier is worth paying for versus the free CLI.

## 10. Roadmap summary

See `VERSION.md`. Near term: accuracy-sensitivity analysis, TFLite input, richer profile library, GitHub Action,
and a benchmark harness comparing predictions to real toolchain outcomes.
