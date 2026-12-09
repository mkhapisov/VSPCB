# VSPCB Codex Harness

- Use the [README](README.md) for the current setup, entry points, model defaults, and output formats.
- Use the [CV quality gates](docs/harness/QUALITY_GATES.md) for viewer changes, benchmarks, artifact cleanup, and portable handoffs.
- Keep one-off scripts in the chat's `work/` directory or another scratch directory. The viewer reads saved run reports from this checkout's `outputs/`, where it also finds local assets needed by those reports.
