# OPSD metrics report (task 3.8)

`reports/train/opsd-metrics.md` is generated from one OPSD run's MLflow history by
`src/cx_voice/eval/opsd_report.py`, from the template `reports/train/opsd-metrics.template.md`.
Edit the template, not the generated file.

```bash
uv run python -m cx_voice.eval.opsd_report --run-id <run id> \
  [--drift reports/eval/drift-<name>.json] [--out reports/train/opsd-metrics.md]
```

- `--run-id`: the `cxv train run` parent (`cxv.kind=train`) or its `train.swift` child. ms-swift
  and the `cxv_opsd_metrics` callback (task 3.5) log on the child; the script finds it from the
  parent and reads the parent's tags (persona version and sha256, task 3.6) too.
- `--drift`: the JSON written by `python -m cx_voice.eval.drift score` (task 3.7). Without it the
  drift section says the check was not run.
- It only reads MLflow (no run is created). Exit 3 when the run is not a training run, has no
  `cxv/completion_*` metrics (an SFT run, or the callback was off), or the parent has no single
  `train.swift` child.

Sections: run tags; completion length, truncation, markdown and slop share (first, last, change,
min, max, then up to 12 evenly spread steps); the probe KL to the SFT start weights at each probe
step; the drift table; and "Reading", which states the measured changes and leaves owner notes to
fill by hand. There are no thresholds in the report: gates live in `configs/gates/thresholds.yaml`.
