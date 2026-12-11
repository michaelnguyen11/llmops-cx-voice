# OPSD training metrics: $run_name

<!-- Filled by `python -m cx_voice.eval.opsd_report` (task 3.8). Do not edit the generated file by hand; edit this template. -->

MLflow run `$run_id` (experiment `$experiment`), status $status, started $started.
Generated $generated from the run's metric history.

## Run

| Field | Value |
|---|---|
$run_table

## Completions during training

Logged by the `cxv_opsd_metrics` callback every `logging_steps` from the rollouts ms-swift records
with `log_completions` (`cxv/completion_*`). Lengths are in tokens, measured on the decoded text
(approximate). Markdown share: replies with bullets, numbered items, `#` headers or bold. Slop
share: replies with at least one phrase from `resources/slop_phrases.txt`.

| Metric | First (step) | Last (step) | Change | Min | Max |
|---|---|---|---|---|---|
$completion_summary

$completion_steps

## KL to the start weights on the probe set

KL(policy ‖ start weights), exact over the vocabulary, per completion token. The start weights
are $reference. Probe: $probe_n fixed prompts (sha256 `$probe_sha`), one completion each,
sampled at T=1 every `kl_every` steps. Compare runs only when the probe sha256 matches.

$probe_table

## Tool and policy drift

$drift_section

## Reading

$reading
