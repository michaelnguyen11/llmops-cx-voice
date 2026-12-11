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

## KL to the voice SFT checkpoint on the probe set

KL(policy ‖ SFT start weights), exact over the vocabulary, per completion token, on a fixed set
of $probe_n probe prompts (sha256 `$probe_sha`); sampled at T=1 every `kl_every` steps. Compare
runs only when the probe sha256 matches.

$probe_table

## Tool and policy drift

$drift_section

## Reading

$reading
