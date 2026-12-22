# Reviewing a CX Voice PR

Used by the reviewer session started for each PR (not the Claude PR review on GitHub) and anyone reviewing by hand. End with a verdict on the exact head SHA you reviewed: approve to merge, or the findings to fix.

**A finding is a failure only if it can cause one of these:** a wrong dataset, gate or alias
(bad rows published, a gate that passes what it should fail); data, weights or a secret
reaching git, a log or the Hub by mistake; a GPU job that can run out of the GB10's unified
memory; a change to a shared contract outside a `contract:` PR; lost lineage (an MLflow run
without its `cxv.session`/`cxv.task`/`cxv.pr` tags, a report without run ids); or a reply
where the model claims to be human.

**Evidence:** every finding names a file and line, says what goes wrong and when, and quotes the
code. No line, no finding.

**Skip what CI already checks:** ruff, formatting, mypy and the CPU tests all run in
`scripts/check.sh`. Don't restate them; do say when a change has no test for its new behaviour.

**Nits:** at most five, after the failures, marked as nits.

**Verdict:** list blocking findings first. Approve only with none open and `scripts/check.sh` green.
