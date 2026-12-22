"""Model card of a published version (task 5.1, NFR-7).

The card is ``README.md`` at the root of the model-repo tag ``vK``. It names only non-secret
facts: coordinates, lineage, the output filter version, licences and the limits of use.
"""

from __future__ import annotations

from collections.abc import Mapping, Sequence
from dataclasses import dataclass, field

import yaml


@dataclass(frozen=True)
class CardInfo:
    model_repo: str
    tag: str  # model-repo tag vK
    mlflow_version: str  # registry version number
    base_model: str
    base_revision: str
    train_run_id: str
    adapter_path: str  # runs/<train_run_id>
    adapter_revision: str  # model-repo commit of the adapter push
    dataset_repo: str
    dataset_revision: str
    dataset_tag: str | None
    dataset_approved: bool
    licenses: Mapping[str, Sequence[str]] = field(default_factory=dict)
    candidate_register_run: str | None = None
    config_hash: str | None = None
    filter_version: str = ""  # cx_voice.eval.output_filter.FILTER_VERSION at publish time
    gate_filter_version: str | None = None  # cxv.filter_version tag the gate certified
    gate_run_id: str | None = None  # cxv.gate.run_id: report at artifact gate/report.json
    export_job_id: str | None = None
    published_at: str = ""


def _dataset_line(info: CardInfo) -> str:
    tag = f"tag `{info.dataset_tag}`" if info.dataset_tag else "no `vN` tag found"
    status = "approved" if info.dataset_approved else "NOT approved"
    return f"`{info.dataset_repo}` at `{info.dataset_revision}` ({tag}, {status})"


def _licence_rows(licenses: Mapping[str, Sequence[str]]) -> list[str]:
    if not licenses:
        return ["- Row-level licences: not recorded in the dataset manifest."]
    return [f"- {src}: {', '.join(lic) or 'n/a'}" for src, lic in sorted(licenses.items())]


def render_card(info: CardInfo) -> str:
    """The full ``README.md``: YAML front matter plus the sections reviewers look for."""
    front = yaml.safe_dump(
        {
            "base_model": info.base_model,
            "library_name": "transformers",
            "license": "other",
            "tags": ["cx-voice", "internal-only", info.tag],
        },
        sort_keys=False,
    )
    lines = [
        f"---\n{front}---",
        "",
        f"# {info.model_repo.split('/')[-1]} `{info.tag}`",
        "",
        "**Internal use only (NFR-7).** Trained on data with row-level licences; do not "
        "redistribute this model without a licence review.",
        "",
        "| Field | Value |",
        "|---|---|",
        f"| Model repo / tag | `{info.model_repo}` / `{info.tag}` |",
        f"| MLflow version | `{info.mlflow_version}` |",
        f"| Base model | `{info.base_model}` at `{info.base_revision}` |",
        f"| Train run | `{info.train_run_id}` (adapter `{info.adapter_path}` at "
        f"`{info.adapter_revision[:12]}`) |",
        f"| Dataset | {_dataset_line(info)} |",
        f"| Config hash | `{info.config_hash or 'n/a'}` |",
        f"| Candidate register run | `{info.candidate_register_run or 'n/a'}` |",
        f"| Output filter | gate certified with filter {info.gate_filter_version or 'n/a'}; "
        f"served behind output filter {info.filter_version} (>= certified) |",
        f"| Gate run | `{info.gate_run_id or 'n/a'}` (report: artifact `gate/report.json`) |",
        f"| Export job | `{info.export_job_id or 'n/a'}` |",
        f"| Published | {info.published_at or 'n/a'} |",
        "",
        "## Contents",
        "",
        "- `adapter/`: the LoRA adapter, with `lineage.json` and `resolved.yaml`.",
        "- `merged/`: the adapter merged into the base model (`swift export --merge_lora`).",
        "- `README.md`: this card.",
        "",
        "## Use",
        "",
        "- Thinking is off for training, evaluation and serving.",
        f"- Replies are served behind the output filter `{info.filter_version}` (ADR-020); "
        "do not use the raw model output for customers.",
        "- The model never claims to be human; the L1 `claims_human` check is a hard limit.",
        "",
        "## Licences",
        "",
        *_licence_rows(info.licenses),
        "",
        "Gate results and the L1/L2 reports of this version are in MLflow (the gate run above).",
        "",
    ]
    return "\n".join(lines)
