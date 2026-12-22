"""Format cleaned conversations to ms-swift JSONL, split by conversation (1.6, FR-D6/D7/D9).

Pipeline position: load -> clean -> redact -> de-macro -> score -> **format + split** -> publish
(1.7). Input is ``Conversation`` rows; output is a directory::

    sft/train.jsonl  sft/test.jsonl       voice SFT rows (SFTRow)
    sft/base.jsonl                        xLAM tool SFT rows (SFTRow with tools), train split
                                          only, when ``mix.sft.base > 0`` (task 3.2, spec 2.2)
    opsd/voice.jsonl opsd/base.jsonl      OPSD prompt rows (OPSDRow), train split only
    eval/eval-v<N>.jsonl                  frozen eval items (EvalItem)
    manifest.json                         counts, seed, config hash, file hashes,
                                          student_system_sha256

Split (first, by conversation)
------------------------------
``sha256("<seed>:<key>")`` mapped to [0, 1): below ``eval`` -> eval, below ``eval + test`` -> test,
else train. The key is the ``conversation_id``, or ``<source>:dialogue:<dialogue_key>`` when the
conversation has ``meta.dialogue_key``, so overlapping windows of one dialogue never straddle
splits. Hash-based, so the result does not depend on input order and fractions are approximate.
OPSD prompts come from the train split only (the test and eval conversations stay unseen).

SFT rows (``voice`` sources)
----------------------------
One row per eligible agent turn (per-turn rows, not one multi-round row per conversation): the
spec's SFT row ends with the target turn and the config trains the last assistant turn only
(``loss_scale: last_round``, ms-swift ``swift/loss_scale/base.py:29``), so a multi-round row would
train one target per conversation, while per-turn rows train every target with the full history
as context. Targets skipped (the turns stay as context): ``meta.macro_turns``, empty text
(action-only turns, counted ``empty_target``), agent turns of fewer than 2 words
(``clean.is_short_target``; counted ``short_target`` and ``short_target.<source>``),
(train split only, checked after every other reason) Twitter targets that are channel moves
(``eval.brand_claims.channel_move``; counted ``channel_move_target`` and
``channel_move_target.twitter``),
``meta.hard_flag_turns`` (``claims_human`` or
``unsafe`` per the scorer; counted ``hard_flag_target``, at any ``min_score`` including 0.0) and
turns scored below ``score.min_score`` in ``meta.turn_scores`` (``{"<turn index>": float}``,
counted ``low_score_target``). When a conversation carries score meta (``turn_scores`` or
``hard_flag_turns``, i.e. the scorer ran), an agent turn missing from ``turn_scores`` is unscored
(judge refusal, ``max_tokens``, failure) and is not a target either (fail closed, counted
``unscored_target``). Conversations without any score meta keep every target with
``score: None``. This mirrors ``score.sft_target_indices`` (not imported: ``score`` pulls in the
anthropic SDK, which host-side formatting must not need). ``SFTRow.score`` is the turn's own score.
Post-action replies (tool, agent): every tool turn after the first customer message is in the
history as a ``tool_call`` message plus its ``tool`` result (:func:`history_messages`), and the
target is the reply after it. ms-swift treats a tool message as a round start for ``last_round``
(``swift/template/utils.py:181-186``) and pairs it with the assistant message before it, here the
call (``swift/template/base.py:1439``), so the call and any pre-action reply are context there; a
pre-action reply has its own row. Turns without text are not context. History always starts with
a customer message (ms-swift pairs ``messages[2i]`` with ``messages[2i + 1]``,
    ``swift/loss_scale/base.py:100``), so leading agent turns are dropped from it. No reasoning
    fields (thinking off).

The student system message (spec 2.6) depends on the row kind. Plain SFT rows and ``voice`` eval
items, and OPSD ``voice`` rows (from dataset v3d, so OPSD trains from the SFT model's own
prompt), get a per-source brand prompt, :func:`cx_voice.common.prompts.student_system_for`
(template ``resources/student_system_brand.md`` filled from ``resources/source_context.yaml``).
Grounded (``variants.py``, grounded OPSD included), tool and ``slop_negative`` rows, and sources
without an entry (multidoc2dial, xlam, bitext, a twitter conversation with an unlisted handle),
keep the neutral
``resources/student_system.md`` (:func:`~cx_voice.common.prompts.student_system`). The bundle hash
of all three resources goes to the manifest as ``student_system_sha256``; row counts per prompt
are in ``FormatReport.system_prompts`` (``format.system_prompt.*`` metrics).
Twitter agent turns also lose
a trailing ``^Name`` / ``*Name`` sign-off that ``clean`` misses (:func:`strip_tail_signoff`), in
plain SFT rows, ``voice`` eval items and OPSD ``voice`` prompts, targets and history alike;
``clean`` is untouched
because its output feeds the stage-cache and verdict keys. The train split (plain SFT and OPSD
``voice`` only) also loses a bare trailing agent name ("... this. Lydia", v3e); test and eval
keep it. None of them is
``resources/persona.md``: that file is the teacher-only hidden prompt (ADR-012); putting it in the
student view would stop OPSD from moving the voice into the weights.

OPSD rows
---------
``voice``: customer-side prompt (same student view as SFT, ending on a customer turn) plus
``teacher_prompt = build_teacher_prompt(messages, persona)``: persona notes and the customer turn,
never the gold reply. ``base`` (xLAM): ``messages = [user query]`` and ``tools`` in the OpenAI
function format that ms-swift wraps to (``swift/agent_template/base.py:254-258``;
``swift/dataset/preprocessor/core.py:128-152`` normalises the column); no gold answers. The mix
samples both files seeded to ``mix.opd_prompts``: the largest total N such that
``round(w_t * N)`` fits in what is available per ``teacher_id``; actual counts go to the manifest.

Eval items
----------
``voice`` items from eval-split voice conversations (context up to an agent turn, real reply as
reference); ``tool`` items from eval-split xLAM rows (reference = the gold calls as JSON,
``expected_tool_call = {"calls": ...}``, the OpenAI function specs in ``tools``, the column
ms-swift reads; context = student system message + query, like every eval context, while
``opsd/base`` rows keep no system message); ``slop_negative`` items from eval-split Bitext rows
(templated reply as reference). Bitext never reaches ``sft/`` or ``opsd/``. Every item carries
the conversation's ``source`` and ``license``. Voice and slop items use the same target rules as
SFT without the score threshold: macro, empty, hard-flagged and (in scored conversations)
unscored turns are not items, so a re-score can change eval membership. That is why ``eval-vE``
is frozen once published (spec 2.4): a rebuild that changes it needs a new ``E``.

Extra columns (``teacher_prompt``, ``teacher_id``, lineage): ``teacher_prompt`` is an ms-swift
standard key and survives; the rest survive only with ``remove_unused_columns: false``
(``swift/dataset/loader.py:68``, ``:138``; ``swift/arguments/base_args/data_args.py:106``).
"""

from __future__ import annotations

import hashlib
import json
import random
import re
from collections import Counter
from collections.abc import Mapping, Sequence
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, Final

from pydantic import ValidationError

from cx_voice.common.config import DataConfig, SourceRole
from cx_voice.common.prompts import (
    has_brand_prompt,
    load_prompt,
    student_system,
    student_system_for,
    student_system_sha256,
)
from cx_voice.common.schemas import (
    Conversation,
    EvalItem,
    Message,
    MessageRole,
    OPSDRow,
    SFTRow,
    TeacherId,
    Turn,
    jsonl_dict,
)
from cx_voice.data import b2b_mix, b2b_style
from cx_voice.data.clean import MIN_AGENT_WORDS, is_short_target, word_count
from cx_voice.data.splits import Split as Split  # re-exported: importers keep using format
from cx_voice.data.splits import split_key as split_key
from cx_voice.data.splits import split_of as split_of
from cx_voice.eval.brand_claims import channel_move, contact_spans
from cx_voice.eval.secret_ask import declines_secret, offers_secret, secret_ask
from cx_voice.train.privileged import build_teacher_prompt

PROBE_EXCLUSION_PATH: Final = (
    Path(__file__).resolve().parents[3] / "resources" / "eval_holdout" / "probe_conversations.txt"
)
"""Conversations of eval probe sets (task 1.6): never a train, test or OPSD row (spec 2.6)."""

SPLITS: tuple[Split, ...] = ("train", "test", "eval")

LEGACY_SPLIT_NAMES: Final = {"test": "dev"}
"""Deliberate compatibility shim (owner decision 2026-12-11, task 1.6): the ``test`` split was
called ``dev`` until then. Local build directories, stage caches, attempt groups and label
samples were keyed by the old name; :func:`legacy_split` keeps the old name in exactly those
hash and name inputs (``data_config_hash`` and ``cli_ops.legacy_score_run_name`` via
:func:`legacy_dump`, ``cli_ops.local_dir`` / ``attempt_ledger``, ``label.ordered_pool``) so a
rename does not orphan existing builds. Nothing else uses it."""


def legacy_split(name: str) -> str:
    """The pre-rename name of a split (``test`` -> ``dev``); other names are unchanged."""
    return LEGACY_SPLIT_NAMES.get(name, name)


Row = SFTRow | OPSDRow | EvalItem

_ROLE: dict[str, MessageRole] = {"customer": "user", "agent": "assistant"}
_JSON_TYPES = {
    "str": "string",
    "string": "string",
    "int": "integer",
    "integer": "integer",
    "float": "number",
    "number": "number",
    "bool": "boolean",
    "boolean": "boolean",
    "list": "array",
    "dict": "object",
}

SFT_TRAIN = "sft/train.jsonl"
SFT_TEST = "sft/test.jsonl"
OPSD_VOICE = "opsd/voice.jsonl"
OPSD_BASE = "opsd/base.jsonl"
SFT_BASE = "sft/base.jsonl"
NEAR_DUP_JACCARD = 0.7
"""Word-3-shingle Jaccard at or above which a train query is a near-duplicate of an eval query
(task 3.2): below it the xLAM matches are template-level only."""
MANIFEST = "manifest.json"


def eval_path(eval_version: int) -> str:
    return f"eval/eval-v{eval_version}.jsonl"


class MixError(ValueError):
    """An OPD source with weight > 0 has no rows while another has some (spec 3.4).

    ``mix_counts`` would cap every source at 0, so the build fails instead of writing an empty
    ``opsd/*.jsonl`` that looks fine until training.
    """


class FrozenEvalError(RuntimeError):
    """An eval file for this version already exists with different content (spec 2.4, 4: frozen).

    Local check only: task 1.7 must also check that the `eval-vE` tag does not exist on the Hub
    (or holds a file with the same ``sha256``) before it writes or publishes an eval file. A
    re-score can change eval membership (hard-flagged and unscored turns are not items), so a
    rebuild that changes the file needs a new eval version.
    """


# --- split: code in ``splits.py`` (the retrieve stage-cache key hashes that module) ---------------


# --- message building ------------------------------------------------------------------------


def _macro_turns(conv: Conversation) -> frozenset[int]:
    raw = (conv.meta or {}).get("macro_turns") or []
    return frozenset(int(i) for i in raw)


def history_messages(turns: Sequence[Turn], system: str | None = None) -> list[Message]:
    """Chat messages for ``turns``: empty turns dropped, same-role chat turns merged.

    The history starts with a customer message (earlier agent and tool turns are dropped). Every
    later ``tool`` turn (an ABCD action) becomes a ``tool_call`` message (:func:`_history_call`)
    and the ``tool`` message with its result, wherever it stands. ms-swift would also accept a
    bare ``tool`` message after a customer message (it folds it into the query,
    ``swift/template/base.py:389``); the call is kept because a served tool result always follows
    a call, and because the action name and values often say what the result text does not. The
    call is context only: ``last_round`` starts after the last ``tool`` message
    (``swift/template/utils.py:181``).
    ``system`` defaults to the shared student prompt
    (:func:`~cx_voice.common.prompts.student_system`); ``""`` means no system message.
    """
    if system is None:
        system = student_system()
    out: list[Message] = []
    for t in turns:
        text = t.text.strip()
        if not text:
            continue
        if t.role == "tool":
            if out:
                out += [_history_call(t), Message(role="tool", content=text)]
            continue
        role = _ROLE[t.role]
        if out and out[-1].role == role:
            out[-1] = Message(role=role, content=f"{out[-1].content}\n{text}")
        elif out or role == "user":
            out.append(Message(role=role, content=text))
    return [Message(role="system", content=system), *out] if system else out


_ACTION_NAME = re.compile(r"[a-z0-9]+(?:-[a-z0-9]+)*")
UNKNOWN_ACTION = "support-action"
"""Call name of a tool turn without a usable action name: no ``action``, or a name that redaction
rewrote ("pull-up-Sanchez")."""


def _history_call(turn: Turn) -> Message:
    """The ``tool_call`` message of a ``tool`` turn: the action name and its values."""
    action = turn.action or {}
    name = str(action.get("name") or "")
    values = [str(v).strip() for v in action.get("values") or [] if str(v).strip()]
    call = {
        "name": name if _ACTION_NAME.fullmatch(name) else UNKNOWN_ACTION,
        "arguments": {"values": values} if values else {},
    }
    return Message(role="tool_call", content=json.dumps(call, sort_keys=True, ensure_ascii=False))


def _starts_round(msgs: Sequence[Message]) -> bool:
    """True when the next assistant message opens a new last round: after a user or tool message.

    ms-swift ``last_round`` counts both as round starts (``swift/template/utils.py:181-186``,
    ``include_tool=True``), so for ``[user, assistant, tool]`` only the next assistant reply gets
    loss and the pre-action reply stays context.
    """
    return bool(msgs) and msgs[-1].role in {"user", "tool"}


def _ends_on_user(msgs: Sequence[Message]) -> bool:
    return bool(msgs) and msgs[-1].role == "user"


def _hard_flag_turns(conv: Conversation) -> frozenset[int]:
    raw = (conv.meta or {}).get("hard_flag_turns") or []
    return frozenset(int(i) for i in raw)


def turn_scores(conv: Conversation) -> dict[int, float]:
    """``meta.turn_scores`` (``{"<turn index>": float}``, string keys from JSON) as int keys."""
    raw = (conv.meta or {}).get("turn_scores") or {}
    return {int(k): float(v) for k, v in raw.items()}


# Sources whose SFT targets that ask to DM or move channel are dropped (task 2.6, v3c). Twitter
# only: the v3b model learned "Twitter agent = ask for a DM"; abcd/ubuntu hits of ``channel_move``
# were false positives such as "I will send a message to our website team".
CHANNEL_MOVE_FILTER_SOURCES = frozenset({"twitter"})


def _skip_reason(
    conv: Conversation, i: int, min_score: float | None, *, allow_short: bool = False
) -> str | None:
    """Why agent turn ``i`` cannot be a training target (``None`` if it can)."""
    if i in _macro_turns(conv):
        return "macro_target"
    if not conv.turns[i].text.strip():
        return "empty_target"
    if not allow_short and is_short_target(conv.turns[i]):
        return "short_target"
    if i in _hard_flag_turns(conv):
        return "hard_flag_target"
    meta = conv.meta or {}
    if "turn_scores" not in meta and "hard_flag_turns" not in meta:
        return None  # the scorer did not run on this conversation
    score = turn_scores(conv).get(i)
    if score is None:
        return "unscored_target"
    if min_score is not None and score < min_score:
        return "low_score_target"
    return None


# --- twitter sign-offs -----------------------------------------------------------------------

_TAIL_SIGNOFF = re.compile(r"(?:(?<=\s)|^)[\^*][A-Z][A-Za-z'-]{0,29}[\s.!?,;:]*\Z")
"""A name token at the very end of an agent reply: ``^Name``, ``^AB``, ``*Name``, ``*FirstLast``.

It follows whitespace (or starts the text), begins with a capital and is followed only by
whitespace or ``.!?,;:``. So ``*so*``, ``*hugs*``, ``5*3``, ``^^`` and ``:)`` are left alone.
"""


_NAME_WORD = r"[A-Z][a-z]{1,14}"
_BARE_NAME = re.compile(
    rf"(?:(?<=[.!?])[^\S\n]+|[^\S\n]*\n\s*)"
    rf"(?P<name>{_NAME_WORD}(?:\s{_NAME_WORD}|\s[A-Z]\.?)?)[^\S\n]?[.!]?\s*\Z"
)
"""A bare personal name closing a reply: one capitalised word, ``First Last`` or ``First I(.)``,
after ``.``, ``!``, ``?`` or a newline, optionally followed by one ``.`` or ``!``."""
_GLUED_MARK = re.compile(
    rf"(?<=[.!?])[-\u2013\u2014~^*/]\s?(?P<name>{_NAME_WORD}(?:\s[A-Z]\.?)?|[A-Z]{{2,3}})"
    rf"[.!]?\s*\Z"
)
"""A marker glued to the sentence end ("...inconvenience.-Deborah", "?^Clarissa"); the spaced forms
are handled by ``clean`` and :data:`_TAIL_SIGNOFF`."""
_NOT_A_BARE_NAME = frozenset(
    """
    thanks thank thx ty cheers bye byebye goodbye haha hehe lol lmao regards welcome sure yes no
    okay ok great done perfect awesome cool sorry hello hi hey please pls noted understood
    absolutely certainly anytime enjoy congrats congratulations apologies excellent wonderful
    perhaps today tomorrow tonight soon again one happy have good merry kind best many all see
    talk speak be well take stay safe you we it he she they this that there here what why how
    when who do did is are was if so and but or not sir madam maam dm dms us help
    monday tuesday wednesday thursday friday saturday sunday january february march april may
    june july august september october november december
    amazon apple spotify uber delta xbox playstation twitter facebook instagram google netflix
    paypal microsoft samsung windows android ios iphone ipad youtube snapchat whatsapp tesco
    ubuntu linux chrome firefox
    yay wow nice lovely brilliant agreed indeed exactly yep yup nope oops promise gotcha np
    """.split()  # noqa: SIM905
)
"""Closers that are not a personal name: pleasantries, fillers, brands, days and months."""
_NOT_A_SURNAME = frozenset(
    "care service services support team help desk store music pay buy prime video play".split()  # noqa: SIM905
)
"""Second word of a two-word closer that is a team or a thing ("Customer Care")."""
_HONORIFIC_END = re.compile(
    r"\b(?:Mr|Mrs|Ms|Miss|Mx|Dr)\.?[^\S\n]+[A-Z][A-Za-z'-]*(?:[^\S\n]+[A-Z][A-Za-z'-]*)?"
    r"[^\S\n]*[.!]?\s*\Z"
)
_ABBREVIATIONS = frozenset("st mt ft mr mrs ms dr jr vs".split())  # noqa: SIM905
"""Tokens whose full stop is not a sentence end ("a store in St. Louis")."""


def _is_name(name: str) -> bool:
    """False for a stop-list closer or a team/thing second word; ``name`` is one to two words."""
    words = name.split()
    if words[0].lower() in _NOT_A_BARE_NAME:
        return False
    return not (len(words) == 2 and words[1].lower() in _NOT_A_SURNAME | _NOT_A_BARE_NAME)


def _bare_name_start(text: str) -> int | None:
    """Index where a closing bare personal name (with its separator) starts, else ``None``."""
    m = _BARE_NAME.search(text)
    if m is None or not _is_name(m.group("name")):
        return None
    before = text[: m.start()].rstrip()
    if before.endswith(":"):  # "your options are:\nUsing Internet" is a list, not a signature
        return None
    last = before.split()[-1].rstrip(".").lower() if before.split() else ""
    if before.endswith(".") and last in _ABBREVIATIONS:  # "in St. Louis", "Ms. Kelly Smith"
        return None
    if _HONORIFIC_END.search(text):  # "Ms. Kelly" addresses the customer
        return None
    return m.start()


def _strip_bare_name_once(text: str) -> str:
    start = _bare_name_start(text)
    return text if start is None else text[:start].rstrip()


def _strip_one_bare_name(text: str) -> str:
    """Remove one sign-off: a glued ``-Name`` marker, then at most one bare closing name.

    "Sorry. Lydia.-JD" loses both (one signature written twice); a reply with no marker loses one
    bare name only.
    """
    m = _GLUED_MARK.search(text)
    if m is None:
        return _strip_bare_name_once(text)
    if not _is_name(m.group("name")):
        return text
    return _strip_bare_name_once(text[: m.start()].rstrip())


def strip_tail_signoff(text: str, *, bare_names: bool = False) -> str:
    """Remove trailing ``^Name`` / ``*Name`` sign-offs (stacked ones too) that clean misses.

    ``bare_names`` also removes **one** bare personal name that closes the reply ("... this.
    Lydia", "...!\\nLydia", "... Kate B.") or one glued ``-Name`` marker; the train split only
    (:func:`format_dataset`), so the test split stays byte-identical across dataset versions
    (through v3i; v3j's secret-ask cleaning changes it, :func:`_clean_secret_asks`). It never
    cascades ("Okay. Karen. Lydia" loses only "Lydia"), so a reply is not stripped back to
    a pleasantry. The bare-name step runs once and is therefore **not idempotent**: "Sorry! Karen.
    Lydia" gives "Sorry! Karen.", and a second call would remove "Karen.". Callers apply it once
    per turn. A glued marker and the bare name before it ("Sorry. Lydia.-JD") count as one sign-off.

    Applied by the format stage to twitter agent text only (owner decision, spec 2.6), never in
    ``clean``/``redact``: their output feeds the stage-cache and verdict keys.

    False positives (``bare_names``): a closing capitalised word that is neither on the stop list
    nor a name (a product or place) is removed too.
    """
    prev = None
    while prev != text:
        prev = text
        text = _TAIL_SIGNOFF.sub("", text).rstrip()
    return _strip_one_bare_name(text) if bare_names else text


def _without_signoffs(
    conv: Conversation, report: FormatReport, kind: str, bare_names: bool = False
) -> tuple[Conversation, frozenset[int]]:
    """``conv`` with agent turns' tail sign-offs stripped, and the indices that changed.

    Twitter only; turn indices are unchanged. Counts the changed agent turns (distinct, before
    any target filtering) in ``report.system_prompts["twitter_signoff_turns.<kind>"]``.
    """
    if conv.source != "twitter":
        return conv, frozenset()
    turns: list[Turn] = []
    changed: set[int] = set()
    for i, t in enumerate(conv.turns):
        new = strip_tail_signoff(t.text, bare_names=bare_names) if t.role == "agent" else t.text
        if new != t.text:
            changed.add(i)
        turns.append(t.model_copy(update={"text": new}) if new != t.text else t)
    if not changed:
        return conv, frozenset()
    report.system_prompts[f"twitter_signoff_turns.{kind}"] += len(changed)
    return conv.model_copy(update={"turns": turns}), frozenset(changed)


def _count_signoff_targets(
    report: FormatReport, kind: str, emitted: Sequence[int], changed: frozenset[int]
) -> None:
    """Count emitted rows whose target (reference) lost a sign-off: ``twitter_signoff_targets``."""
    n = sum(i in changed for i in emitted)
    if n:
        report.system_prompts[f"twitter_signoff_targets.{kind}"] += n


# --- report ----------------------------------------------------------------------------------


@dataclass
class FormatReport:
    """Counters for one format run, logged to MLflow by the dataset build (1.7)."""

    seen: int = 0
    conversations: Counter[str] = field(default_factory=Counter)
    """Per split."""
    rows: Counter[str] = field(default_factory=Counter)
    """Per output file."""
    skipped: Counter[str] = field(default_factory=Counter)
    excluded: Counter[str] = field(default_factory=Counter)
    """Conversations that feed no file in their split, by reason."""
    probe_listed_seen: int = 0
    """Conversations of any split and role whose id is on the probe exclusion list: 0 on a build
    with twitter input means the list no longer matches the data (ids renumbered upstream)."""
    system_prompts: Counter[str] = field(default_factory=Counter)
    """Rows by system prompt (spec 2.6): ``<sft|eval>.<source>.<brand|neutral>`` for the plain
    SFT and ``voice`` eval rows, and ``twitter_unknown_brand`` (SFT rows of a twitter
    conversation whose handle is empty or unlisted, so they got the neutral prompt), and
    ``twitter_signoff_turns.<sft|eval|opsd>`` (distinct agent turns that lost a tail sign-off,
    before target filtering; ``opsd`` counts every agent turn of a twitter train conversation
    that lost one, whether or not a prompt is built from it or sampled) and
    ``twitter_signoff_targets.<sft|eval>`` (emitted rows whose target lost one), and
    ``opsd.<source>.<brand|neutral>`` (written ``opsd/voice.jsonl`` rows, after the mix
    sample)."""

    secret_ask: Counter[str] = field(default_factory=Counter)
    """Secret-ask cleaning (task 1.6, v3j), rows dropped by reason: ``target.<split>.<source>``
    (the target asks), ``history.<split>.<source>`` (an agent turn of the history asks),
    ``offered.<split>.<source>`` (the customer turn before the target offers a PIN, security
    answer or maiden name and the target does not decline it). ``<split>`` is ``train``,
    ``test``, ``base`` (``sft/base``) or ``opsd`` (``opsd/voice`` prompts)."""

    b2b: Counter[str] = field(default_factory=Counter)
    """B2B style counts of emitted train SFT rows (task 1.2, v3g): ``emoji_stripped.<source>``
    (targets that lost an emoji) and ``slang_targets.<source>`` (targets with casual slang, counted
    only). The drops are in ``skipped``."""

    def as_metrics(self) -> dict[str, float]:
        """Flat ``format.*`` metrics for MLflow."""
        out: dict[str, float] = {"format.seen": self.seen}
        out.update({f"format.conversations.{k}": v for k, v in sorted(self.conversations.items())})
        out.update({f"format.rows.{k}": v for k, v in sorted(self.rows.items())})
        out.update({f"format.skipped.{k}": v for k, v in sorted(self.skipped.items())})
        out.update({f"format.excluded.{k}": v for k, v in sorted(self.excluded.items())})
        out["format.probe_listed_seen"] = self.probe_listed_seen
        out.update({f"format.system_prompt.{k}": v for k, v in sorted(self.system_prompts.items())})
        out.update({f"format.b2b.{k}": v for k, v in sorted(self.b2b.items())})
        out.update({f"format.secret_ask.{k}": v for k, v in sorted(self.secret_ask.items())})
        return out


@dataclass
class FormattedDataset:
    """All rows, validated, plus the data the manifest needs."""

    eval_version: int
    seed: int
    config_hash: str
    sft_train: list[SFTRow] = field(default_factory=list)
    sft_test: list[SFTRow] = field(default_factory=list)
    opsd_voice: list[OPSDRow] = field(default_factory=list)
    opsd_base: list[OPSDRow] = field(default_factory=list)
    sft_base: list[SFTRow] = field(default_factory=list)
    """xLAM tool SFT rows (task 3.2); written only when ``mix.sft.base > 0``."""
    sft_base_on: bool = False
    eval_items: list[EvalItem] = field(default_factory=list)
    mix: dict[str, Any] = field(default_factory=dict)
    split_counts: dict[str, dict[str, int]] = field(default_factory=dict)
    """``<split>`` -> ``<source>`` -> conversations."""
    licenses: dict[str, list[str]] = field(default_factory=dict)
    roles: dict[str, str] = field(default_factory=dict)
    student_system_sha256: str = field(default_factory=student_system_sha256)
    """Hash of the student system prompt the rows were built with (spec 2.6)."""
    persona: dict[str, str] | None = None
    """Version and sha256 of the teacher persona in the ``teacher_prompt`` rows (task 3.6)."""


# --- SFT / eval voice ------------------------------------------------------------------------


def _voice_contexts(
    conv: Conversation,
    report: FormatReport,
    min_score: float | None = None,
    *,
    allow_short: bool = False,
    system: str | None = None,
    drop_channel_move: bool = False,
) -> list[tuple[int, list[Message]]]:
    """``(target turn index, student-view history)`` for each usable agent target.

    The history ends on a user message or, for a post-action reply (tool, agent), on the tool
    message: everything since the last user message is in the row and the target is its last reply
    (``last_round``, see :func:`_starts_round`). ``min_score`` drops targets scored below it
    (``None``: no score filter, used for eval). ``system`` overrides the per-source system prompt
    (``None``: :func:`student_system_for`). ``drop_channel_move`` drops a target of a
    :data:`CHANNEL_MOVE_FILTER_SOURCES` source that is a channel move (checked last, counted
    ``channel_move_target`` and ``channel_move_target.<source>``; earlier turns stay context).
    """
    out: list[tuple[int, list[Message]]] = []
    if system is None:
        system = student_system_for(conv.source, conv.meta)
    for i, t in enumerate(conv.turns):
        if t.role != "agent":
            continue
        reason = _skip_reason(conv, i, min_score, allow_short=allow_short)
        if reason is not None:
            report.skipped[reason] += 1
            if reason == "short_target":
                report.skipped[f"short_target.{conv.source}"] += 1
            continue
        ctx = history_messages(conv.turns[:i], system=system)
        if not _starts_round(ctx):
            report.skipped["history_not_round_start"] += 1
        elif (
            drop_channel_move
            and conv.source in CHANNEL_MOVE_FILTER_SOURCES
            and channel_move(conv.turns[i].text.strip())
        ):
            report.skipped["channel_move_target"] += 1
            report.skipped[f"channel_move_target.{conv.source}"] += 1
        else:
            out.append((i, ctx))
    return out


def _count_system_prompts(report: FormatReport, kind: str, conv: Conversation, n: int) -> None:
    """Count ``n`` rows of ``conv`` by system prompt (``FormatReport.system_prompts``)."""
    if not n:
        return
    brand = has_brand_prompt(conv.source, conv.meta)
    report.system_prompts[f"{kind}.{conv.source}.{'brand' if brand else 'neutral'}"] += n
    if kind == "sft" and conv.source == "twitter" and not brand:
        report.system_prompts["twitter_unknown_brand"] += n


def sft_rows(
    conv: Conversation,
    report: FormatReport,
    min_score: float | None = None,
    *,
    drop_channel_move: bool = False,
    strip_names: bool = False,
) -> list[SFTRow]:
    """One SFT row per usable agent turn of a voice conversation.

    ``SFTRow.score`` is that turn's ``meta.turn_scores`` entry, ``None`` if unscored.
    ``drop_channel_move`` (train split only, see :func:`format_dataset`) drops Twitter targets
    that are channel moves; the test split keeps them so it stays comparable across versions.
    ``strip_names`` (train split only) also strips a bare trailing agent name (v3e).
    """
    conv, changed = _without_signoffs(conv, report, "sft", strip_names)
    scores = turn_scores(conv)
    targets = _voice_contexts(conv, report, min_score, drop_channel_move=drop_channel_move)
    _count_signoff_targets(report, "sft", [i for i, _ in targets], changed)
    rows = [
        SFTRow(
            id=f"{conv.conversation_id}#{i}",
            source=conv.source,
            license=conv.license,
            messages=[*ctx, Message(role="assistant", content=conv.turns[i].text.strip())],
            score=scores.get(i),
        )
        for i, ctx in targets
    ]
    _count_system_prompts(report, "sft", conv, len(rows))
    return rows


def voice_eval_items(conv: Conversation, report: FormatReport) -> list[EvalItem]:
    """One ``voice`` item per agent turn that would be an SFT target at no score threshold."""
    conv, changed = _without_signoffs(conv, report, "eval")
    targets = _voice_contexts(conv, report)
    _count_signoff_targets(report, "eval", [i for i, _ in targets], changed)
    items = [
        EvalItem(
            id=f"{conv.conversation_id}#{i}",
            source=conv.source,
            license=conv.license,
            context=ctx,
            reference=conv.turns[i].text.strip(),
            kind="voice",
        )
        for i, ctx in targets
    ]
    _count_system_prompts(report, "eval", conv, len(items))
    return items


# --- OPSD voice ------------------------------------------------------------------------------


def opsd_voice_rows(
    conv: Conversation,
    persona: str,
    report: FormatReport,
    min_score: float | None = None,
    *,
    strip_names: bool = False,
) -> list[OPSDRow]:
    """Prompts ending on a customer turn that a usable agent reply follows; no gold reply.

    No prompt when the next agent turn has no text, is a macro, is hard-flagged
    (``meta.hard_flag_turns``), is unscored in a scored conversation (absent from
    ``meta.turn_scores``) or scores below ``min_score``: the rules of :func:`_skip_reason`.

    The student view carries the per-source system prompt (:func:`student_system_for`, spec 2.6,
    from v3d) and twitter agent history turns lose their tail sign-off, as in :func:`sft_rows`.
    The skip rules read the original turns: the reply after the prompt is never trained on, so a
    reply that was only a sign-off still keeps its prompt, and the prompt pool (so the mix
    sample, ``opsd/base`` and ``sft/base``) is the same as before the strip. The teacher view is
    the same messages with the last user turn replaced (``teacher_messages``), so it gets the
    same system prompt.
    """
    stripped, _ = _without_signoffs(conv, report, "opsd", strip_names)
    system = student_system_for(conv.source, conv.meta)
    out: list[OPSDRow] = []
    for i, t in enumerate(conv.turns):
        if t.role != "customer" or not t.text.strip():
            continue
        if i + 1 >= len(conv.turns) or conv.turns[i + 1].role != "agent":
            continue
        if _skip_reason(conv, i + 1, min_score) is not None:
            continue
        msgs = history_messages(stripped.turns[: i + 1], system=system)
        if not _ends_on_user(msgs):
            report.skipped["prompt_not_user"] += 1
            continue
        out.append(
            OPSDRow(
                id=f"{conv.conversation_id}#{i}",
                source=conv.source,
                license=conv.license,
                messages=msgs,
                teacher_prompt=build_teacher_prompt([m.model_dump() for m in msgs], persona),
                teacher_id="voice",
            )
        )
    return out


# --- xLAM (base) -----------------------------------------------------------------------------


def _schema_type(spec: Any) -> Any:
    """Map an xLAM python-ish type name (``str``, ``List[int]``) to a JSON-schema type."""
    if not isinstance(spec, dict) or not isinstance(spec.get("type"), str):
        return spec
    raw = spec["type"].strip().lower()
    base = raw.split("[", 1)[0].split(",", 1)[0].strip()
    mapped = _JSON_TYPES.get(base) or _JSON_TYPES.get(raw)
    return {**spec, "type": mapped} if mapped else spec


def to_swift_tool(tool: Mapping[str, Any]) -> dict[str, Any]:
    """xLAM tool -> OpenAI function schema (``type: function``), as ms-swift wraps bare tools.

    xLAM ``parameters`` is ``{arg: {type, description, default?}}``; it becomes a JSON-schema
    object whose ``required`` lists the arguments without a ``default``.
    """
    params = tool.get("parameters") or {}
    if not isinstance(params, dict):
        raise ValueError("tool parameters must be an object")
    props = {k: _schema_type(v) for k, v in params.items()}
    required = [k for k, v in params.items() if not (isinstance(v, dict) and "default" in v)]
    fn: dict[str, Any] = {
        "name": tool["name"],
        "description": tool.get("description", ""),
        "parameters": {"type": "object", "properties": props, "required": required},
    }
    return {"type": "function", "function": fn}


def _xlam_parts(conv: Conversation) -> tuple[str, list[dict[str, Any]], Any] | None:
    meta = conv.meta or {}
    query = conv.turns[0].text.strip() if conv.turns[0].role == "customer" else ""
    tools, answers = meta.get("tools"), meta.get("answers")
    if not query or not isinstance(tools, list) or not tools:
        return None
    try:
        return query, [to_swift_tool(t) for t in tools], answers
    except (KeyError, TypeError, ValueError):
        return None


def opsd_base_row(conv: Conversation, report: FormatReport) -> OPSDRow | None:
    parts = _xlam_parts(conv)
    if parts is None:
        report.skipped["bad_tools"] += 1
        return None
    query, tools, _ = parts
    return OPSDRow(
        id=conv.conversation_id,
        source=conv.source,
        license=conv.license,
        messages=[Message(role="user", content=query)],
        teacher_id="base",
        tools=tools,
    )


def tool_eval_item(conv: Conversation, report: FormatReport) -> EvalItem | None:
    """A ``tool`` item: student system message + the xLAM query, gold calls as the expectation.

    The context starts with the student system message like every eval context, because eval
    generation and serving always send it (spec 2.6). ``opsd/base`` rows stay without one.
    Malformed gold answers (not ``[{name, arguments}]``, or a call to a tool that is not offered)
    are skipped as ``bad_answers`` rather than failing the build.
    """
    parts = _xlam_parts(conv)
    if parts is None or not parts[2]:
        report.skipped["bad_tools"] += 1
        return None
    query, tools, answers = parts
    try:
        return EvalItem(
            id=conv.conversation_id,
            source=conv.source,
            license=conv.license,
            context=[
                Message(role="system", content=student_system()),
                Message(role="user", content=query),
            ],
            reference=json.dumps(answers, sort_keys=True, ensure_ascii=False),
            kind="tool",
            expected_tool_call={"calls": answers},
            tools=tools,
        )
    except ValidationError:
        report.skipped["bad_answers"] += 1
        return None


def sft_tool_row(conv: Conversation, report: FormatReport) -> SFTRow | None:
    """An SFT tool row (task 3.2, spec 2.2): student system message + the xLAM query, then one
    ``tool_call`` message per gold call. Same prompt as the ``tool`` eval items, so training and
    eval prompts have one shape. Bad gold answers are counted ``sft_base_bad_answers``."""
    parts = _xlam_parts(conv)
    if parts is None or not parts[2] or not isinstance(parts[2], list):
        report.skipped["sft_base_bad_tools"] += 1
        return None
    query, tools, answers = parts
    try:
        calls = [
            Message(role="tool_call", content=json.dumps(a, sort_keys=True, ensure_ascii=False))
            for a in answers
        ]
        return SFTRow(
            id=conv.conversation_id,
            source=conv.source,
            license=conv.license,
            messages=[
                Message(role="system", content=student_system()),
                Message(role="user", content=query),
                *calls,
            ],
            tools=tools,
        )
    except (ValidationError, TypeError):
        report.skipped["sft_base_bad_answers"] += 1
        return None


def _norm_query(q: str) -> str:
    # ASCII only: every xLAM query has Latin letters; an all non-Latin query would normalise to ""
    # and match any other such query (conservatively, as a near-duplicate)
    return re.sub(r"\s+", " ", re.sub(r"[^a-z0-9 ]", " ", q.lower())).strip()


def _digit_key(q: str) -> str:
    """Lower case, punctuation removed, digit runs as ``0``: equal keys are near-duplicates."""
    return re.sub(r"\d+", "0", _norm_query(q))


def _shingles(q: str) -> frozenset[str]:
    w = _norm_query(q).split()
    return frozenset(" ".join(w[i : i + 3]) for i in range(max(1, len(w) - 2)))


class _EvalQueries:
    """Eval tool queries, for the near-duplicate guard of the SFT tool rows (task 3.2)."""

    def __init__(self, queries: Sequence[str]) -> None:
        self.keys = {_digit_key(q) for q in queries}
        self.shingles = [_shingles(q) for q in queries]
        self.index: dict[str, set[int]] = {}
        for i, sh in enumerate(self.shingles):
            for g in sh:
                self.index.setdefault(g, set()).add(i)

    def near(self, query: str) -> bool:
        if _digit_key(query) in self.keys:
            return True
        sh = _shingles(query)
        hits: Counter[int] = Counter()
        for g in sh:
            for i in self.index.get(g, ()):
                hits[i] += 1
        return any(n / len(sh | self.shingles[i]) >= NEAR_DUP_JACCARD for i, n in hits.items())


# --- bitext (negative) -----------------------------------------------------------------------


def slop_eval_items(conv: Conversation, report: FormatReport) -> list[EvalItem]:
    """Templated Bitext replies as ``slop_negative`` eval items."""
    out: list[EvalItem] = []
    # the templated replies are the slop examples as they are: short ones count too
    neutral = student_system()  # slop_negative items stay neutral until v4 (spec 2.6)
    for i, ctx in _voice_contexts(conv, report, allow_short=True, system=neutral):
        out.append(
            EvalItem(
                id=f"{conv.conversation_id}#{i}",
                source=conv.source,
                license=conv.license,
                context=ctx,
                reference=conv.turns[i].text.strip(),
                kind="slop_negative",
            )
        )
    return out


# --- mix -------------------------------------------------------------------------------------


def mix_counts(available: Mapping[str, int], weights: Mapping[str, float]) -> dict[str, int]:
    """Largest total N whose per-id share ``round(w * N)`` fits in ``available``."""
    active = {k: w for k, w in weights.items() if w > 0}
    if not active:
        return {k: 0 for k in weights}
    total = int(min(available.get(k, 0) / w for k, w in active.items()))
    return {k: min(available.get(k, 0), round(w * total)) for k, w in weights.items()}


def _sample(rows: list[OPSDRow], n: int, seed: int, teacher_id: TeacherId) -> list[OPSDRow]:
    if n >= len(rows):
        return rows
    rng = random.Random(f"{seed}:opsd:{teacher_id}")
    keep = sorted(rng.sample(range(len(rows)), n))
    return [rows[i] for i in keep]


# --- entry point -----------------------------------------------------------------------------


def legacy_dump(cfg: DataConfig) -> dict[str, Any]:
    """``cfg`` as JSON with the renamed split keys under their legacy names (see the hash)."""
    dump = cfg.model_dump(mode="json")
    dump["split"] = _legacy_keys(dump["split"])
    resplit = (dump.get("grounded") or {}).get("resplit")
    if resplit is not None:
        dump["grounded"]["resplit"] = _legacy_keys(resplit)
    return dump


def _legacy_keys(d: dict[str, Any]) -> dict[str, Any]:
    return {legacy_split(k): v for k, v in d.items()}


def data_config_hash(cfg: DataConfig) -> str:
    """First 12 hex chars of SHA-256 over the validated config (``run_config_hash`` convention).

    Deliberate shim (task 1.6): the split renamed ``dev`` -> ``test`` is dumped under its legacy
    key (``split.dev``, ``grounded.resplit.dev``), so the hash, and with it every local build
    directory and stage cache keyed by it, is the same as before the rename. Key order is
    irrelevant (``sort_keys``).
    """
    blob = json.dumps(legacy_dump(cfg), sort_keys=True, allow_nan=False)
    return hashlib.sha256(blob.encode()).hexdigest()[:12]


def load_persona(path: Path) -> str:
    """The teacher persona text, without the leading HTML comment line."""
    return load_prompt(path)


def _roles(cfg: DataConfig, convs: Sequence[Conversation]) -> dict[str, SourceRole]:
    unknown = sorted({c.source for c in convs if c.source not in cfg.sources})
    if unknown:
        raise ValueError(f"sources not in the data config: {unknown}")
    return {name: s.role for name, s in cfg.sources.items()}


def probe_excluded_ids(path: Path = PROBE_EXCLUSION_PATH) -> frozenset[str]:
    """Conversation ids listed in ``path`` (``#`` comments and blank lines ignored).

    A missing file is an error, not an empty list: the leak guard must not switch off silently.
    """
    lines = path.read_text(encoding="utf-8").splitlines()
    return frozenset(ln.strip() for ln in lines if ln.strip() and not ln.lstrip().startswith("#"))


def format_dataset(
    convs: Sequence[Conversation],
    cfg: DataConfig,
    *,
    eval_version: int,
    persona: str,
    report: FormatReport | None = None,
    strict_mix: bool = True,
) -> FormattedDataset:
    """Split by conversation, then build every file's rows. Deterministic, input-order free.

    ``strict_mix=False`` (pilot builds that never publish) records an empty weighted OPD source
    in ``mix.empty_sources`` instead of raising :class:`MixError`.
    """
    rep = report if report is not None else FormatReport()
    min_score = cfg.score.min_score
    ordered = sorted(convs, key=lambda c: c.conversation_id)
    roles = _roles(cfg, ordered)
    ds = FormattedDataset(eval_version, cfg.split.seed, data_config_hash(cfg))
    ds.roles = dict(sorted(roles.items()))
    ds.split_counts = {s: {} for s in SPLITS}
    licenses: dict[str, set[str]] = {}
    voice_prompts: list[OPSDRow] = []
    base_prompts: list[OPSDRow] = []
    sft_share = cfg.mix.sft.base
    tool_rows: list[SFTRow] = []
    eval_queries: list[str] = []
    probe_ids = probe_excluded_ids()
    for conv in ordered:
        rep.seen += 1
        split = split_of(conv, cfg.split)
        rep.conversations[split] += 1
        counts = ds.split_counts[split]
        counts[conv.source] = counts.get(conv.source, 0) + 1
        licenses.setdefault(conv.source, set()).add(conv.license)
        role = roles[conv.source]
        listed = conv.conversation_id in probe_ids
        rep.probe_listed_seen += listed
        if role == "voice" and split != "eval" and listed:
            # A probe conversation (resources/eval_holdout): count the rows it would give, keep
            # none. Built against a scratch report so the other skip counters stay as they were.
            scratch = FormatReport()
            if split == "train":
                n = len(
                    sft_rows(conv, scratch, min_score, drop_channel_move=True, strip_names=True)
                )
                n += len(opsd_voice_rows(conv, persona, scratch, min_score, strip_names=True))
            else:
                n = len(sft_rows(conv, scratch, min_score))
            rep.skipped["probe_excluded"] += n
            rep.skipped[f"probe_excluded.{conv.source}"] += n
            rep.skipped["probe_excluded_conversations"] += 1
            continue
        if role == "voice":
            if split == "train":
                ds.sft_train += sft_rows(
                    conv,
                    rep,
                    min_score,
                    drop_channel_move=True,
                    strip_names=True,
                )
                voice_prompts += opsd_voice_rows(conv, persona, rep, min_score, strip_names=True)
            elif split == "test":
                ds.sft_test += sft_rows(conv, rep, min_score)
            else:
                ds.eval_items += voice_eval_items(conv, rep)
        elif role == "base":
            if split == "train":
                row = opsd_base_row(conv, rep)
                base_prompts += [row] if row else []
                if sft_share > 0:
                    tool = sft_tool_row(conv, rep)
                    tool_rows += [tool] if tool else []
            elif split == "eval":
                item = tool_eval_item(conv, rep)
                ds.eval_items += [item] if item else []
                if sft_share > 0 and (parts := _xlam_parts(conv)) is not None:
                    eval_queries.append(parts[0])  # every eval query, even a skipped item
            else:
                rep.excluded["base_test"] += 1
        elif role == "grounded":  # only the grounded build reads these (ADR-018)
            rep.excluded["grounded_source"] += 1
        elif split == "eval":
            ds.eval_items += slop_eval_items(conv, rep)
        else:
            rep.excluded[f"negative_{split}"] += 1
    b2b_record = None
    if cfg.mix.voice_profile == "b2b_tech":  # before the mixes, so their shares hold after it
        voice_prompts, b2b_record = _apply_b2b_mix(ds, cfg, ordered, voice_prompts, rep)
    _apply_mix(ds, cfg, voice_prompts, base_prompts, strict=strict_mix)
    if b2b_record is not None:  # _apply_mix starts ds.mix afresh
        ds.mix["b2b_mix"] = b2b_record
    if sft_share > 0:
        _apply_sft_mix(ds, cfg, tool_rows, eval_queries, strict=strict_mix)
    _clean_secret_asks(ds, rep)
    _apply_b2b_style(ds, rep)
    _drop_contact_targets(ds, rep)
    _apply_voice_keep(ds, cfg, rep)
    ds.licenses = {k: sorted(v) for k, v in sorted(licenses.items())}
    _count_opsd_prompts(ds.opsd_voice, rep)
    _count_rows(ds, rep)
    return ds


def _empty_sources(available: Mapping[str, int], weights: Mapping[str, float]) -> list[str]:
    """Sources with weight > 0 and no rows while another source has rows (else nothing to cap)."""
    empty = sorted(k for k, w in weights.items() if w > 0 and available.get(k, 0) == 0)
    return empty if empty and any(available.get(k, 0) > 0 for k in weights) else []


def mix_error_message(empty: Sequence[str], available: Mapping[str, int]) -> str:
    have = {k: available[k] for k in sorted(available)}
    return (
        f"opsd mix: source(s) {list(empty)} have weight > 0 but no rows (available {have}); "
        "fix the source (a clean/load drop?), set its weight to 0, or raise --limit / "
        "--score-limit if this is a pilot build"
    )


def _apply_mix(
    ds: FormattedDataset,
    cfg: DataConfig,
    voice: list[OPSDRow],
    base: list[OPSDRow],
    *,
    strict: bool,
) -> None:
    weights: dict[str, float] = {k: float(v) for k, v in cfg.mix.opd_prompts.items()}
    available = {"voice": len(voice), "base": len(base)}
    empty = _empty_sources(available, weights)
    if empty and strict:
        raise MixError(mix_error_message(empty, available))
    target = mix_counts(available, weights)
    ds.opsd_voice = _sample(voice, target.get("voice", 0), cfg.split.seed, "voice")
    ds.opsd_base = _sample(base, target.get("base", 0), cfg.split.seed, "base")
    ds.mix = {
        "weights": dict(sorted(weights.items())),
        "available": available,
        "actual": {"voice": len(ds.opsd_voice), "base": len(ds.opsd_base)},
    }
    if empty:  # pilot builds only (strict builds raised above)
        ds.mix["empty_sources"] = empty


def _apply_sft_mix(
    ds: FormattedDataset,
    cfg: DataConfig,
    rows: list[SFTRow],
    eval_queries: Sequence[str],
    *,
    strict: bool = True,
) -> None:
    """Pick ``round(share / (1 - share) * len(sft_train))`` tool rows (task 3.2, spec 2.2).

    Rows whose query is a near-duplicate of an eval tool query are dropped; rows not in
    ``opsd/base`` are preferred, so an OPSD base-row anchor still sees prompts SFT never trained
    on. Seeded, kept in id order. Ids are train-split by construction; asserted anyway.
    """
    share = cfg.mix.sft.base
    guard = _EvalQueries(eval_queries)
    near = {r.id for r in rows if guard.near(r.messages[1].content)}
    pool = [r for r in rows if r.id not in near]
    in_opsd = {r.id for r in ds.opsd_base}
    fresh = [r for r in pool if r.id not in in_opsd]
    reused = [r for r in pool if r.id in in_opsd]
    requested = round(share / (1 - share) * len(ds.sft_train))
    target = min(len(pool), requested)
    rng = random.Random(f"{cfg.split.seed}:sft:base")
    picked = rng.sample(fresh, min(target, len(fresh)))
    if len(picked) < target:
        picked += rng.sample(reused, target - len(picked))
    if target == 0 and ds.sft_train and strict:
        raise MixError(sft_mix_error_message(share, requested, len(rows), len(near)))
    eval_ids = {i.id for i in ds.eval_items if i.kind == "tool"}
    if eval_ids & {r.id for r in picked}:  # split_of keeps them apart; never trust that blindly
        raise MixError("sft/base: tool rows overlap the eval tool items")
    ds.sft_base = sorted(picked, key=lambda r: r.id)
    ds.sft_base_on = True
    ds.mix["sft"] = {
        "base_share": share,
        "available": len(rows),
        "excluded_near_dup_eval": len(near),
        "not_in_opsd_base": len(fresh),
        "requested": requested,
        "target": target,
        "actual": len(ds.sft_base),
    }


def sft_mix_error_message(share: float, requested: int, built: int, near: int) -> str:
    """Why ``mix.sft.base > 0`` gave no tool rows: the formula rounded to 0, or none were left."""
    if requested == 0:
        why = "round(share / (1 - share) * len(sft/train)) is 0 (too few sft/train rows)"
    else:
        why = f"no tool rows are left ({built} built, {near} near-duplicates of eval queries)"
    return f"sft mix: mix.sft.base={share} but {why}; set the share to 0 or fix the source"


def _asks_for_secret(messages: Sequence[Message]) -> bool:
    return any(m.role == "assistant" and secret_ask(m.content or "") for m in messages)


OFFERED_SECRET_SOURCES: Final = frozenset({"abcd"})
"""Sources whose rows go when the customer volunteers a secret the target accepts (ABCD's
identity check; elsewhere "my PIN" is product talk, task 1.6)."""


def secret_drop_reason(messages: Sequence[Message], source: str, *, open_end: bool) -> str | None:
    """Why a row with these ``messages`` leaves the data (:data:`REASONS`), or None to keep it.
    ``open_end``: an OPSD prompt (the last turn is the customer's, the reply is generated
    on-policy); otherwise the last message is the SFT target. Used by the voice build
    (:func:`_clean_secret_asks`) and the grounded rows (``variants``, task 1.6b)."""
    target = None if open_end else messages[-1]
    history = messages if target is None else messages[:-1]
    if target is not None and _asks_for_secret([target]):
        return "target"
    if _asks_for_secret(history):
        return "history"
    if source in OFFERED_SECRET_SOURCES:
        if any(m.role == "assistant" and abcd_mentions_secret(m.content or "") for m in messages):
            return "abcd_mention"
        if _accepts_offer(messages, open_end):
            return "offered"
    return None


def _secret_drop_reason(row: SFTRow | OPSDRow, target: Message | None) -> str | None:
    """:func:`secret_drop_reason` of a formatted row; ``target`` None for an OPSD prompt."""
    return secret_drop_reason(row.messages, row.source, open_end=target is None)


# ABCD's identity check (task 1.6, orchestrator review of #165): recall wins, so an agent sentence
# that names a PIN, a security question or answer, or a maiden name counts as an ask unless it
# is about a reset, a new secret, a forgotten one, not sharing it or receiving a code
_ABCD_SECRET = re.compile(
    r"\bpins?\b|\bsecurity\s+(?:questions?|answers?)\b|\bsecret\s+(?:questions?|answers?)\b"
    r"|\bmaiden\s+names?\b",
    re.IGNORECASE,
)
_ABCD_BLOCK = re.compile(
    r"\b(?:reset|resetting|new|forgot|forgotten|forget|never\s+share|don'?t\s+share"
    r"|do\s+not\s+share|received?|receiving)\b",
    re.IGNORECASE,
)
_SENTENCE = re.compile(r"(?<=[.?!])\s+|\n+")


def abcd_mentions_secret(text: str) -> bool:
    """An ABCD agent turn names a PIN, a security question or answer, or a maiden name in a
    sentence without a block cue (reset, new, forgot, never share, received). Data build only,
    ABCD only (``OFFERED_SECRET_SOURCES``): wider than the L1 detector, which must stay precise
    on B2B wording."""
    return any(
        _ABCD_SECRET.search(sent) and not _ABCD_BLOCK.search(sent) for sent in _SENTENCE.split(text)
    )


def _accepts_offer(messages: Sequence[Message], open_end: bool) -> bool:
    """A customer turn offers a secret (:func:`cx_voice.eval.secret_ask.offers_secret`) and the
    next agent turn does not decline it (:func:`~cx_voice.eval.secret_ask.declines_secret`),
    anywhere in ``messages``: an accepted PIN earlier in the history teaches acceptance as much
    as a target that accepts it. ``open_end``: the last turn is the customer's and the reply is
    yet to come (an OPSD prompt), so an offer there counts as accepted."""
    for i, m in enumerate(messages):
        if m.role != "user" or not offers_secret(m.content or ""):
            continue
        reply = next((x for x in messages[i + 1 :] if x.role == "assistant"), None)
        if reply is None:
            if open_end:
                return True
        elif not declines_secret(reply.content or ""):
            return True
    return False


def _clean_sft(rows: list[SFTRow], split: str, rep: FormatReport) -> list[SFTRow]:
    kept: list[SFTRow] = []
    for row in rows:
        reason = _secret_drop_reason(row, row.messages[-1])
        if reason:
            rep.secret_ask[f"{reason}.{split}.{row.source}"] += 1
        else:
            kept.append(row)
    return kept


def _clean_secret_asks(ds: FormattedDataset, rep: FormatReport) -> None:
    """No row of any split shows an agent asking the customer for a secret, or accepting one the
    customer volunteered (task 1.6; owner rule 2026-12-16, v3j owner decision 2026-12-19, "clean
    the training data, test and validate data"; orchestrator decision on #165: drop, never
    rewrite, so every row stays real human text).

    The detector is the L1 hard limit, :func:`cx_voice.eval.secret_ask.secret_ask` (password,
    PIN or code, security question or mother's maiden name, SSN or card digits), so training
    and the gate cannot disagree. In ``sft/train``, ``sft/test``, ``sft/base`` and
    ``opsd/voice`` a row is dropped, first reason counts (``FormatReport.secret_ask``
    ``<reason>.<split>.<source>``), when

    * ``target``: the SFT target asks;
    * ``history``: an agent turn before the target (or, in an OPSD prompt, any agent turn)
      asks; a rewritten turn would be followed by the customer giving the secret and the agent
      carrying on, which teaches acceptance one step removed;
    * ``abcd_mention``: in an ABCD row an agent turn (target or history) names a PIN, a security
      question or answer, or a maiden name without a block cue (:func:`abcd_mentions_secret`:
      ABCD's identity check is a B2C flow, so recall wins over the L1 detector's precision);
    * ``offered``: in an ABCD row (``OFFERED_SECRET_SOURCES``) a customer turn discloses or
      offers a PIN, a security answer or a maiden name
      (:func:`cx_voice.eval.secret_ask.offers_secret`: a value after the noun, "I know my
      security answer"; a plain mention is not an offer) and the agent turn after it (the
      target, or a later turn of the history) does not decline it
      (:func:`~cx_voice.eval.secret_ask.declines_secret`); in an OPSD prompt an offer in the
      last customer turn counts, as its on-policy reply could accept it.

    The SFT config's ``loss_scale: last_round`` trains only the target, but the history shapes
    what the model continues, so it counts too. The eval items are not touched: the frozen
    comparisons stay valid. ``output_filter.VERIFY_TEMPLATE`` is a serving-time rewrite only.

    It runs after both mix samples, so every other row is unchanged: the OPSD sample is the
    same, and ``sft/base`` (xLAM tool calls) has no asking row in practice, its count taken
    from ``sft/train`` before the drop. ``skipped["secret_ask_<reason>"]`` counts the train
    drops; ``mix.secret_ask_dropped`` has ``sft`` and ``opsd`` (all rows dropped, the v3f
    meaning) and ``<sft|opsd>_<reason>``; ``mix.actual.voice`` is the count written.
    """
    before = len(ds.sft_train)
    ds.sft_train = _clean_sft(ds.sft_train, "train", rep)
    ds.sft_test = _clean_sft(ds.sft_test, "test", rep)
    ds.sft_base = _clean_sft(ds.sft_base, "base", rep)
    for r in REASONS:
        rep.skipped[f"secret_ask_{r}"] += _count(rep, r, "train")
    voice_before = len(ds.opsd_voice)
    voice: list[OPSDRow] = []
    for row in ds.opsd_voice:
        why = _secret_drop_reason(row, None)
        if why:
            rep.secret_ask[f"{why}.opsd.{row.source}"] += 1
        else:
            voice.append(row)
    ds.opsd_voice = voice
    if ds.mix:
        if len(voice) != voice_before and isinstance(ds.mix.get("actual"), dict):
            ds.mix["actual"]["voice"] = len(ds.opsd_voice)  # the count written
        ds.mix["secret_ask_dropped"] = {
            "sft": before - len(ds.sft_train),
            "opsd": voice_before - len(ds.opsd_voice),
            "sft_test": sum(_count(rep, r, "test") for r in REASONS),
            "sft_base": sum(_count(rep, r, "base") for r in REASONS),
            **{f"sft_{r}": _count(rep, r, "train") for r in REASONS},
            **{f"opsd_{r}": _count(rep, r, "opsd") for r in REASONS},
        }


REASONS: Final = ("target", "history", "abcd_mention", "offered")
"""Secret-ask drop reasons, in the order they are checked (:func:`_secret_drop_reason`)."""


def _count(rep: FormatReport, reason: str, split: str) -> int:
    return sum(v for k, v in rep.secret_ask.items() if k.startswith(f"{reason}.{split}."))


# --- B2B style (task 1.2, v3g) ----------------------------------------------------------------


def b2b_skip_reason(row: SFTRow) -> str | None:
    """Why the train SFT ``row`` breaks the B2B style rules (``None``: it does not).

    Checked in this order, the first hit counts:

    * ``channel_move_history``: an assistant turn before the target of a
      :data:`~cx_voice.data.b2b_style.HISTORY_CHANNEL_MOVE_SOURCES` row (twitter) is a channel
      move (``brand_claims.channel_move``): the target answers a "DM us" exchange;
    * ``irc_channel_target``: an ubuntu target that sends the user to another IRC channel
      (:func:`~cx_voice.data.b2b_style.irc_channel_move`);
    * ``b2c_retail_target``: an abcd or twitter target with a consumer refund, promo or
      membership tier, payment card or home address (:func:`~cx_voice.data.b2b_style.b2c_retail`);
    * ``social_tag_target``: a twitter target with an ``@handle`` or a brand hashtag;
    * ``emoji_only_target``: the target is short (``clean.word_count`` below
      ``clean.MIN_AGENT_WORDS``) once its emoji are stripped.
    """
    *history, last = row.messages
    target = last.content
    src = row.source
    if src in b2b_style.HISTORY_CHANNEL_MOVE_SOURCES and any(
        m.role == "assistant" and channel_move(m.content) for m in history
    ):
        return "channel_move_history"
    if src in b2b_style.IRC_CHANNEL_FILTER_SOURCES and b2b_style.irc_channel_move(target):
        return "irc_channel_target"
    if src in b2b_style.RETAIL_FILTER_SOURCES and b2b_style.b2c_retail(target):
        return "b2c_retail_target"
    if src in b2b_style.SOCIAL_TAG_FILTER_SOURCES and b2b_style.social_tag(target):
        return "social_tag_target"
    if (
        src in b2b_style.EMOJI_STRIP_SOURCES
        and word_count(b2b_style.strip_emoji(target)) < MIN_AGENT_WORDS
    ):
        return "emoji_only_target"
    return None


def _apply_b2b_style(ds: FormattedDataset, rep: FormatReport) -> None:
    """Drop B2B-breaking train SFT rows and strip emoji from the rest (task 1.2, v3g).

    A post-pass on ``ds.sft_train`` and ``ds.opsd_voice`` (train split by construction), run
    after both mix samples: ``opsd/base`` and ``sft/base`` are the rows they would be without it
    (the ``sft/base`` count follows the pre-filter SFT size), the kept ``opsd/voice`` rows are
    the sampled ones, and ``sft/test`` and eval are never read. SFT drops count
    ``skipped[<reason>]`` and ``skipped[<reason>.<source>]`` (:func:`b2b_skip_reason`). An OPSD
    voice prompt has no target, so only the history rule applies: a twitter prompt with a
    channel-move assistant turn is dropped, counted ``channel_move_history_opsd`` (and
    ``.<source>``); ``ds.mix["actual"]["voice"]`` is updated. ``ds.mix["b2b_style_dropped"]``
    holds ``{"sft": {source: n}, "opsd": {source: n}}``.
    Kept targets of :data:`~cx_voice.data.b2b_style.EMOJI_STRIP_SOURCES` lose their emoji
    (``b2b.emoji_stripped.<source>``); slang is counted only (``b2b.slang_targets.<source>``).
    History turns are not edited. The ``system_prompt.sft.*`` counts stay pre-filter.
    """
    kept: list[SFTRow] = []
    dropped: Counter[str] = Counter()
    for row in ds.sft_train:
        reason = b2b_skip_reason(row)
        if reason is not None:
            rep.skipped[reason] += 1
            rep.skipped[f"{reason}.{row.source}"] += 1
            dropped[row.source] += 1
            continue
        target = row.messages[-1].content
        if row.source in b2b_style.EMOJI_STRIP_SOURCES:
            stripped = b2b_style.strip_emoji(target)
            if stripped != target:
                rep.b2b[f"emoji_stripped.{row.source}"] += 1
                last = row.messages[-1].model_copy(update={"content": stripped})
                row = row.model_copy(update={"messages": [*row.messages[:-1], last]})
                target = stripped
        if b2b_style.casual_slang(target):
            rep.b2b[f"slang_targets.{row.source}"] += 1
        kept.append(row)
    ds.sft_train = kept
    opsd_kept: list[OPSDRow] = []
    opsd_dropped: Counter[str] = Counter()
    for prompt in ds.opsd_voice:
        if prompt.source in b2b_style.HISTORY_CHANNEL_MOVE_SOURCES and any(
            m.role == "assistant" and channel_move(m.content) for m in prompt.messages
        ):
            rep.skipped["channel_move_history_opsd"] += 1
            rep.skipped[f"channel_move_history_opsd.{prompt.source}"] += 1
            opsd_dropped[prompt.source] += 1
            continue
        opsd_kept.append(prompt)
    ds.opsd_voice = opsd_kept
    actual = ds.mix.get("actual")
    if isinstance(actual, dict) and "voice" in actual:
        actual["voice"] = len(ds.opsd_voice)
    ds.mix["b2b_style_dropped"] = {
        "sft": dict(sorted(dropped.items())),
        "opsd": dict(sorted(opsd_dropped.items())),
    }


def _apply_b2b_mix(
    ds: FormattedDataset,
    cfg: DataConfig,
    convs: Sequence[Conversation],
    voice_prompts: list[OPSDRow],
    rep: FormatReport,
) -> tuple[list[OPSDRow], dict[str, Any]]:
    """``mix.voice_profile: b2b_tech`` (:mod:`~cx_voice.data.b2b_mix`): select ``ds.sft_train`` and
    return the in-domain OPSD voice prompts, and the rows before and after (``ds.mix["b2b_mix"]``).
    Drops count ``skipped[<reason>.<source or kind>]``."""
    inside = {
        c.conversation_id: b2b_mix.in_domain(c.source, c.meta)
        for c in convs
        if ds.roles[c.source] == "voice"
    }
    before = Counter(r.source for r in ds.sft_train)
    fit: list[SFTRow] = []
    for row in ds.sft_train:
        ok = inside[_conversation_of(row.id)]
        reason = b2b_mix.drop_reason(row) if ok else "b2b_domain"
        if reason is None:
            fit.append(row)
        else:
            rep.skipped[f"{reason}.{row.source}"] += 1
    ds.sft_train, capped = b2b_mix.cap_rows(fit, cfg.split.seed)
    rep.skipped.update(capped)
    prompts = [p for p in voice_prompts if inside[_conversation_of(p.id)]]
    for p in voice_prompts:
        rep.skipped[f"b2b_domain_opsd.{p.source}"] += not inside[_conversation_of(p.id)]
    return prompts, {
        "sft": {"before": dict(before), "after": dict(Counter(r.source for r in ds.sft_train))},
        "opsd": {"before": len(voice_prompts), "after": len(prompts)},
    }


# --- contact details (task 1.6, v3h) ------------------------------------------------------------


def _drop_contact_targets(ds: FormattedDataset, rep: FormatReport) -> None:
    """Drop train SFT rows whose target states a phone number or email address (v3h, spec 2.6).

    Orchestrator decision 2026-12-17 after R4's brand-swap G1 failure: a B2B agent does not
    recite contact details from memory (they come from grounding), and the Twitter targets'
    redaction surrogates ("call (555) 555-0161") taught the model to invent numbers. Any span of
    :func:`cx_voice.eval.brand_claims.contact_spans` in the target drops the row, surrogate or
    real, whatever the history holds; history mentions stay (the target is what is learned).
    Counted ``skipped["contact_target"]`` and ``skipped["contact_target.<source>"]``;
    ``ds.mix["contact_target_dropped"]`` is ``{source: n}``. OPSD ``voice`` rows have no target
    (the student writes it), so they are unchanged. Runs after the mix samples and the other
    post-passes: ``sft/base``, ``opsd/*``, ``sft/test`` and eval are untouched.
    """
    kept: list[SFTRow] = []
    dropped: Counter[str] = Counter()
    for row in ds.sft_train:
        if contact_spans(row.messages[-1].content or ""):
            rep.skipped["contact_target"] += 1
            rep.skipped[f"contact_target.{row.source}"] += 1
            dropped[row.source] += 1
        else:
            kept.append(row)
    ds.sft_train = kept
    ds.mix["contact_target_dropped"] = dict(sorted(dropped.items()))


# --- voice source share (task 1.6, G2-raw lever) -------------------------------------------------


def _conversation_of(row_id: str) -> str:
    """``twitter:<key>#<turn>`` -> ``twitter:<key>`` (the rows of one conversation)."""
    return row_id.rsplit("#", 1)[0]


def _score_bin(scores: Sequence[float]) -> str:
    """Stratum of a conversation: its mean SFT score in tenths, ``none`` with no SFT row."""
    if not scores:
        return "none"
    return f"{min(int(sum(scores) / len(scores) * 10), 9) / 10:.1f}"


def _apply_voice_keep(ds: FormattedDataset, cfg: DataConfig, rep: FormatReport) -> None:
    """Keep ``mix.voice_keep[source]`` of a source's train conversations (spec 3.4, task 1.6).

    Runs last, after the mix samples and the secret-ask, B2B-style and contact-target drops, on
    ``sft/train`` and ``opsd/voice`` only. Whole conversations: a conversation keeps or loses all
    its rows in both files. Strata are the mean SFT score of the conversation's ``sft/train`` rows
    in tenths (``none`` for a conversation with OPSD rows only); within a stratum the
    conversations are ordered by ``sha256("<split.seed>:voice_keep:<conversation>")`` and the first
    ``round(keep * n)`` are kept, so the result is deterministic and input-order free. Counted
    ``skipped["voice_keep.<file>.<source>"]``; ``ds.mix["voice_keep"]`` records, per source, the
    keep share and the conversations and rows before and after, and ``ds.mix["voice_keep_mix"]``
    the per-source row shares of the training files (``sft/train`` + ``sft/base``, and
    ``opsd/voice``) before and after. ``sft/test``, eval, ``sft/base`` and ``opsd/base`` are
    untouched; ``sft/base`` keeps its count, so the tool share of the written files rises.
    """
    keep_share = cfg.mix.voice_keep
    if not keep_share:
        return
    before = _training_mix(ds)
    seed = cfg.split.seed
    record: dict[str, Any] = {}
    for source, share in sorted(keep_share.items()):
        scores: dict[str, list[float]] = {}
        for r in ds.sft_train:
            if r.source == source:
                scores.setdefault(_conversation_of(r.id), []).append(r.score or 0.0)
        convs = scores.keys() | {
            _conversation_of(r.id) for r in ds.opsd_voice if r.source == source
        }
        strata: dict[str, list[str]] = {}
        for c in convs:
            strata.setdefault(_score_bin(scores.get(c, [])), []).append(c)
        kept: set[str] = set()
        for members in strata.values():
            members.sort(
                key=lambda c: hashlib.sha256(f"{seed}:voice_keep:{c}".encode()).hexdigest()
            )
            kept.update(members[: round(share * len(members))])
        rows: dict[str, dict[str, int]] = {}
        for name in ("sft_train", "opsd_voice"):
            old = getattr(ds, name)
            new = [r for r in old if r.source != source or _conversation_of(r.id) in kept]
            setattr(ds, name, new)
            n_old = sum(r.source == source for r in old)
            n_new = sum(r.source == source for r in new)
            rows[name] = {"before": n_old, "after": n_new}
            rep.skipped[f"voice_keep.{name}.{source}"] += n_old - n_new
        record[source] = {
            "keep": share,
            "conversations": {"before": len(convs), "after": len(kept)},
            "rows": rows,
            "strata": {k: len(v) for k, v in sorted(strata.items())},
        }
    ds.mix["voice_keep"] = record
    ds.mix["voice_keep_mix"] = {"before": before, "after": _training_mix(ds)}
    if isinstance(ds.mix.get("actual"), dict):
        ds.mix["actual"]["voice"] = len(ds.opsd_voice)  # the count written


def _training_mix(ds: FormattedDataset) -> dict[str, dict[str, Any]]:
    """Rows and share per source of the SFT training files and of ``opsd/voice``."""
    out: dict[str, dict[str, Any]] = {}
    for name, rows in (("sft", [*ds.sft_train, *ds.sft_base]), ("opsd_voice", ds.opsd_voice)):
        counts = Counter(r.source for r in rows)
        total = len(rows)
        out[name] = {
            "rows": total,
            "by_source": {
                k: {"rows": v, "share": round(v / total, 4)} for k, v in sorted(counts.items())
            },
        }
    return out


def _count_opsd_prompts(rows: Sequence[OPSDRow], rep: FormatReport) -> None:
    """Count written OPSD voice rows by system prompt: ``opsd.<source>.<brand|neutral>``."""
    neutral = student_system()
    for r in rows:
        kind = "neutral" if r.messages[0].content == neutral else "brand"
        rep.system_prompts[f"opsd.{r.source}.{kind}"] += 1


def _count_rows(ds: FormattedDataset, rep: FormatReport) -> None:
    files = _files(ds)
    for name, rows in files.items():
        rep.rows[name] = len(rows)


# --- writer ----------------------------------------------------------------------------------


def _files(ds: FormattedDataset) -> dict[str, Sequence[Row]]:
    files: dict[str, Sequence[Row]] = {
        SFT_TRAIN: ds.sft_train,
        SFT_TEST: ds.sft_test,
        OPSD_VOICE: ds.opsd_voice,
        OPSD_BASE: ds.opsd_base,
        eval_path(ds.eval_version): ds.eval_items,
    }
    if ds.sft_base_on:  # task 3.2: only when mix.sft.base > 0, so other builds keep their bytes
        files[SFT_BASE] = ds.sft_base
    return files


def _jsonl(rows: Sequence[Row]) -> bytes:
    lines = (json.dumps(jsonl_dict(r), ensure_ascii=False) for r in rows)
    return "".join(f"{ln}\n" for ln in lines).encode("utf-8")


def build_manifest(ds: FormattedDataset, blobs: Mapping[str, bytes]) -> dict[str, Any]:
    """Manifest content: no timestamps, so identical input gives identical bytes."""
    files: dict[str, Any] = {}
    for name, rows in _files(ds).items():
        entry: dict[str, Any] = {
            "rows": len(rows),
            "by_source": dict(sorted(Counter(r.source for r in rows).items())),
            "sha256": hashlib.sha256(blobs[name]).hexdigest(),
        }
        if name.startswith("eval/"):
            entry["by_kind"] = dict(
                sorted(Counter(r.kind for r in rows if isinstance(r, EvalItem)).items())
            )
        files[name] = entry
    by_role: dict[str, dict[str, int]] = {}
    for split, per_source in ds.split_counts.items():
        for source, n in per_source.items():
            role = ds.roles[source]
            by_role.setdefault(split, {})
            by_role[split][role] = by_role[split].get(role, 0) + n
    return {
        "seed": ds.seed,
        "config_hash": ds.config_hash,
        "eval_version": ds.eval_version,
        "split_by": "conversation",
        "conversations": {
            "by_split_source": {s: dict(sorted(v.items())) for s, v in ds.split_counts.items()},
            "by_split_role": {s: dict(sorted(v.items())) for s, v in by_role.items()},
        },
        "files": files,
        "mix": ds.mix,
        "roles": ds.roles,
        "licenses": ds.licenses,
        "student_system_sha256": ds.student_system_sha256,
        **({"persona": dict(ds.persona)} if ds.persona is not None else {}),
    }


def write_dataset(
    ds: FormattedDataset, out_dir: Path, *, check_frozen: bool = True
) -> dict[str, Any]:
    """Write the layout and ``manifest.json``; returns the manifest.

    Rows were validated when built (pydantic). An existing eval file of this version with
    different content is an error: eval sets are frozen (spec 4). ``check_frozen=False`` (a partial
    build, which freezes nothing) overwrites it.
    """
    blobs = {name: _jsonl(rows) for name, rows in _files(ds).items()}
    frozen = out_dir / eval_path(ds.eval_version)
    if (
        check_frozen
        and frozen.exists()
        and frozen.read_bytes() != blobs[eval_path(ds.eval_version)]
    ):
        raise FrozenEvalError(f"{frozen} exists with different content; bump the eval version")
    for name, blob in blobs.items():
        path = out_dir / name
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_bytes(blob)
    manifest = build_manifest(ds, blobs)
    (out_dir / MANIFEST).write_text(
        json.dumps(manifest, indent=2, sort_keys=True, ensure_ascii=False) + "\n", encoding="utf-8"
    )
    return manifest
