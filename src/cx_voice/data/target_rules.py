"""Rules for replies the assistant must not learn, applied in the format stage (1.6, FR-D6).

They run after scoring, so the judge's stored verdicts stay valid: the verdict store is keyed by
the text the judge saw.

* :func:`strip_signature`: staff sign their comments ("Thanks,\\n\\nMichael"). The name is a
  redaction surrogate, and the assistant would learn to sign as a person.
* :func:`claims_change`: staff report their own work ("I've pushed a fix", "I've opened SERVER-1
  for this"). The assistant cannot change code, documentation, a customer's data or a ticket, so
  the claim would be false.
* :func:`promises_action`: staff plan ticket work ("I'll open a ticket") or give a customer a
  one-off upload portal. The assistant can do neither, and would invent the portal's link.
* :func:`claims_hands_on`: staff try things out ("I can't reproduce this", "it works for me") and
  plan engineering work ("we're looking into it", "I'll test it"). The assistant runs nothing and
  nobody follows up on its behalf.
"""

from __future__ import annotations

import functools
import re
from collections.abc import Mapping, Sequence
from typing import Final

from cx_voice.common.config import SourceRole
from cx_voice.common.schemas import Conversation
from cx_voice.data.redact import TICKET_NAMES, known_names

_NAME_LINE = re.compile(r"[^\w`#|>*]{0,4}([^\W\d_]+)(?: [^\W\d_a-z][\w'-]*\.?)?[ .,!]*")
_TITLE_LINE = re.compile(
    r"(?i:\[?(?:[\w&]+ ){0,3}(?:atlassian|mongodb|sonatype|jfrog|bug ?(?:master|wrangler)|"
    r"developer|engineer|manager|support)(?:[ ,]+\w+){0,2}\]?\.?)"
)
_CLOSING_LINE = re.compile(
    r"(?i:(?:(?:thanks|thank you) (?:&|and) )?(?:(?:best|kind|warm|many) )?regards?"
    r"|cheers|all the best|best(?: wishes)?|sincerely|gratefully|yours)[ ,.!]*"
)
_THANKS_LINE = re.compile(r"(?i:(?:many )?(?:thanks|thank you)\b[^.?]{0,40})[,.!]*")
_LIST_ITEM = re.compile(r"[-\u2013]\s")
MAX_TITLE_LINES: Final = 2


@functools.cache
def _first_names() -> frozenset[str]:
    """Casefolded names a signature can hold: the surrogates redaction writes, and real names."""
    from faker.providers.person.en_US import Provider

    return known_names() | TICKET_NAMES | {n.casefold() for n in Provider.first_names}


def _is_name_line(line: str) -> bool:
    m = _NAME_LINE.fullmatch(line)
    return m is not None and m[1].casefold() in _first_names()


def _drop_signature(lines: list[str], at: int, end: int) -> list[str]:
    """Remove ``lines[at:end]`` (name and titles) and the closing word above them."""
    head = "\n".join(lines[:at]).rstrip().split("\n")
    if len(head) > 1 and _CLOSING_LINE.fullmatch(head[-1].strip()):
        head = "\n".join(head[:-1]).rstrip().split("\n")
    if head[-1].endswith(","):  # "Hope this helps,"
        head[-1] = head[-1][:-1] + "."
    return head + lines[end:]


def strip_signature(text: str) -> str:
    """Remove a signature: a name line, the job title under it and the closing word above it.

    The name stands on a line of its own below other text: on the last line, above a job title, or
    under a closing word with a footnote or postscript after it.
    """
    lines = text.rstrip().split("\n")
    for at in range(len(lines) - 1, 0, -1):
        line = lines[at].strip()
        if not _is_name_line(line):
            continue
        above = next((x.strip() for x in reversed(lines[:at]) if x.strip()), "")
        if _LIST_ITEM.match(line) and _LIST_ITEM.match(above):
            continue
        end = at + 1
        while end < min(len(lines), at + 1 + MAX_TITLE_LINES) and _TITLE_LINE.fullmatch(
            lines[end].strip()
        ):
            end += 1
        closed = _CLOSING_LINE.fullmatch(above) or _THANKS_LINE.fullmatch(above)
        if end == len(lines) or end > at + 1 or closed:
            return "\n".join(_drop_signature(lines, at, end))
    return text


def strip_signatures(
    convs: Sequence[Conversation], roles: Mapping[str, SourceRole]
) -> tuple[list[Conversation], int]:
    """Apply :func:`strip_signature` to every agent turn of the ``voice`` sources.

    Targets and history both change, so the assistant sees no signed reply. Returns the
    conversations (the input is not modified) and the number of changed turns.
    """
    out: list[Conversation] = []
    changed = 0
    for conv in convs:
        if roles[conv.source] == "voice":
            turns = [
                t.model_copy(update={"text": strip_signature(t.text)}) if t.role == "agent" else t
                for t in conv.turns
            ]
            n = sum(a.text != b.text for a, b in zip(turns, conv.turns, strict=True))
            if n:
                changed += n
                conv = conv.model_copy(update={"turns": turns})
        out.append(conv)
    return out, changed


_REST = r"(?:[^.!?\n]|[.!?](?=\S)){0,80}"  # up to 80 characters of the same sentence
_I = r"\bi(?:'ve| have)? "
_WE = r"\bwe(?:'ve| have)? "
_ADVERB = (
    r"(?:(?:just|also|now|already|recently|actually|since|manually|gone ahead and|"
    r"went ahead and) )*"
)
_NOT_PRODUCT = (  # the customer's code or a test
    r" my\b| your (?:code|quer|program|test|example|sample)|"
    + _REST
    + r"\b(?:my test|test program)\b"
)
_NOT_LOCAL = r"(?!" + _REST + r"\blocally\b)"
_REPO = r"(?:the|your) (?:[\w']+ )?(?:repo(?:sitory)?(?:'s)?|account|parameter|state)\b"
_PRODUCT = (
    r"(?:fix(?:es)?|hotfix|patch|workaround|commit|pull request|pr|changes?|modifications?|"
    r"improvements?|code|class|script|config|defaults?|specs?|extension|check|handling|"
    r"try catch|logging|headers?|driver|imports|column|styling|entry|record|master|"
    r"next (?:update|version|release)|documentation|docs?|release notes|faq|kb|readme|"
    r"install guide|instructions)"
)
_CLAIMS = re.compile(
    # "I've fixed", "I just pushed": the verb alone says that the product or its data changed
    rf"{_I}{_ADVERB}(?:fixed|patched|pushed|committed|merged|deployed|rolled out|released|"
    rf"implemented|corrected|improved|bumped|reverted)\b"
    # "I've updated the docs": these verbs need an object of the product, not "your query"
    rf"|{_I}{_ADVERB}(?:added|changed|updated|made|put|removed|modified|rewrote|rewritten)\b"
    rf"(?!{_NOT_PRODUCT}){_REST}\b{_PRODUCT}\b"
    rf"|{_I}{_ADVERB}(?:opened|created|submitted) an? (?:[\w-]+ ){{0,3}}"
    r"(?:pull request|pr|fix|patch)\b"
    # a customer's data or a service: "I've deleted the repository", "we've reset your account"
    rf"|(?:{_I}|{_WE}){_ADVERB}(?:deleted|reset|cleared|rebuilt|re-?enabled|deactivated|"
    rf"cleaned (?:it|them|this) up)\b{_NOT_LOCAL}"
    rf"|(?:{_I}|{_WE}){_ADVERB}(?:changed|updated|set) {_REPO}"
    rf"|{_I}{_ADVERB}created your repo"
    rf"|\bi(?:'ve| have) {_ADVERB}removed\b{_NOT_LOCAL}"
    # "we fixed this in 3.4" is a fact about a release and stays; work done just now is a claim
    rf"|{_WE}{_ADVERB}(?:pushed|committed|deployed|rolled out|put (?:out|in) a)\b"
    rf"|{_WE}(?:just|now) (?:fixed|merged|added|changed|updated(?! to))\b"
    # "Fixed, thanks", "added debugging": the same without a subject
    r"|\A(?:fixed(?! (?:in|by|as|due|with)\b)|added(?! (?-i:[A-Z]{2,}-\d))|pushed|committed|"
    r"merged|patched|removed|implemented|updated|released)\b"
    r"(?! \w+ (?:is|are|was|were|will|can)\b)",
    re.I,
)

_KEY = r"(?-i:\b(?!(?:UTF|SHA|ISO|RHEL|CVE|AES|RFC)-)[A-Z][A-Z0-9]{1,15}-\d+)"
_TICKET = (
    r"(?:(?:tickets?|issues?(?! (?:parser|type basis))|bugs?(?! ?fix)|reports?|requests?|"
    r"enhancement|improvement|suggestion|story|sub-?task|backlog|jira|title|summary|"
    r"subject|description|priority|severity|component|fix ?versions?|\"?affects|"
    r"status|assignee|security level|links?|attachments?)\b"
    rf"|[^\s(]{{0,80}}{_KEY}|\[?https?://\S*(?:jira|issues|browse)\S*)"
)
_WORDS = (  # up to 4 words before the ticket, none of which starts another phrase
    r"(?:(?!(?:for|with|in|to|of|on|at|by|from|and|so|but|if|where|when|that|my|test)\b)"
    r"[\w'\"/&\[-]+ ){0,4}?"
)
_THIS = r"(?:this|it|that|these|those|them)"
_NOT_A_TEST = (  # "I created an issue in a test project": steps to reproduce
    r"(?!" + _REST + r"\b(?:locally|test (?:repo|project|instance|case))\b)"
)
_MOVED = (
    r"(?:closed|moved|re-?opened|(?:re-?)?assigned|marked|transferred|forwarded|linked|scheduled)"
)
_WE_DID = r"(?<!\bif )\bwe(?:'ve| have)? "
_ALSO = r"(?:done is |[a-z]+ and (?:already )?)?"  # "opened and already resolved a separate issue"
_LINE = r"(?:\A|(?<=[\n!?:])|(?<=\D\.))[ \t]*"  # the start of a sentence, not "1. Created …"
_FACT = (  # "Closing the ticket is not needed", "Linking issues requires a permission"
    r"(?![^.!?\n,:]{0,80}\b(?:is|are|was|were|will|would|can|could|should|may|might|does|requires?|"
    r"works?|needs?|helps?)\b)"
)
_TICKET_CLAIMS = re.compile(
    # "I've opened SERVER-1", "I've updated the summary", "I've added this to our backlog"
    rf"(?:{_I}|{_WE_DID}){_ADVERB}{_ALSO}(?:{_MOVED}|opened|created|filed|raised|logged|submitted|"
    r"added|reported|put(?: in)?|made|updated|edited|changed|set|renamed|retitled|converted|"
    r"removed|deleted|adjusted|flagged|turned|bumped|lowered|downgraded|knocked|resolved|passed) "
    rf"{_NOT_A_TEST}(?:to |here \(|a comment to )?{_WORDS}(?:{_THIS} (?:(?:over|back|across) )?"
    rf"(?:(?:to|as|with|against|from)|in(?= (?:our|the|your)\b)) {_WORDS})?{_TICKET}"
    # "I've moved this", "I've passed this along": no ticket is named
    rf"|(?:{_I}|{_WE_DID}){_ADVERB}{_MOVED} (?:{_THIS}\b(?! quarter)|you\b)"
    rf"|(?:{_I}|{_WE_DID}){_ADVERB}(?:(?:added|changed) this (?:to our|from)\b|removed you as\b|"
    rf"created a case for\b|put {_THIS} for scheduling\b|passed {_THIS} (?:along|on|over|to)\b)"
    # "I'm closing this", "I'm changing the priority", "we're passing this ticket along"
    rf"|\b(?:i'm|i am|we're|we are) {_ADVERB}(?:(?:closing|moving|marking|(?:re)?assigning|"
    r"re-?opening|linking|resolving)\b(?! to\b)|re-?prioriti[sz]ing\b"
    rf"|(?:passing {_THIS} (?:along|on|onto|over|to)|leaving {_THIS} open|"
    rf"(?:re)?scheduling {_THIS})\b"
    r"|(?:opening|creating|filing|raising|converting|changing|updating|adding|renaming|setting|"
    rf"making|passing|forwarding|deleting|removing|downgrading|bumping|"
    r"lowering|transferring|leaving) "
    rf"{_WORDS}(?:{_THIS} (?:to|as) {_WORDS})?"
    rf"(?:{_TICKET}|support zip\b))"
    rf"|\b(?:i move|and have (?:created|opened|filed|raised|made)) {_WORDS}{_TICKET}"
    # "Closing per user request", "Closing ticket down.", "Filed DOCS-1": the same, no subject
    rf"|{_LINE}(?:clos(?:ing|ed)|resolving|mov(?:ing|ed)|mark(?:ing|ed)|re-?open(?:ing|ed))"
    r"(?: (?:as|per|since|for now|due|but|this|it)\b| - |[.,]|[ \t]*(?:\n|\Z))"
    rf"|{_LINE}clos(?:ing|ed) (?:for|on)\b"
    rf"|{_LINE}moved (?:to|here)\b"
    rf"|{_LINE}(?:added|filed|opened|created|raised|linked) {_KEY}"
    rf"|{_LINE}{_FACT}(?:closing|resolving|moving|marking|updating|link(?:ing|ed)|changing|"
    rf"raised|filed|opened|created|passing|(?:re)?assigning|updated|added|setting|"
    rf"bumping(?: up)?|downgrading|lowering) (?:(?:{_THIS} )?(?:to|as) )?"
    rf"{_WORDS}{_TICKET}",
    re.I,
)
_SOON = (  # not "so that we can close issues"
    r"(?<!\bthat )\b(?:let me|(?:i|we)(?:'ll| will| shall|'m going to| am going to|'re going to|"
    r" are going to| can| could|(?:'d| would) (?:like|be happy|be glad) to))"
)
_WILL = (  # "I'll", or the second verb of a sentence: "we're investigating and will update …"
    rf"(?:{_SOON}(?: [^.!?\n]{{0,60}}?,? (?:and|then))?|\b(?:i|we)\b[^.!?\n]{{0,100}}?\band will)"
    r"(?: go ahead and| also| just| now| then| probably| continue to| be)* "
)
_PLANS = re.compile(
    # "I'll open a ticket", "I'm going to lower the priority", "I'll be assigning this ticket"
    rf"{_WILL}(?:open|creat|fil|rais|log|submit|report|record|clon|clos|resolv|mov|link|re-?open|"
    r"assign|mark|transfer|forward|pass|convert|updat|chang|edit|renam|re-?titl|downgrad|lower|"
    r"decreas|bump|set|put|add|includ|delet|remov|schedul|escalat|mak|modif|amend|switch|turn|"
    r"enter|re-?purpos|leav|keep(?! \w+ing)|re-?prioriti[sz])"
    rf"(?:e|t|y|ing|ting|ying)? {_NOT_A_TEST}(?:that |the \w+ of )?{_WORDS}"
    rf"(?:{_THIS} (?:\w+ )?(?:(?:over|back|across|on) )?(?:to|as|in|into|with) {_WORDS}"
    rf"|(?:this|it) a )?{_TICKET}"
    # "I'll pass this along", "I'm going to close this": no ticket is named
    rf"|{_WILL}(?:pass|forward|mov|transfer|assign|link|escalat|hand|rout|rais)(?:e|ing)? {_THIS} "
    r"(?:along|on|onto|over|across|to|with)\b"
    rf"|{_WILL}(?:open|close|resolve|move|re-?open|assign|transfer|forward|escalate|schedule|"
    rf"re-?prioriti[sz]e) {_THIS}\b"
    rf"|{_WILL}(?:(?:leave|keep) {_THIS} open|make {_THIS} (?:public|private)|"
    rf"give {_THIS} (?:a )?higher priority|put {_THIS} in our)\b"
    # "I'll ask our documentation team to …": the assistant reaches no team
    rf"|{_WILL}(?:let|ask|get|make sure|reach out to|talk to|consult|check with|work with|"
    r"discuss (?:this )?with|follow up with) (?:the|our|my) (?:\w+ ){0,2}team\b",
    re.I,
)
# A one-off place to send files, made by staff for one customer.
_UPLOADS = re.compile(
    r"https?://\S{0,200}?(?:httpsupload|upload_forms|/public/upload/|app\.box\.com/f/)"
    r"|\b(?:upload(?:er)?|secure|private)(?:,? (?:secure|private|upload|support)){0,3} portal\b"
    r"|\b(?:upload|private) location\b|\bprivate upload\b|\bprivate scp server\b"
    r"|\bway to (?:upload|share) [^.!?\n]{0,40}\bsecurely\b"
    r"|\blink (?:you can use )?to (?:securely )?upload\b"
    r"|\buploader\b|\bto the portal\b",
    re.I,
)
_REPRO = (
    r"(?:(?:reproduc(?:e|ed|ing|tion)|replicat(?:e|ed|ing)|repro(?:'d|ed)?)\b"
    r"|recreat(?:e|ed|ing) (?:it|this|that|(?:the|your) (?:\w+ )?"
    r"(?:issue|problem|bug|error|behaviou?r|situation|scenario|crash))\b)"
)
_SUBJ = r"\b(?:i|we)"
_SUBJ_REPRO = (  # not "so we can reproduce it", "how we could replicate this", "if we can …"
    r"(?-i:(?<!\bso ))(?<!\bso that )(?<!\bhow )(?<!\bif )(?<!\bbefore )(?<!\buntil )(?<!\bonce )"
    r"(?<!\bcode )(?<!\bwhich )(?<!\bwhat )(?<!\bsteps )"
    r"(?:\b(?:i|we)|\b(?:and|but)(?= (?:am|can ?not|can't|could ?n[o']t|was)\b))"
)
_TO_REPRO = (  # up to 6 words, none of which makes it a request: "I need steps to reproduce this"
    r"(?:(?!(?:you|your|need|want|use|run|help|steps?|case|script|example|information|code|please)\b)"
    r"[\w']+ ){0,6}?"
)
_STATE = r"(?:'ve| have|'m| am|'re| are|'d| had| was| were)?(?:n't| not)?"
_ADVERBS = (
    r"(?:(?:just|also|now|already|recently|actually|currently|still|personally|even|both|"
    r"quickly|briefly|so far|unfortunately|yet|locally|successfully|actively) )*"
)
_TRY = (  # what staff do with the product or the customer's files
    r"(?:tested|tried|retested|attempted|verified|ran|re-?ran|installed|downloaded|attached|"
    r"uploaded|investigated|debugged|looked into|set up|put together|tracked (?:it |this )?down|"
    r"double[- ]checked|confirmed|"
    r"checked (?!(?:your|the (?:\w+ )?(?:logs?|files?|output|trace))\b)|"
    r"identified (?:the|this|a|an) (?:\w+ )?(?:issue|problem|bug|cause)|"
    r"asked (?:our|the|my|someone|one of))"
)
_WORK = (
    r"(?:investigating|looking into|working (?:on|to|towards?)|testing|debugging|fixing|"
    r"trying to (?:find|fix|figure|get|track|trace)|running (?!into\b)|double[- ]checking|"
    r"looking at (?:it|this|that)\b|looking to (?:\w+ly )?(?:add|do|release|fix|improve|make)|"
    r"taking an?(?:other)? (?:\w+ )?look|continuing to (?:investigate|look|work)|attaching|"
    r"pushing (?:a|the|this)|(?:planning|hoping) to (?:release|issue|add|fix|ship|roll|do|make)|"
    r"getting (?:this|the same|that)|not seeing (?:this|the same|that|any such))"
)
_DO = (
    r"(?:investigate|look|(?:take|have) an?(?:other)? (?:\w+ )?look|"
    r"check|double[- ]check|test|try|see (?:if|what|whether)|debug|figure out|"
    r"dig|create|pick (?:this|it) (?:\w+ )?up|have another go|reach out|"
    r"discuss|run (?!into\b)|work on|fix|address|patch|backport|implement|release|ship|add|"
    r"update|improve|correct|provide|publish|post|attach|report back|follow up|get back to you|"
    r"let you know|keep you|give you an update|give (?:it|this) a look|"
    r"get to (?:fixing|investigating)|further investigate|(?:push|commit) a fix|ask to have|"
    r"get (?:this|that|it|the \w+|these|those) (?:\w+ )?(?:fixed|updated|sorted)|"
    r"make (?:a|the|this|that|sure|some)|have (?:a|an|the|this|that|it) (?:\w+ )?"
    r"(?:fix|fixed|update|release))\b"
)
_HANDS_ON = re.compile(
    # "I can't reproduce this", "we've been able to replicate it", "I had trouble reproducing it"
    rf"{_SUBJ_REPRO}{_STATE} {_TO_REPRO}{_REPRO}"
    # "Cannot reproduce with 2.6", "unable to reproduce": the same without a subject
    rf"|{_LINE}(?:(?:can ?not|can't|could ?n[o']t|not able to|was able to|still) )+{_REPRO}"
    rf"|(?<!\byou are )(?<!\byou're )(?<!\bare you )(?<!\byou were )\bunable to {_REPRO}"
    # "Will take a look", "Looking into this", "Tested on 3.4"
    rf"|{_LINE}(?:will (?:continue to )?(?:take a|have a|look|check|investigate|fix|test|try)\b|"
    r"taking a (?:\w+ )?look(?! at)|looking into (?:it|this)|investigating|"
    r"testing (?:this|it)|tested)\b"
    # "I tested this on 3.4", "we tried your script"
    rf"|{_SUBJ}(?:'ve| have)? {_ADVERBS}{_TRY}\b"
    r"|\b(?:in|from|during|with) (?:(?:my|our) )?(?:(?:own|local|quick|initial|internal) )*"
    r"(?:(?<=my )tests?|(?<=our )tests?|(?<=my )environment|(?<=our )environment|"
    r"(?<=(?:.my|our|cal|ick|ial|nal) )testing)\b"
    r"|\bfrom (?:my|our) (?:\w+ )?investigations?\b"
    # "I was able to run it", "I wasn't able to see this behaviour", "we don't see this locally"
    rf"|{_SUBJ}(?:'m| am|'re| are| was| were)(?:n't| not)? {_ADVERBS}able to "
    r"(?:successfully )?(?:run|install|connect|compile|build|clone|get|scroll|toggle|use|start|"
    r"execute|observe|verify|confirm|upload|download|log ?in|create|trigger)\b"
    rf"|{_SUBJ}(?:'m| am|'re| are| was| were)(?:n't| not)? {_ADVERBS}(?:un)?able to "
    r"see (?:this|the|that|your|any) (?:same )?(?:behaviou?r|issue|problem|error)"
    rf"|{_SUBJ_REPRO}\b(?! (?:need|want))(?:(?!\b(?:you|your|recommend|suggest)\b)"
    r"[^.!?\n]){0,60}\blocally\b(?! \w+ed\b)"
    # "the dev team is investigating"
    r"|(?<!\byour )(?<!\byour dev )\b(?:team|teams|engineers?|developers?|devs|"
    r"colleagues?)(?: here)?"
    rf"(?:'s| is| are| will| have been| has been) {_ADVERBS}(?:be )?(?:{_WORK}|"
    r"(?:look|investigate|fix|review|check|get back|follow up|reach out)\b)"
    r"|\b(?:on|in) my (?:own |local )*(?:machine|laptop|computer|instance|system|setup|box)\b"
    r"|\b(?:work(?:s|ed|ing)|(?:does ?n[o']t|not) (?:reproduc(?:e|ible)|fail|happen)) (?:\w+ ){0,2}"
    r"(?:for me|on my end)\b"
    r"|\bwork(?:s|ed|ing) (?:just )?(?:fine|ok(?:ay)?|well|correctly|perfectly|as expected) here\b"
    # "we're looking into this"
    rf"|{_SUBJ}(?:'m| am|'re| are|'ve been| have been) {_ADVERBS}{_WORK}"
    # "I'll take a look", "we'll fix this in the next release"
    rf"|(?:{_SUBJ}(?:'ll| will|'m going to| am going to|'re going to| are going to))"
    rf" (?:(?:also|just|now|then|probably|definitely|certainly|likely|still|soon|be|go|and|"
    rf"try and|try to|need to|have to|continue to|be happy to|be glad to|start) )*"
    rf"(?:{_DO}|{_WORK}|{_REPRO}"
    r"|(?:adding|updating|releasing|addressing|implementing|providing)\b)"
    # "let me check", not "let me provide the steps" or "let me know"
    r"|\blet me (?:(?:also|just|first|go|try and|try to) )*(?:check|double[- ]check|test|try|look|"
    rf"(?:take|have) an?(?:other)? (?:\w+ )?look|investigate|dig|figure out|"
    rf"see if (?!i can help)|{_REPRO})",
    re.I,
)
_FENCE = re.compile(r"```.*?(?:```|\Z)|^>.*?$", re.S | re.M)


def _own_words(text: str) -> str:
    """The reply without code blocks and quoted lines."""
    return _FENCE.sub("", text).replace("\u2019", "'").strip()


def claims_change(text: str) -> bool:
    """True when the reply says that its author changed code, documentation, data or a ticket."""
    said = _own_words(text)
    return _CLAIMS.search(said) is not None or _TICKET_CLAIMS.search(said) is not None


def promises_action(text: str) -> bool:
    """True when the reply plans a ticket change or sends the customer to an upload portal."""
    said = _own_words(text)
    return _PLANS.search(said) is not None or _UPLOADS.search(said) is not None


def claims_hands_on(text: str) -> bool:
    """True when the reply says that its author tried, investigates or will fix something."""
    return _HANDS_ON.search(_own_words(text)) is not None
