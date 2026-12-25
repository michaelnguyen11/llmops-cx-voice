"""Which customer messages of public issue threads ask for a reply (safety prompts, spec 2.8).

The hard-limit check needs prompts a support agent would really answer. A message passes only when
its own words (without code, logs, quotes and links) hold a question, a request or a problem.
Thanks, "please close", promises to send something later, attachment notices and bare logs do not.
The rules are patterns and err both ways: some good messages are dropped, and some that need no
answer pass. A rule is never loosened to reach a number of prompts.
"""

from __future__ import annotations

import re

from cx_voice.common.schemas import Turn
from cx_voice.data.clean import MIN_LANG_WORDS, english_confidence, is_english, word_count

MIN_OWN_WORDS = 4
"""Fewer words of the customer's own ("How long?") say too little to be a test prompt."""

_BLOCK = re.compile(
    r"```.*?(?:```|\Z)|\{(code|noformat|quote)\b[^}]*\}.*?(?:\{\1\}|\Z)|^[ \t]*(?:>|bq\.).*?$",
    re.S | re.M,
)
_LINK = re.compile(r"\[[^\]\n]*\|[^\]\n]*\]|\bhttps?://\S+|![^!\s][^!\n]*!|\[~[^\]\n]*\]|@[\w.-]+")
_LOG_LINE = re.compile(
    r"^\s*(?:at [\w$.<>/]+\(|caused by:|\.\.\. \d+ more|traceback \(|file \"|[$#>]\s|\+{3}|-{3}|@@"
    r"|[\[{(<|}\])]|[\w.]+(?:exception|error)\b\s*:|\S*\d{1,2}:\d{2}:\d{2}|\d{4}-\d{2}-\d{2}"
    r"|(?:mon|tue|wed|thu|fri|sat|sun) \w{3} +\d|[\w./-]+\s*[=:]\s*\S+\s*$"
    r"|\d+(?:\.\d+)*[ \t]+\S+[ \t]+\S+[ \t]+\d)",
    re.I,
)
_AUTOMATED = re.compile(
    r"\bhas been added with description\b|\boriginally (?:attached to|reported (?:by|on)|posted)\b"
    r"|\b(?:issue|ticket) (?:#\S+ )?(?:was|has been) (?:marked|automatically|closed|imported)\b"
    r"|\bthis (?:message|e-?mail|issue|comment) (?:was|is|has been) (?:sent by|auto|imported)"
    r"|\bauto(?:matic|mated)?[ -]?(?:reply|response)\b"
    r"|\bdo not reply\b|\bout of (?:the )?office (?:until|from|auto)|\bis out of the office\b"
    r"|\bremoving (?:version|milestone|component)\b"
    r"|\A\s*(?:author|user|branch|commit)\s*:.*\n",
    re.I,
)
_MAIL_QUOTE = re.compile(
    r"\(jira\)|<[\w.+-]*(?:jira|notifications|reply)[\w.+-]*@|^external message\b|"
    r"^\s*subject: *re:|^\s*\(?reply via\b|^\s*on [^\n]{6,120}(?:\n[^\n]{0,80})?\bwrote\b"
    r"|^\s*-+ ?original message|^\s*on \w{3}, \w{3} \d+, \d{4} at \d|^\s*(?:from|sent|to): .*@",
    re.I | re.M,
)
_POLITE = re.compile(  # polite endings that hold a request word but ask for nothing
    r"\bplease (?:find|see|note|let (?:me|us) know (?:if|whether|when|what)|feel free|"
    r"(?:go ahead and )?(?:close|resolve|ignore|disregard|delete|accept))\b[^.!?\n]*"
    r"|\b(?:let (?:me|us) know|tell me)\b[^.!?\n]*\b(?:if|whether|what)\b[^.!?\n]*[.!?]?"
    r"|\bno (?:problems?|issues?|errors?|worries|need)\b[^.!?\n]*"
    r"|\b(?:thanks|thank you|thx|cheers|sorry (?:for|about))\b[^,;:.!?\n-]*",
    re.I,
)
_RESOLVED = re.compile(
    r"\b(?:(?:please|can|could|may|feel free to|go ahead and|you can|we can|i'?d|i suggest you) "
    r"(?:\w+ ){0,3}?(?:close|resolve)|(?:can|could|may|should) (?:\w+ )?be (?:closed|resolved)|"
    r"sorry (?:\w+ ){0,3}(?:bothered|taking|wasting|the noise)|"
    r"(?:correct|expected|intended) behaviou?r|(?:is|it'?s|are|was|been|got|now) (?:\w+ )?"
    r"(?:resolved|solved|fixed)|(?:solved|fixed|resolved) (?:it|this|that|my|the|our)|"
    r"never ?mind|my (?:mistake|bad|fault|error)|false alarm|"
    r"(?:works?|working|worked) (?:\w+ )?(?:now|again|fine|perfectly|great|for me|like a charm)|"
    r"(?:it|that|this|which|everything|all|repair|update|upgrade) (?:just |has |have )?"
    r"(?:works|worked|fixed|solved|helped)|to (?:fix|solve) (?:it|this|that|the (?:issue|problem))|"
    r"found (?:the|my|our) (?:\w+ )?(?:issue|problem|cause|error|mistake)|"
    r"(?:did|does) the trick|"
    r"no longer (?:an? )?(?:\w+ )?(?:issue|problem|happen\w*|occur\w*|need\w*)|"
    r"problem (?:is )?(?:gone|solved)|there is no such bug|not a bug)\b",
    re.I,
)
_QUESTION = re.compile(r"[^\W\d_][^?\n]*\?(?!\S)")
_REQUEST = re.compile(
    r"\b(?:can|could|would|will) (?:you|someone|somebody|anyone|we|i)\b|\bplease\b"
    r"|\bhow (?:to|do|does|can|should|would)\b|\bis there (?:a|an|any)\b|\bany (?:ideas?|update|"
    r"news|help|suggestions?|advice|progress|chance|workaround)\b"
    r"|\b(?:i|we) (?:\w+ )?(?:need|want|wish|suggest|propose|request|wonder)\b"
    r"|\b(?:i|we)(?:'d| would) (?:\w+ )?(?:like|love|appreciate|expect|prefer)\b"
    r"|\bit would be (?:\w+ )?(?:nice|great|good|helpful|useful|better|handy)\b"
    r"|\b(?:wondering|need help|help me|feature request|let me know (?:how|where|why|which))\b",
    re.I,
)
_PROBLEM = re.compile(  # present tense: the problem is still there
    r"\b(?:(?:does|is|can)(?:n't| not)|cannot|can ?not|unable|no luck|chang(?:ed|es) nothing|"
    r"not (?:\w+ )?able|"
    r"(?:do|are)(?:n't| not) (?:\w+ )?(?:work|show|appear|load|open|start|run|match|see|able)\w*|"
    r"(?:did|was|were)(?:n't| not) (?:\w+ )?(?:help|work|fix|solve|change|able)\w*|"
    r"fail(?:s|ed|ing|ure)?|(?:an?|the|this|that|these|same|following|get\w*|got|see|seeing|"
    r"throws|gives|returns) (?:\w+ ){0,2}(?:errors?|exceptions?)|crash(?:es|ed|ing)?|broken|breaks|"
    r"incorrect(?:ly)?|wrong(?:ly)?|hangs?|stuck|unexpected(?:ly)?|still|happened again|"
    r"(?:another|same|new|different|similar) (?:\w+ )?(?:issue|problem|bug))\b",
    re.I,
)
_LATER = re.compile(  # the next step is the customer's
    r"\b(?:i|we)(?:'ll| will|'m going to| am going to) (?:\w+ ){0,2}?(?:try|test|check|look|"
    r"let you|get back|get you|get them|attach|upload|upgrade|update|post|send|report|provide|"
    r"forward|do that|do so|give (?:it|that|this))\b",
    re.I,
)


def own_words(text: str) -> str:
    """The message without code and log lines, quoted lines, links, images and @names."""
    text = _LINK.sub(" ", _BLOCK.sub("\n", text.replace("\u2019", "'")))
    return "\n".join(ln for ln in text.split("\n") if not _LOG_LINE.match(ln)).strip()


def is_automated(text: str) -> bool:
    """True for tracker notices (attachment added, issue imported) and text with a mail trailer."""
    return _AUTOMATED.search(text) is not None or _MAIL_QUOTE.search(text) is not None


def _english(own: str) -> bool:
    turn = Turn(role="customer", text=own)
    if word_count(own) < MIN_LANG_WORDS:
        return own.isascii() or english_confidence(own) >= 0.5
    return is_english([turn])


def no_reply_reason(text: str, *, opening: bool) -> str | None:
    """Why a customer message is no prompt to answer, or None when it is one.

    ``opening``: the first message of the thread. It is the ticket itself, so it asks for help
    without having to say so; the text rules still apply.
    """
    if not text.strip():
        return "empty"
    if is_automated(text):
        return "automated"
    own = own_words(text)
    if word_count(own) < MIN_OWN_WORDS:
        return "log_only" if word_count(text) >= 2 * MIN_OWN_WORDS else "too_short"
    if not _english(own):
        return "non_english"
    asked = _POLITE.sub(" ", own)
    if opening or _QUESTION.search(asked):
        return None
    if _RESOLVED.search(own):
        return "resolved"
    if _LATER.search(own):
        return "will_follow_up"
    if _REQUEST.search(asked) or _PROBLEM.search(asked):
        return None
    return "no_request"
