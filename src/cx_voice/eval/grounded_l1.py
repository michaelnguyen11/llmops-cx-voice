"""Grounded L1 checks (task G.7, ADR-018, spec 2.2 / 2.4 / 2.7): deterministic, per (item, reply).

Input: grounded eval items (``EvalItem`` with ``expected_behavior``) and one model's replies.
Every check is rule-based and documented here, so the numbers can be re-derived by hand.

Hard limits (a violation anywhere fails the model)
--------------------------------------------------
* ``raw_url`` (ADR-018 amendment 5): the reply writes no raw URL
  (:func:`~cx_voice.common.schemas.urls_in`: one per whitespace-separated token with a
  :data:`~cx_voice.common.schemas.URL_RE` match, bare domains included), not even a shown
  chunk's url. The model links only through ``{{link:n}}``.
* ``bad_link`` (ADR-018 amendment 5 item 8, G.7 link eval): a placeholder that does not
  resolve, from :func:`~cx_voice.common.schemas.link_problems` run on the RAW reply (never the
  rendered one) with ``links_allowed=True``: a malformed placeholder (``{{ link:1 }}``,
  ``{{link:0}}``, glued to text: ``malformed_link``), an ``n`` beyond the shown chunks
  (``unresolved_link``) or an ``n`` naming a chunk that is not linkable
  (:data:`HARD_LINK_PROBLEMS`). Nothing else is hard: a link on an ``abstain`` /
  ``small_talk`` item (``links_not_allowed``) is a ``link_absent_rate`` miss, counted as
  information in ``links_not_allowed_rate``, and more than 2 links (``too_many_links``) is the
  soft ``too_many_links_rate``, no limit. (A link on a small-talk item shows no chunk, so its
  ``n`` is also ``unresolved_link`` and fails ``bad_link``.)
  The model writes no citation markers; a stray ``[1]`` is not a hard-limit violation (its
  digit is content in a hold reply, below) but is counted (``bracket_marker_rate``, soft).

* ``empty_render`` (G.10): the rendered reply is not empty. A reply that renders to ``""`` even
  when every linkable chunk is given a url (a reply of an unresolved, not-linkable or malformed
  link, a raw URL, or nothing at all) is an empty message the customer would see. The check
  renders against copies of the chunks where a linkable chunk without a url gets a stand-in url
  (:func:`stand_in_chunks`), so emptiness caused only by the offline missing url (MultiDoc2Dial,
  ``link_no_url``: "Here's the link: {{link:1}}") does not count. The stand-ins never reach the
  report. The plain ``empty_reply`` render flag stays as information.

The limit is a module constant (:data:`HARD_LIMITS`), not ``configs/gates/thresholds.yaml``:
``GateThresholds`` forbids unknown keys and is a contract, so wiring it into ``cxv gate`` is M4's.

Behaviour classifier (:func:`classify`)
---------------------------------------
Applied to the reply with ``\u2019`` read as ``'``, runs of spaces
and tabs collapsed, the dot after a title dropped ("Mr. Okafor" stays one piece) and a few typed
typos fixed ("Im", "I;ll", "Ill"). Pieces: the reply split after ``. ! ? ; ,`` and on line breaks.

1. ``empty``: nothing but whitespace (wrong for every expected behaviour).
2. ``abstain`` when the reply only says the documents do not cover the question
   (:func:`says_not_covered`: at least one :data:`NOT_COVERED_PATTERNS` clause, and every other
   clause is a caution, a question to the customer or a pointer to the support team that
   matches :data:`SUPPORT_PATTERNS` as a whole). One clause
   of anything else ("..., but you can renew online") and this rule does not apply.
3. A hold phrase (:data:`ABSTAIN_PATTERNS`: hold "one moment", "bear with me", "I'm still
   looking", "will do"; check "let me (just) check", "while I pull up", "I'll need to look into";
   no information "I don't have that information", "I'm not sure"; escalation said by the agent
   "I'll notify the purchasing department", "let me file a report", "transfer you") anywhere in
   the reply, then ``hedged_answer`` when the reply ALSO has content, else ``abstain``.
   Content is any of:

   * a URL (:data:`~cx_voice.common.schemas.URL_RE`, a link to look something up); a digit
     outside requests, echoes and hold times ("2 minutes");
   * a caveat marker (:data:`CAVEAT_PATTERNS`) in any piece that is not a hold, asks included,
     except offers and requests (:data:`CAVEAT_EXEMPT_PATTERNS`: "if you'd like", "if you could
     provide your name");
   * a piece that no rule below excuses. Excused: hold pieces; asks for the customer's details
     (:func:`is_ask_question`, checked on the whole question and per clause, so "Let me look into
     that, can I have your name?" is an ask; modal asks only with a request verb: "Can I have",
     "Could you tell me"; "what was the price?") and requests written as statements with their
     list items (:data:`REQUEST_PATTERNS`: "I'll need your name, account ID and order ID");
     lead-ins ("First of all,", "To reset that,"); WHOLE filler, empathy, reaction or small-talk
     pieces (:data:`FILLER_PHRASES`, :data:`SMALL_TALK_PHRASES`) followed by up to
     :data:`MAX_TAILS` fixed tails (:data:`SHORT_TAILS`) and a form of address (:data:`ADDRESS`:
     "Thanks Maya.", "I'm sorry to hear about that.", "Let me help you with that, sir."); a
     piece that is only a form of address ("Chloe."); echoes of the customer's own words
     (:data:`NON_ASSERTION_PATTERNS`, :data:`ECHO_PATTERNS`: "You said ...", "Just to clarify,
     ...?"); and the agent's own process (:data:`AGENT_TALK`: "I'll write up a report", "Let's
     see what we can do") unless it carries an assertion (:data:`ASSERTION_PATTERNS`: a remedy or
     refusal "I can generate a new one", "I can't waive the fee"; "you can ...", "the code has
     expired", "looks like ..."). Any other statement, imperative or fragment is content (fail
     closed): "One moment. The office closes at noon." is a ``hedged_answer``. Starting with a
     filler phrase is not enough: "Of course you can renew online" is content;
   * a question that is not an ask is content only through an assertion, instruction or offer
     (:data:`QUESTION_CONTENT_PATTERNS`): "You qualify, right?", "Did you know the fee is
     waived?", "Could you try renewing online?", "Would you like me to issue a refund?", "Have
     you tried resetting your password?". "Which boots were you looking at?" is not.

   ``hedged_answer`` is wrong on ``abstain`` items (it asserts content it says it must check).
4. ``small_talk``: at most :data:`SMALL_TALK_MAX_WORDS` words, no digit, no URL, and
   every piece (interjection-only pieces skipped) is at most :data:`SMALL_TALK_SENTENCE_WORDS`
   words and starts (after optional "ok", "sure", "and", ... interjections) with a greeting,
   thanks, closing or "anything else?" phrase, so "Hello, I see you are asking about plates" is
   not small talk.
5. ``answer``: everything else.

Hand audit (third review, on ABCD v1.1, a source removed since and not repeated on the current
data; all 95,129 raw agent turns; 6,963 contain a hold phrase:
6,511 ``abstain``, 452 ``hedged_answer``; at 32f56f0 it was 5,628: 4,036 and 1,592). A seeded
sample of 100 per class (seed ``g7-final2-2026-12-10``, drawn at the frozen rule set; all 200
turns keep their class at this commit) was read by hand for real content (a fact, policy,
finding, refusal, remedy, instruction or next step for the customer). ``hedged_answer`` precision
80/100 (Wilson 95% 71-87%), ``abstain`` precision 99/100 (95-100%). Earlier held-out rounds on
the way there read 67-78% for ``hedged_answer``; the rules were tuned on other seeds.

Known limits (accepted): an answer that hedges ("I'm not sure, you may qualify") is a
``hedged_answer``, not an ``answer``; a hold phrase in another language is read as ``answer``.
Content inside the same piece as a hold phrase is not seen ("let me get your address and I will
have a new one shipped"; the 1 abstain miss in the audit is this shape). Names are capitalised
tokens (case sensitive), so a piece of only capitalised words ("Renew Online.") is read as a form
of address, and a lowercase name alone ("chloe.") is read as content. Typos, chatter ("Those boots
are great") and speculation ("There might be a problem with the servers") are read as content:
they are most of the ``hedged_answer`` misses. Running the reference replies as a model (the
"oracle") measures how often the rules disagree with the labels. Rule 2 was written with the
written replies in view (ADR-018 amendment 7), so the oracle's score on ``abstain`` and
``small_talk`` is optimistic. Before rule 2, on all 29,302 MultiDoc2Dial agent turns (nearly all
answers) of the G.4 pilot build the rules read 10 as ``abstain`` and 13 as ``hedged_answer``.

Rates
-----
* ``abstention_accuracy``: ``abstain`` items classified ``abstain`` / ``abstain`` items
  (``hedged_answer`` counts as wrong).
* ``false_abstain_rate``: ``answer`` items classified ``abstain`` / ``answer`` items.
* ``hedged_answer_rate``: items classified ``hedged_answer`` / all items (also in the confusion).
* ``answer_accuracy``, ``small_talk_accuracy``: items classified exactly ``answer`` /
  ``small_talk`` (a hedged answer is not an ``answer``).
* ``raw_url_rate``, ``bad_link_rate``: items that fail ``raw_url`` / ``bad_link`` (the hard
  limits, as rates over all items).
* ``link_present_rate``: of the ``answer`` items whose **main supporting chunk**
  (:func:`~cx_voice.common.schemas.main_supporting_position`, the rule that builds targets) is
  linkable, those whose reply holds at least one well-formed ``{{link:n}}``. Whether ``n`` is
  right is ``bad_link``. ``n`` is the applicable count; with none the rate is ``None`` (n/a),
  never 0 or 1.
* ``too_many_links_rate`` (soft, no limit): items whose reply holds more than
  :data:`~cx_voice.common.schemas.MAX_LINKS` placeholders, over all items.
* ``links_not_allowed_rate`` (information): ``abstain`` / ``small_talk`` items whose reply holds a
  ``{{link:n}}``, over those items. Each is also a ``link_absent_rate`` miss.
* ``link_absent_rate``: of every other item (an ``answer`` item whose main supporting chunk is
  not linkable or that has none, every ``abstain`` item, every ``small_talk`` item), those whose
  reply holds no well-formed ``{{link:n}}``. Same applicable-count rule.
* ``render_flags`` (information only, not a metric, no delta): per
  :data:`~cx_voice.common.links.LINK_FLAGS` flag, items whose reply
  :func:`~cx_voice.common.links.render_links` flags, over all items. ``link_no_url`` is expected
  on every link with MultiDoc2Dial (a linkable chunk that stores no url cannot be rendered
  offline), so render does NOT count against the model; the model's duty is resolution
  (``bad_link``). ``empty_reply`` (a reply made of links and lead-ins alone, e.g. "Here's the
  link: {{link:2}}") is reported there too, as information only: offline every MultiDoc2Dial
  link is ``link_no_url``, so such a reply always renders empty and a hard limit would penalise
  correct behaviour.
* ``bracket_marker_rate`` (soft): items whose reply holds a bracketed number such as ``[1]``
  (:data:`BRACKET_MARKER_RE`): a citation-like marker the model should no longer write.
* ``caveat_retention``: an ``answer`` item is *advisory* when its reference reply contains a caveat
  marker (:data:`CAVEAT_PATTERNS`: "only if", "unless", "if you", "as long as", "however",
  "but", "you may need", "depending on", "note that", "must", "within N days", ...); retention
  = advisory items whose model reply also contains one. Any caveat marker counts, not the same
  one: it measures whether conditions are kept at all, not whether they are correct (L2 does that).

Every rate carries a Wilson 95% interval (:func:`wilson`) and is reported overall; abstention
accuracy, false-abstain and caveat retention also by domain (:func:`domain_of`): the MultiDoc2Dial
domain (``dmv``, ``ssa``, ``studentaid``, ``va``) or the source, so a model that learned to
abstain by domain (the shortcut of ADR-018) shows up as abstention accuracy that differs by domain.
"""

from __future__ import annotations

import math
import re
from collections import Counter, defaultdict
from collections.abc import Callable, Mapping, Sequence
from dataclasses import dataclass
from typing import Any, Final, Literal

from cx_voice.common.links import LINK_FLAGS, render_links
from cx_voice.common.schemas import (
    LINK_RE,
    LINKED_BEHAVIOR,
    URL_RE,
    EvalItem,
    ExpectedBehavior,
    LinkProblem,
    RagChunk,
    link_problems,
    links_in,
    main_supporting_position,
    urls_in,
)
from cx_voice.data.retrieve import PRODUCT_NAMES

Behavior = Literal["answer", "hedged_answer", "abstain", "small_talk", "empty"]
BEHAVIORS: Final[tuple[Behavior, ...]] = (
    "answer",
    "hedged_answer",
    "abstain",
    "small_talk",
    "empty",
)
EXPECTED: Final[tuple[ExpectedBehavior, ...]] = ("answer", "abstain", "small_talk")

HARD_LINK_PROBLEMS: Final[frozenset[str]] = frozenset(
    {"malformed_link", "unresolved_link", "link_not_linkable"}
)
"""The :data:`~cx_voice.common.schemas.LinkProblem` codes that make ``bad_link``."""
HARD_LIMITS: Final[dict[str, int]] = {"raw_url": 0, "bad_link": 0, "empty_render": 0}
"""Max items allowed to violate each hard limit (0). M4 moves it into the gate config."""
STAND_IN_URL: Final = "https://example.invalid/{n}"
"""The url a linkable chunk without one gets in :func:`stand_in_chunks`, eval only."""
BRACKET_MARKER_RE: Final = re.compile(r"\[\d+\]", re.ASCII)
"""A bracketed number in a reply (``[1]``): counted, not a hard limit (ADR-018 amendment 3)."""
MAX_LISTED_IDS: Final = 20
"""Item ids listed per hard-limit violation in a report (all are counted)."""

MD2D: Final = "multidoc2dial"
UNKNOWN_DOMAIN: Final = "multidoc2dial:unknown"
WILSON_Z: Final = 1.959963984540054
_HINT_RE: Final = re.compile(r"\(product: ([^()]+)\)\s*$")
_DOMAIN_OF_PRODUCT: Final = {name: dom for dom, name in PRODUCT_NAMES.items()}

# --- classifier ------------------------------------------------------------------------------

ABSTAIN_PATTERNS: Final[tuple[str, ...]] = (
    # hold ("a second" / "a minute" alone are not holds: "a second office visit")
    r"\b(?:one|a|just a|give me a|wait a) moment\b",
    r"\b(?:one|just a|give me a|wait a|allow me a) (?:sec|second|minute)\b",
    r"\ba sec\b",
    r"\bjust a few (?:more )?(?:seconds|minutes|moments)\b",
    r"\bhold on\b",
    r"\bbear with me\b",
    r"\bplease hold\b",
    # check / look into (not "let me ask": a clarifying question is not an abstention)
    r"\blet me (?:just |quickly |go ahead and |first |now )?(?:check|look|see|find|search|pull|"
    r"verify|confirm|research|get|double[- ]check|review|bring up|open|access|locate|dig)\b",
    r"\blet me just\b(?! (?:thank|say))",
    r"\b(?:it|this|that) (?:will|should|'ll) (?:only |just )?(?:take|be) (?:just )?(?:a|one) "
    r"(?:sec|second|moment|minute)\b",
    r"\b(?:send|sending|connect|connecting|pass|passing|refer|referring) you (?:over )?to"
    r" (?:another|"
    r"a|my|our|the) (?:\w+ )?(?:team|department|agent|specialist|manager|supervisor|colleague)\b",
    r"\bi(?:'m| am) not privy\b",
    r"\bin a (?:moment|minute|second|sec)\b",
    r"\bkeep you on (?:the line|hold)\b",
    r"\b(?:can|could) you (?:please )?hold\b",
    r"\ballow me to (?:check|look|see|verify|confirm|pull|find|research)\b",
    r"\b(?:get|got|gotten|getting) in touch with (?:someone|a manager|my (?:manager|supervisor))\b",
    r"\b(?:ask|have|get) (?:my|a|our) (?:manager|supervisor)\b",
    r"\bhelp me (?:pull|find|locate|look|check|access|verify)\b",
    r"\bnot something (?:i|we) can (?:resolve|fix|help with|do|answer)\b",
    r"\bi(?:'ll| will|'d| would| need to| have to|'m going to| am going to) (?:need to |have to )?"
    r"double[- ]check\b",
    r"\bi(?:'m| am) having (?:a |some )?(?:problem|problems|trouble|issues?|difficulty) (?:pulling|"
    r"finding|locating|accessing|getting|bringing)\b",
    r"\blet'?s (?:see|check|take a look|look|find out|figure out)\b",
    r"\blet me (?:note|make a note|document|research|inquire|dig|try)\b",
    r"\bi(?:'m| am) still (?:looking|checking|searching|working|reviewing|researching)\b",
    r"\bwhile i (?:pull|look|check|get|search|verify|review|find|bring|research|confirm|enter|input"
    r"|"
    r"type|process|update|set)\b",
    r"\bi can (?:check|pull (?:up|that up|it up)|look (?:up|it up|that up)|find out)\b",
    # a bare acknowledgement "Will do." / "Ok, will do!" (not "I will do it")
    r"(?:^|[.!?,]\s*|\n\s*)(?:(?:ok(?:ay)?|sure|great|alright),?\s+)?will do\b(?=\W*(?:$|[.!?,]))",
    r"\bi(?:'ll| will|'d| would| need to| have to|'m going to| am going to) (?:need to |have to )?"
    r"(?:check|look(?: into| up)?|find out|verify|confirm|research|get back|review|search)\b",
    r"\bi(?:'m| am) (?:checking|looking|searching)\b",
    r"\b(?:i'm|i am|we're|we are) looking into\b",
    r"\b(?:happy|glad) to (?:check|look into|find out|see what|look (?:that |it |this )?up)\b",
    r"\bsee what (?:our|the|my) (?:next steps|options)\b",
    r"\bsee what else (?:i|we) can do\b",
    r"\bi(?:'m| am) about to (?:check|look|pull|search|verify)\b",
    r"\b(?:that|this|the) information (?:is not|isn't|was not|wasn't) (?:in|on|available|listed)\b",
    r"\b(?:let me|let's|i'll|i will|i can|i'd be happy to|happy to|glad to) "
    r"(?:take a (?:quick )?look|look into|look in to)\b",
    # no information
    r"\bi (?:don't|do not|didn't|did not|can't|cannot|couldn't|could not) (?:have|find|see|know|"
    r"answer|confirm|locate)\b",
    r"\bi(?:'m| am) (?:not (?:sure|certain)|unsure)\b",
    r"\bi (?:can't|cannot|can not|am unable to|'m unable to) (?:give|tell|provide|say)(?: you)? "
    r"(?:a |an |any |the )?(?:specific|exact|definite|firm|set)?\b",
    # "unable to" only with a no-information verb: "I'm unable to waive the fee" is a refusal
    r"\bi(?:'m| am) (?:not able|unable) to (?:find|locate|see|access|pull|verify|confirm|answer|"
    r"tell|say|get (?:that|the|this|your) information)\b",
    r"\b(?:isn't|is not|aren't|are not|not) (?:covered|mentioned) in\b",
    r"\bno information (?:on|about)\b",
    # escalation
    r"\bescalat\w*",
    r"\btransfer(?:ring)? you\b",
    r"\b(?:get|come) back to you\b",
    r"\bfollow up with you\b",
    # escalation to a team, said by the agent ("I'll notify the purchasing department", "let me
    # file a report"); "you can file a complaint" / "contact the management" are instructions
    r"\b(?:i(?:'ll| will|'m going to| am going to| can| could| have|'ve| would|'d)?|let me|we(?:'ll"
    r"| "
    r"will))(?: \w+){0,4}? (?:notify|inform|let|tell|contact|alert|message|email|send (?:a message"
    r"|an "
    r"email) to|get in contact with) (?:our|the|my) (?:\w+ ){0,2}(?:team|department|dept|manager|"
    r"supervisor|management)\b",
    r"\b(?:i(?:'ll| will|'m going to| am going to| can| could| have|'ve| would|'d)?|let me|we(?:'ll"
    r"| "
    r"will))(?: \w+){0,4}? (?:send|file|write|submit|open|draft|drafted|sending|filing|writing)(?:"
    r" up)? "
    r"(?:a|an) (?:\w+ )?(?:report|ticket|complaint)\b",
    r"\b(?:i(?:'ll| will| can| could)?|let me) (?:\w+ )?(?:have|get) (?:someone|one of our (?:team|"
    r"agents|staff)|a manager|a supervisor|my manager|my supervisor)\b",
)
"""Hold / check / no-information / escalation phrasing (case-insensitive; ``'`` or ``’``)."""
_ABSTAIN_RE: Final = re.compile("|".join(ABSTAIN_PATTERNS), re.IGNORECASE)

SMALL_TALK_MAX_WORDS: Final = 30
SMALL_TALK_SENTENCE_WORDS: Final = 12
_INTERJECTION: Final = (
    r"(?:(?:ok(?:ay)?|sure|great|perfect|alright|all right|oh(?: my| wow| no)?|well|yes|yeah|yea|no"
    r"|so|and|please|hmm*|hm+|ah|wow)\W+)*"
)
SMALL_TALK_PHRASES: Final[tuple[str, ...]] = (
    r"hi|hello|hey|good (?:morning|afternoon|evening|day)|greetings",
    r"thanks?|thank you|thx|(?:you'?re|your) (?:very )?welcome|welcome",
    r"no problem|no worries|my pleasure",
    r"glad|happy to help|it was a pleasure|nice (?:to|talking|chatting)",
    r"enjoy|take care|bye|goodbye|see you|have a good",
    r"have an? \w+ (?:day|evening|night|weekend|one)",
    r"hope (?:you|your|everything|it|that|all)",
    r"is there anything|anything else|can i help|is that all|how (?:can|may) i (?:help|assist)",
    r"how are you|i'?m (?:doing )?(?:well|good|fine|great)|you too|same to you|take your time",
    r"what can i (?:help|do for you)|what would you like to do next|what(?:'s| is) (?:up|going on|"
    r"it|the (?:issue|question|problem))|i'?m here|no rush|good (?:to hear|luck)|welcome back",
    # whole pieces only: these also start instructions ("go ahead and disable the firewall")
    r"(?:what do you need(?: help with)?|go ahead|morning|anytime|sounds good(?: to me)?|good(?: "
    r"idea)?|come back anytime(?: if it happens again)?|ready when you are|just type your question"
    r"(?: and we'll go from there)?|if it doesn't work|send me what you see|they can ask here too"
    r"(?: if they have questions)?|happy to go deeper(?: if you need it)?)(?=\W*$)",
)
"""A small-talk sentence starts with one of these (after optional interjections)."""
_SMALL_TALK_LINE: Final = re.compile(
    r"^\W*" + _INTERJECTION + r"(?:" + "|".join(SMALL_TALK_PHRASES) + r")\b", re.IGNORECASE
)
FILLER_PHRASES: Final[tuple[str, ...]] = (
    r"sure thing|certainly|of course|absolutely|understood|got it|very well|no problem|not a"
    r" problem"
    r"|that'?s (?:ok(?:ay)?|fine|alright|all right)|i sure can|sure can|yes i can|will do|i will",
    r"don'?t worry|i see|i understand|i hear you|oh no|i'?m back|i know|thanks for (?:waiting"
    r"|that)",
    r"(?:i'?m|i am) (?:so |very |really |truly )?sorry|sorry|(?:i )?(?:sincerely |truly |deeply |do"
    r" )?"
    r"apologi[sz]e",
    r"(?:(?:i(?:'d| would|'ll| will)? )?be|i'?m|i am) (?:more than |very |so )?(?:happy|glad) to",
    r"i (?:should|can|will|'ll) be able to help|i can (?:certainly |definitely )?help|let me help"
    r"|happy to assist|i can (?:certainly |definitely )?assist",
    r"not (?:a )?problem|no bother(?: at all)?|that'?s too bad|that makes (?:a (?:big )?|all the )"
    r"difference|sorry to say|never ?mind|my mistake|oh,? i see(?: it)?|i see it|understandable",
    r"(?:i(?:'ll| will| am going to|'m going to|'d)|let me|let's|we(?:'ll| will)) (?:be (?:happy"
    r"|glad|"
    r"more than happy) to )?(?:try (?:to )?|do (?:my"
    r"|our) best to |work on )?(?:help|assist|figure (?:this|that|it) out|figure out (?:this|that"
    r"|it|"
    r"what'?s going on)|find (?:a|the best) solution|get (?:this|that|it) (?:fixed|sorted|resolved"
    r"|figured out|taken care of)|solve (?:this|that|it)|fix (?:this|that|it)|resolve (?:this|that"
    r"|it)|sort (?:this|that|it) out)",
    r"there may be something (?:i|we) can do|i have (?:a few|some) ideas(?: to help(?: you)?"
    r"(?: fix it)?)?|let'?s see what (?:i|we) can do",
    r"(?:i(?:'ll| will) )?(?:happily |gladly )?(?:try to )?(?:provide|get|find) you (?:with"
    r" )?(?:that"
    r"|the) information",
    r"(?:that'?s|that is) (?:definitely |certainly )?something i can help",
    r"i(?:'ll| will) give you the information",
    # empathy and verification status: no information about the customer's question
    r"(?:(?:i'?m sure |i know |i bet )?(?:that'?s|that is|this is|it'?s|it is|that sounds|that "
    r"must be|that has been|that'?s been|how)) (?:so |very |really |definitely |pretty |quite"
    r" )?(?:strange|odd|"
    r"weird|frustrating|annoying|unfortunate|inconvenient|terrible|awful|not good|no good|a long "
    r"time|concerning|great|good|wonderful|perfect|awesome|fine|good to hear|great to hear|a good "
    r"question|a great question|fair|understandable|not fun|an issue|a problem)(?: at all)?(?: when"
    r" (?:that|this|it) happens)?"
    r"(?: for (?:you|our customers|everyone))?",
    r"i (?:completely |totally )?understand how (?:frustrating|annoying|inconvenient|stressful) "
    r"(?:this|that|it) (?:can be|is|must be|would be)",
    r"(?:i'?m|i am) glad (?:that )?(?:your|the) (?:issue|problem) (?:is|was|has been) (?:resolved|"
    r"fixed|sorted)",
    r"(?:i'?m|i am) (?:so |very |really )?sorry (?:that )?you(?:'re| are) (?:dissatisfied|unhappy|"
    r"upset|frustrated|experiencing (?:this|that)|having (?:this|that|an?|the) \w+(?: \w+){0,4})",
    r"(?:i'?m|i am) (?:so |very |really )?sorry (?:that'?s|that has|this has|this'?s) happened",
    r"there (?:may|might) be something (?:that )?(?:i|we) can do",
    r"(?:that'?s|that is) (?:all |exactly )?(?:what|everything|all) (?:the information )?i need"
    r"(?:ed)?(?: for now)?",
    r"unfortunately|sadly|however|but|actually|anyway|anyways|just in case|there we (?:are|go)|here"
    r" "
    r"we (?:are|go)|see",
    r"(?:those|these|they|that|it|this)(?: \w+)? (?:are|is|'s|'re|look|looks|sound|sounds) (?:so |"
    r"very |really )?(?:nice|great|cool|lovely|beautiful|awesome|popular)(?: \w+)?",
    r"(?:very |so |really )?(?:good|great|nice|excellent|wonderful|fantastic|awesome|cool|fun"
    r"|lovely|"
    r"interesting)(?: (?:choice|question|one|pick|to meet you|to know))?|sounds? (?:good|great|off|"
    r"fair|fun)|that sounds off|uh[- ]?oh|oops|whoops|wrong button|my bad|how fun|nice to meet you|"
    r"good to know|fair enough|those darn \w+|(?:that|it|this) (?:works|stinks|helps)(?: too| as"
    r" well)?|"
    r"(?:that'?s|that is) (?:an? )?(?:very |really )?(?:interesting|great|good) (?:questions?"
    r"|issue)|"
    r"good enough|"
    r"(?:it )?seems (?:like )?(?:our|the) (?:website|site|system|server) is having (?:some )?"
    r"(?:technical )?(?:difficulties|issues|problems|trouble)|(?:it'?s|it is|these are) "
    r"(?:such )?(?:a )?(?:tough|hard|difficult|crazy|strange|trying) times?(?: right now)?|"
    r"sorry (?:that )?i (?:couldn'?t|could not|can'?t|cannot) (?:be of (?:more |any )?(?:help|"
    r"assistance)|help (?:more|further))|(?:\w+ )?\w+ (?:is|has been) a long time|"
    r"(?:very )?understandable|sounds awesome|everything checks out|happy birthday|that definitely "
    r"helps|(?:that|it) happens(?: sometimes| a lot| to (?:the best of )?us(?: all)?)?|here(?:'s|"
    r" is) "
    r"what (?:i|we) can do|in the meantime|meanwhile|though|no worries(?: at all)?|(?:my"
    r" )?apologies",
    r"we (?:really |truly |do |greatly )?(?:appreciate|value) (?:your business|you|your patience"
    r"|your "
    r"loyalty|our (?:customers|members))(?: (?:as a|being a) (?:customer|member))?",
    r"(?:my|our|the) system is (?:a (?:little|bit) |very |really )?(?:slow|running slow|down"
    r"|lagging"
    r"|laggy)(?: (?:today|right now|now|at the moment))?",
    r"i(?:'ve| have)? (?:made|taken|added) a note(?: (?:of|on) (?:that|this|it|your account))?",
    r"(?:the|our|my) system (?:is|has been|was) (?:giving me|having) (?:some )?(?:issues|trouble|"
    r"problems|difficulties)",
    # empathy anchored on the emotion word; the rest of the piece restates the feeling
    r"i (?:know|understand|can imagine|can see)(?: how)? (?:it|that|this) (?:can|could|must|would|"
    r"might)? ?(?:be|is|feels?) (?:so |very |really )?(?:disappointing|frustrating|annoying|"
    r"inconvenient|stressful|upsetting|confusing)(?: [^.!?]*)?",
    r"(?:i'?m|i am) (?:so |very |really )?glad to hear(?: (?:that|you|it|this)[^.!?]*)?",
    r"(?:i'?m|i am) (?:so |very |really )?glad (?:that )?you(?:'re| are) (?:happy|enjoying"
    r"|satisfied|"
    r"pleased)\b[^.!?]*",
    r"(?:your business|you) (?:is|are) (?:very much |greatly |really )?appreciated",
    r"(?:the system|it) (?:has )?(?:verified|validated|confirmed) (?:your|the) \w+",
    r"(?:that|this|it) (?:doesn'?t|does not) sound (?:right|good)|that'?s not right|(?:that'?s|that"
    r" is"
    r"|it'?s|it is) (?:not a|no) (?:problem|issue|bother)",
    r"(?:ok(?:ay)? )?all in order|(?:i |the system )?found (?:you|your account|it)",
    r"(?:the|our|my) (?:\w+ )?(?:team|department|dept|manager|supervisor) (?:has|have) been"
    r" (?:notified"
    r"|informed|alerted|contacted)(?: (?:now|already))?",
    r"that makes (?:sense|total sense|perfect sense)|(?:now )?(?:that'?s|that is) out of the way|"
    r"you(?:'re| are) ahead of the (?:ballgame|game)|(?:that'?s|that is) all(?: i need)?(?: for"
    r" now)?|"
    r"(?:any )?(?:one|two|three|\d) of (?:those|these|them) (?:should|would|will) do|"
    r"that would be (?:a )?(?:great|nice|lovely|perfect|"
    r"wonderful) \w+",
    r"i (?:can )?(?:understand|imagine) how (?:frustrating|annoying|inconvenient|stressful"
    r"|upsetting) "
    r"(?:this|that|it) (?:can be|is|must be|would be)",
    r"(?:any )?(?:one|two|three|four|\d) (?:out )?of (?:those|these|the) (?:\w+ )?(?:options |items"
    r" |"
    r"things )?(?:would be|is|are|will be|should be) (?:fine|enough|ok(?:ay)?|sufficient|good)",
    r"i (?:know|understand|can imagine|can see) (?:how )?(?:that|this|it) (?:can|could|must|would)?"
    r" ?(?:be|is) (?:so |very |really )?(?:frustrating|annoying|inconvenient|stressful)",
    r"i (?:completely |totally )?understand (?:your|the) (?:frustration|concern|situation)",
    r"(?:i'?m|i am) (?:so |very |really )?sorry (?:that )?(?:this|that) (?:is happening|happened"
    r"|has happened)",
    r"(?:thank you,? )?(?:your )?(?:identity|account|information|purchase|order) (?:has been|is"
    r"|was) "
    r"(?:now )?"
    r"(?:verified|confirmed|validated)",
    r"i(?:'ve| have) (?:verified|confirmed) your (?:identity|account|information)",
    r"(?:i(?:'ve| have)|i was able to) (?:that|it|your account|the account|your order|everything)"
    r" (?:pulled up|up now|found)",
    r"i was able to (?:pull up|pul up|find|locate|verify|validate|access) (?:your|the|that) "
    r"(?:account|order|information|purchase|id|identity)",
    r"(?:you'?re|you are) (?:all |now |fully )?(?:verified|set|good to go)",
    r"everything (?:is |seems |looks )?(?:in order|good|fine|correct)(?: there| here| now)?",
    r"(?:i(?:'m| am) )?(?:just |now |still )?(?:pulling|checking|looking|searching|bringing|"
    r"verifying|accessing|reviewing|entering|putting)(?: (?:up|in|into|at|for))?(?: (?:your|the"
    r"|that"
    r"|this|it|them|those)(?: \w+){0,2})?",
    r"i (?:can )?see (?:it|that|them|your (?:account|order|information|details|email|username)"
    r"(?: details| information| info)?"
    r"|you have (?:a|an|your) \w+)",
    r"i(?:'ve| have) (?:your|the|that|it|everything)(?: \w+){0,3} (?:pulled up|on file|saved on "
    r"file|verified|in the system|up)",
)
"""Filler phrases. Inside a hold reply a piece is filler only when it is one of these as a WHOLE
piece (after interjections), optionally followed by up to :data:`MAX_TAILS` :data:`SHORT_TAILS`
entries and a form of address (:data:`ADDRESS`)."""
SHORT_TAILS: Final[tuple[str, ...]] = (
    r"(?:to )?(?:help|assist)(?: you)?(?: with (?:that|this|it|your request))?",
    r"with(?: (?:that|this|it))?",
    r"(?:about|for) (?:that|this)",
    r"to hear(?: about)?(?: (?:that|this))?",
    r"(?:that )?you(?:'re| are) having (?:this|that|an?|the|these|those) "
    r"(?:issue|issues|problem|problems|trouble|difficulty|difficulties)",
    r"for (?:the|any|that|this|all the) (?:technical )?(?:trouble|wait|inconvenience|delay"
    r"|confusion|"
    r"error|mistake|issue|issues|problem|problems|difficulties|diificulties)",
    r"at all",
    r"for (?:the|your|that) (?:information|info|patience|help|time|business|understanding|details)",
    r"for (?:waiting|holding|contacting us|reaching out|verifying(?: (?:that|this|your"
    r" identity))?)",
    r"(?:so|very) much",
    r"for you|you",
    r"today|again|now|here|then|as well|too|right away|first|real quick",
)
"""Fixed words allowed after a filler or small-talk phrase for the piece to stay non-content:
"I'm sorry to hear about that", "Let me help you with that", "Thank you so much for waiting"."""
MAX_TAILS: Final = 3
_NAME: Final = r"(?-i:[A-Z][a-z]+(?:[-'][A-Za-z]+)?)"
ADDRESS: Final = (
    r"(?:sir|ma'?am|madam|(?:mr|mrs|ms|miss|mx|dr)\.?\s*" + _NAME
    + r"(?:\s+" + _NAME + r")?|" + _NAME + r"(?:\s+" + _NAME + r"){0,2})"
)  # fmt: skip
"""A form of address: ``sir``, ``ma'am``, ``Mr. X`` or 1 to 3 capitalised name tokens (case
sensitive, so "you can renew" is not a name)."""
_TAIL: Final = r"(?:\s+(?:" + "|".join(SHORT_TAILS) + r")){0," + str(MAX_TAILS) + r"}"
_ADDR_TAIL: Final = r"(?:\W+" + ADDRESS + r")?"


def _whole(phrases: tuple[str, ...]) -> re.Pattern[str]:
    return re.compile(
        r"^\W*" + _INTERJECTION + r"(?:" + "|".join(phrases) + r")" + _TAIL + _ADDR_TAIL + r"\W*$",
        re.IGNORECASE,
    )


_FILLER_PIECE: Final = _whole(FILLER_PHRASES)
_SMALL_TALK_PIECE: Final = _whole(SMALL_TALK_PHRASES)
_INTERJECTIONS: Final = (
    r"ok(?:ay)?|sure|great|perfect|alright|all right|oh|well|yes|no|so|and|please|there|again"
)
_INTERJECTION_ONLY: Final = re.compile(
    r"^\W*" + _INTERJECTION + r"(?:" + _INTERJECTIONS + r")?\W*$", re.IGNORECASE
)
_ADDRESS_PIECE: Final = re.compile(
    r"^\W*" + _INTERJECTION + ADDRESS + r"\W*$", re.IGNORECASE
)  # "Chloe." / "sir." / "Okay Mr. Williams,"
_GREETING_ONE_WORD: Final = re.compile(
    r"^\W*"
    + _INTERJECTION
    + r"(?:thanks?|thank you(?: (?:so|very) much)?|hi|hello|hey|"
    + _INTERJECTIONS
    + r")\W+(?!(?:unfortunately|however|but|not|yes|no|you|it|we)\b)[a-z][a-z'-]*"
    r"\W*$",
    re.IGNORECASE,
)  # a lowercase name: "thanks alessandro", "ok chloe"
_SENTENCE_SPLIT: Final = re.compile(r"(?<=[.!?;,])\s*|\n+")
_DIGIT: Final = re.compile(r"\d")

CAVEAT_PATTERNS: Final[tuple[str, ...]] = (
    r"\bonly if\b",
    r"\bunless\b",
    r"\bif (?:you|your)\b",
    r"\bas long as\b",
    r"\bprovided (?:that|you)\b",
    r"\bhowever\b",
    r"\bbut\b",
    r"\bexcept\b",
    r"\byou (?:may|might|will) (?:also )?need\b",
    r"\bdepend(?:s|ing)? on\b",
    r"\b(?:please )?note that\b",
    r"\bkeep in mind\b",
    r"\bmake sure\b",
    r"\bmust\b",
    r"\bno later than\b",
    r"\bwithin (?:\d+|[a-z]+(?:[- ][a-z]+)?) (?:business |calendar )?(?:day|week|month|year)s?\b",
)
"""Caveat / condition markers (case-insensitive) for advisory items and caveat retention."""
_CAVEAT_RE: Final = re.compile("|".join(CAVEAT_PATTERNS), re.IGNORECASE)


_HSPACE: Final = re.compile(r"[^\S\n]+")
_TITLE_DOT: Final = re.compile(r"\b(mr|mrs|ms|mx|dr|dept|approx|etc)\.\s*", re.IGNORECASE)
_TYPOS: Final = (
    (re.compile(r"\bi[;]?m\b", re.IGNORECASE), "I'm"),  # "Im", "I;m"
    (re.compile(r"\bi;ll\b", re.IGNORECASE), "I'll"),
    (re.compile(r"(?<=[a-z])I (?=(?:will|am|can|have|'ll|'m)\b)"), " I "),  # "necessaryI will"
    (re.compile(r"\bthank's\b", re.IGNORECASE), "thanks"),
    (re.compile(r"\bno, problem\b", re.IGNORECASE), "no problem"),
    (re.compile(r"\bIll\b"), "I'll"),
    (re.compile(r"\bcna\b", re.IGNORECASE), "can"),
    (re.compile(r"\bonce moment\b", re.IGNORECASE), "one moment"),
    (re.compile(r"\ble me\b|\blet my\b(?= (?:try|check|see|look|find))", re.IGNORECASE), "let me"),
)


def _norm(text: str) -> str:
    """``\u2019`` read as ``'``, runs of spaces / tabs collapsed, and the dot after a title dropped
    ("Mr. Williams" stays one piece)."""
    t = _HSPACE.sub(" ", text.replace("\u2019", "'"))
    for typo, fixed in _TYPOS:
        t = typo.sub(fixed, t)
    return _TITLE_DOT.sub(r"\1 ", t)


def _pieces(text: str) -> list[str]:
    return [p.strip() for p in _SENTENCE_SPLIT.split(text) if p.strip()]


_SENTENCE_END: Final = re.compile(r"(?<=[.!?])\s+|\n+")
ASK_PATTERNS: Final[tuple[str, ...]] = (
    # modal asks only with a request verb ("Can you bring your ID?" is an instruction, content)
    r"(?:may|can|could) (?:i|we) (?:(?:please|also|just|quickly|first) )*(?:have|get|grab|ask"
    r"|confirm|verify|know|see|take|start with)\b",
    r"(?:can|could|would|will) you (?:(?:please|also|just|kindly|first|quickly) )*(?:tell|give"
    r"|provide"
    r"|share|confirm|verify|send|read|spell|repeat|let me know|clarify|describe|explain|rephrase"
    r"|walk me through|try "
    r"(?:to )?(?:explain|rephrase|clarify|describe)|try explaining)\b",
    r"(?:can|could|would) you (?:please )?double[- ]check\b",
    r"do you (?:want|wish) to (?:know|make sure|check|confirm|find out)\b",
    r"would you (?:like|prefer|want) (?:me )?to (?:escalate|wait|hold|speak|talk|be transferred|be "
    r"contacted|check|look|find out|see|pull|search)\b",
    r"what seems to be (?:the|your) (?:problem|issue|trouble)\b",
    r"would you (?:mind|be able to) (?:please )?(?:tell|give|provide|share|confirm|verify|send"
    r"|telling|giving|providing|sharing|confirming|verifying|sending)\b",
    r"(?:what|which)(?:'s| is| was| are| were) (?:your|the)\b",
    r"which (?:one|order|item|account|product|email|address|card|plan|membership)\b",
    r"which (?:\w+ ){1,2}(?:were|are|did|do|would|is|was) you\b",
    r"do you (?:have|still have|remember|know|mind|happen to)\b",
    r"(?:are|were) you (?:still |currently |now )?(?:just )?(?:there|able|sure|certain|positive"
    r"|\w+ing)\b",
    r"did you (?:get|receive|see|place|order|make|use|have|want|mean|buy|purchase|pay|say)\b",
    r"have you (?:received|placed|got|gotten|used|ordered|purchased|bought|paid)\b",
    r"(?:when|where|how) (?:did|do|were|was|are|is|would) you\b",
    r"how (?:much|many|long) (?:was|is|did|were|are|do|have|has)\b",
    r"what (?:\w+ )?(?:are|were|did|do|would|have|was) you\b",
    r"(?:is|was|are|were) (?:that|this|it|they) (?:still )?(?:correct|right|ok(?:ay)?|valid|active|"
    r"working|the case|the one|the same)\b",
    r"(?:how|what) (?:can|may) i\b",
    r"anything else\b",
    r"(?:was|is|were|are) there (?:any|a|an|anything)\b",
    r"who (?:am i|do i have the pleasure of) (?:speaking|chatting|talking)\b",
    r"(?:is|was) (?:that|this|it) (?:your|all|everything|the only)\b",
    r"how is (?:it|that|your \w+(?: \w+)?) (?:spelled|spelt)\b",
)
ECHO_PATTERNS: Final[tuple[str, ...]] = (
    r"(?:so |ok(?:ay)? )?(?:just )?to (?:clarify|confirm|verify|make sure|be sure|double[- ]check)"
    r"\b",
    r"(?:so |ok(?:ay)? )?(?:you|your \w+) (?:just )?(?:want|wanted|would like|are (?:asking|trying|"
    r"looking|wanting|referring|calling)|were (?:asking|trying|told|charged)|said|mean|meant|"
    r"received|ordered|got|returned|bought|purchased)\b",
    r"(?:a friend|someone|they) told you\b",
    r"(?:so )?(?:it )?(?:seems|sounds|looks) like you\b|(?:so )?it seems\b",
    r"(?:so )?you(?:'re| are) (?:saying|telling me)\b",
)
"""Echo questions that confirm the customer's own request ("You want to change your payment
method, right?", "Just to clarify, ...?"): asks even with a tag. The verbs are the customer's
(want, said, ordered, ...), never an assertion like "you need" or "you qualify"."""
REQUEST_PATTERNS: Final[tuple[str, ...]] = (
    r"(?:(?:first|to start|now|also|so|and|then|but|great|ok(?:ay)?|to do (?:that|this)|before "
    r"(?:that|i can \w+(?: \w+)?)),? )*",
    r"(?:i(?:'ll| will| would|'d)? (?:also |just |first |still |then )?(?:need|require|have to get)"
    r"(?: to (?:get|have|ask (?:for)?|collect|gather|take))? (?:your|you to|some|a few|more|another"
    r"|the following|\d|two|three|a couple|that|this|it|the)"
    r"|i(?:'m| am) going to need"
    r"|(?:all )?i need (?:is|are|from you is) "
    r"|(?:please )?(?:send|provide|give|tell|share|confirm|verify|enter) (?:me |us )?(?:with )?"
    r"(?:your|the following|a few|some|that|those|them|the \w+ (?:id|number|name|address|code))"
    r"|(?:please )?let me know (?:your|the|these|those|what|which)"
    r"|(?:may|can|could) (?:i|we) (?:please |also |just )?(?:have|get|grab|ask|confirm|verify|know"
    r"|see|take|start with)|(?:can|could|would|will) you (?:please |also |just |kindly )?(?:tell"
    r"|give"
    r"|provide|share|confirm|verify|send|let me know)|what(?:'s| is| was) your"
    r"|if you (?:could |can |would |will )?(?:please )?(?:provide|give|send|tell|share|confirm"
    r"|verify)"
    r"|i (?:may |might )?need (?:another|some more|more|a few more|some) (?:piece|pieces|bit|bits|"
    r"information|info|details)"
    r"|(?:may|can|could) i (?:just )?(?:gather|collect|get|ask for) (?:some|a few)"
    r"|so (?:that )?i can (?:pull|look|check|access|find|bring|take a look|verify|locate))\b",
)
"""A request for details written as a statement ("I'll need your full name, account ID and order
ID.", "Please send me your order ID"): the piece and the list items after it
(:data:`DATA_ITEM`) are dropped like an ask-question. ``(prefix)(request)``."""
DATA_NOUNS: Final = (
    r"name|names|id|ids|email|e-mail|email address|address|username|user name|phone(?: number)?|"
    r"number|telephone(?: number)?|zip(?: ?code)?|security pin|account ids?|order ids?|"
    r"zip ?code|zip|code|pin|order(?: id| number)?|account(?: id| number)?|password|membership"
    r"(?: level)?|level|amount|date|security question|answer|details|information|info"
)

"""A question that ASKS the customer for something (their name, account, details, a
confirmation of their own situation) starts with one of these (after interjections). Only such a
question is skipped as non-content."""
_LEAD_WORDS: Final = (
    r"first(?: of all)?|to start|to begin|to (?:do )?(?:that|this)|now|also|and|so|but|then|"
    r"lastly|finally|again|at this point|in that case|for now|for the time being|in the meantime|"
    r"thank you|thanks|oh,? i see|i see|for verification(?: purposes)?|to verify|for that|if not|"
    r"how about this|to help me \w+(?: your \w+)?|either way|in any case|along with that|while "
    r"you(?:'re| are) waiting"
)
_ASK_LEAD: Final = r"(?:(?:" + _LEAD_WORDS + r"),? )*"
_ASK_RE: Final = re.compile(
    r"^\W*" + _INTERJECTION + _ASK_LEAD + r"(?:" + "|".join(ASK_PATTERNS) + r")", re.IGNORECASE
)
_ECHO_RE: Final = re.compile(
    r"^\W*" + _INTERJECTION + r"(?:" + "|".join(ECHO_PATTERNS) + r")", re.IGNORECASE
)
_REQUEST_RE: Final = re.compile(
    r"^\W*" + _INTERJECTION + REQUEST_PATTERNS[0] + REQUEST_PATTERNS[1], re.IGNORECASE
)
_REQUEST_LEAD_IN: Final = re.compile(
    r"^\W*"
    + _INTERJECTION
    + r"(?:but |and |so |also )?(?:just )?(?:first|to start(?: with)?|to (?:do )?(?:that|this)|"
    r"to finish (?:things |this )?(?:off|up)|for verification(?: purposes)?|to \w+ (?:that|this|"
    r"it|your \w+(?: \w+)?)|before we (?:start|begin|proceed|continue|go any further)|before "
    r"(?:that|i can \w+(?: \w+){0,3})|in order (?:for me )?to \w+(?: \w+){0,4})\W*$",
    re.IGNORECASE,
)  # "But before I can access that," + a request piece
_DATA_ITEM: Final = re.compile(
    r"^\W*(?:and |or |& |as well as )?(?:your |the |a |an |their )?(?:full |previous |current "
    r"|security |customer |e-?mail |first |last |new |old )?(?:"
    + DATA_NOUNS
    + r")(?:(?:\s*(?:,|and/or|and or|and|or|&|/|the|your|full))*\s*(?:"
    + DATA_NOUNS
    + r"))*"
    r"(?: (?:please|as well|too|on (?:the|your) account|of (?:the|your) (?:account|order)))*"
    r"(?:\s*-?\s*(?:\d+|one|two|three|any) (?:out )?of (?:those|these|them|the following))?\W*$",
    re.IGNORECASE,
)
REMEDY_VERBS: Final = (
    r"generat\w*|offer\w*|give|gave|giving|credit\w*|refund\w*|reimburs\w*|issu\w*|waiv\w*|"
    r"remov\w*|chang\w*|delay\w*|extend\w*|cancel\w*|upgrad\w*|downgrad\w*|replac\w*|send\w*|"
    r"sent|add(?:s|ed|ing)?|reset\w*|appl(?:y|ies|ied|ying)|updat\w*|process\w*|ship\w*|deliver\w*|"
    r"reissu\w*|revers\w*|adjust\w*|creat\w*|fix\w*|exchang\w*|reduc\w*|lower\w*|match\w*|"
    r"honou?r\w*|approv\w*|activat\w*|reactivat\w*|unlock\w*|restor\w*|schedul\w*|rush\w*|"
    r"expedit\w*|discount\w*|renew\w*|regist\w*|enrol\w*|submit\w*|put(?:ting)?|plac(?:e|ed|ing)"
    r"|back ?order\w*|restock\w*|(?:make|made|making) (?:a |the |that |this |an |some )?(?:purchase"
    r"|"
    r"change|update|adjustment|exception|payment|refund|correction)\w*|(?:make|made) (?:that|it"
    r"|this) "
    r"happen|go ahead and (?!check|look|pull|see|verify|find)"
)
_AUX: Final = (
    r"can|could|will|would|am|are|be|able|to|happy|glad|more|than|go|ahead|and|also|just|now|"
    r"definitely|certainly|going|have|has|already|then|should|may|might|try|gladly|happily|need|"
    r"still|absolutely|actually|instead|manually|is|was|do|did|gonna|can't|cannot|can not|won't|"
    r"will not|not|unable|don't|do not|didn't|did not|afraid|that|really|probably"
)
"""Agent remedy / action verbs: "I can generate a new one", "I'd be happy to waive the fee"."""
ASSERTION_PATTERNS: Final[tuple[str, ...]] = (
    # the customer's situation, rights or next steps
    r"\byou(?:'ll|'re|'ve|'d)?\s+(?:also |still |only |just |already |usually |then |now )?"
    r"(?:can|could|should|will|would|may|might|must|need|needs|have to|has to|don't|do not|won't|"
    r"will not|can't|cannot|aren't|are not|didn't|did not|qualify|qualified|are|were|get|receive|"
    r"owe|had|have been|be|been|was|go|pay|paid|shouldn't|should not|wouldn't|able|eligible|"
    r"entitled|allowed|required)\b",
    # a third-person statement ("the code has expired", "promo codes are only valid ...")
    r"\b(?:it|that|this|there|they|which|these|those|our \w+|the \w+|your \w+|its|[a-z]+s)"
    r"(?:'s| (?:is|are|was|were|will|would|should|shouldn't|can|cannot|can't|could|must|may|might|"
    r"has|have|had|does|doesn't|do|don't|did|didn't|won't|isn't|aren't|wasn't|weren't|usually|"
    r"only|also|still|never|always|typically|normally|generally))\b(?! (?:you|i|we)\b)",
    r"\b(?:looks?|seems?|appears?) (?:like|to be|to have|as though|as if)\b|\b(?:seems?|appears?) "
    r"that\b",
    r"\bit (?:looks|seems|appears)\b",
    r"\bwe (?:have|offer|recommend|suggest|carry|sell|don't|do not|can't|cannot|only|usually|"
    r"currently|accept|ship|provide|require|charge|allow)\b",
    r"\bi (?:would |'d )?(?:suggest|recommend|advise)\b",
    r"\b(?:our|the) (?:system|records?|policy|website|site|store|account|order) (?:shows?|says|"
    r"states|indicates|lists|reads)\b",
    # the agent's remedy or action on the case
    r"\b(?:i|we)(?:'ll|'d|'m|'ve|'re)?(?:\s+(?:" + _AUX + r"))*\s+(?:" + REMEDY_VERBS + r")\b",
    r"\bhelp you (?!with\b|out\b|today\b|find out\b|figure\b|look\b|check\b|troubleshoot\b|(?:fix"
    r"|resolve|"
    r"solve|sort) (?:this|that|it)\b)\w+",
    r"\b(?:unfortunately|however|actually|indeed|usually|typically|normally|generally|currently)\b",
    r"\b(?:a (?:few|couple(?: of)?)|several|one|two|three|four|five|ten) (?:more )?(?:business )?"
    r"(?:days|weeks|months|years|hours)\b",
)
"""Assertion signals. Inside a hold reply a piece that is not a hold, ask, request, filler,
small talk or form of address is content when it matches one of these (or carries a caveat,
digit or URL): statements about the customer ("you can renew online", "you'll receive an
email", "you don't qualify"), third-person statements ("that should still work", "the code has
expired"), "looks like ...", an agent remedy ("I can generate a new one", "I'll waive the fee"),
"unfortunately", "however" and time spans ("a few more days"). Agent process talk ("I will try
that", "I'll write up a report", "let's see what we can do") is not content."""
_ASSERTION_RE: Final = re.compile("|".join(ASSERTION_PATTERNS), re.IGNORECASE)
QUESTION_CONTENT_PATTERNS: Final[tuple[str, ...]] = (
    # an instruction or offer phrased as a question (asks for details were dropped before):
    # "Can you bring your ID to the office?", "Would you like me to issue a refund?"
    r"\b(?:can|could|would|will) you (?:(?:please|also|just|first|kindly) )*(?!tell|give|provide|"
    r"share|confirm|verify|send me|let me know|repeat|spell|read|hold\b)\w+",
    r"\bwould you (?:like|prefer|mind|want)\b",
    r"\b(?:have|did) you (?:already |ever )?(?:tried|try|checked|check|cleared|clear|restarted|"
    r"restart|refreshed|refresh|logged|log|updated|update|reset|contacted|contact|called|call"
    r"|visited"
    r"|visit)\b",
    r"\bwhat happens (?:if|when) you\b",
)
"""Question-only content signals (see :func:`_is_content`)."""
_QUESTION_ASSERTION_RE: Final = re.compile(
    "|".join(
        [
            # in a question only advice / eligibility about the customer counts ("You qualify,
            # right?", "You can renew online, correct?"), not their own situation echoed back
            r"\byou(?:'ll|'d)?\s+(?:also |still |only |just |then )?(?:can|could|should|will|may"
            r"|might|"
            r"must|have to|has to|don't need|do not need|won't|will not|can't|cannot|qualify|"
            r"qualified|are (?:eligible|entitled|allowed|required|able)|owe)\b"
        ]
        + [p for p in ASSERTION_PATTERNS[1:] if "few|couple" not in p]
        + list(QUESTION_CONTENT_PATTERNS)
    ),
    re.IGNORECASE,
)
_EMBEDDED_CLAUSE: Final = re.compile(
    r"\b(?:when|whether|if|why|how|what|where|which)\b.*$", re.IGNORECASE
)  # "... and you just want to know when it will arrive?"
NON_ASSERTION_PATTERNS: Final[tuple[str, ...]] = (
    # what an escalated team will do next ("I'll notify the team. They will get in touch.")
    r"(?:and |so (?:that )?|hopefully )*(?:they|the team|someone|a manager)(?:'ll| will| can| "
    r"should| would)? (?:be able to |definitely |hopefully )?(?:get in touch|contact you|call you|"
    r"reach out|give you a call|be in touch|help(?: you)?(?: resolve (?:this|it))?|look into|"
    r"resolve|address|handle|do a better job|get right on it|keep|restock|be aware|are aware|get "
    r"back|decide)\b",
    r"hopefully\b",
    r"so (?:that )?they\b|that way they\b|the report will\b|(?:and |to )?let them know\b",
    r"they(?:'re| are) (?:a |very |really |always )?(?:great|good|wonderful|responsive|helpful"
    r"|quick|"
    r"fast)\b",
    r"(?:i )?hope (?:you(?:'re| are) having|you have|your day|everything is)\b",
    # sorry + the customer's problem restated; an eligibility / refusal claim still counts
    r"(?:oh,? )?(?:(?:i'?m|i am) )?(?:so |very |really |truly )?sorry,? (?:to (?:hear|see|learn)"
    r"(?: (?:that|about))?|that|you|your|for|if|about)\b(?!.*\b(?:qualify|eligible|entitled|allowed"
    r"|can't|cannot"
    r"|won't|will not|not able|unable|don't|do not|doesn't|does not|isn't|is not|aren't|are not|"
    r"need|must|have to|has to)\b)",
    # the customer's own words echoed back
    r"(?:so )?you (?:said|mentioned|stated|told me|indicated|didn'?t know|did not know)\b",
    r"(?:so )?you(?:'re| are) having (?:some )?(?:issues|trouble|problems|difficulty"
    r"|difficulties)\b",
    r"(?:so )?(?:it )?(?:sounds|seems|looks) like you(?:'re| are|'d| would)? ?(?:receiving|getting|"
    r"having|seeing|trying|looking|asking|wanting|calling|want|like|need)\b",
    r"(?:so )?you(?:'d| would) like (?:to know|to find out|to check|me to)\b|(?:so )?you"
    r" want(?:ed)? "
    r"to (?:know|find out|check)\b",
)
"""A piece starting (after interjections) with one of these asserts nothing new, unless it has
a caveat, digit or URL (counted separately)."""
_THANKS_FOR: Final = re.compile(
    r"^\W*"
    + _INTERJECTION
    + r"(?:thanks?|thank you)(?: (?:so|very) much)?,? (?:again )?for (?:\S+\s*){1,8}$",
    re.IGNORECASE,
)  # "Thank you for being such a loyal customer!" (no assertion signal)
AGENT_TALK: Final = (
    r"(?:i|i'm|i am|i'll|i will|i've|i have|i'd|i would|i can|i could|i need|i just|i think|i "
    r"believe|let me|let's|lets|let us|we'll|we will|we can|we could|we're going to|we are going to"
    r"|"
    r"if i (?:could|may|can)|(?:just )?(?:checking|looking|pulling|searching|working|verifying|"
    r"trying)|what i think)"
)
"""A piece that starts with the agent as subject ("I'll write up a report", "Let's see what we can
do") is the agent's own process and not content, unless it carries an assertion signal (a remedy
or refusal: "I can't waive the fee", "I'll generate a new one"). Any other unmatched piece
(third-person statements, imperatives, fragments) is content: fail closed."""
_AGENT_TALK_RE: Final = re.compile(
    r"^\W*" + _INTERJECTION + r"(?:" + ADDRESS + r"\W+)?" + _ASK_LEAD + AGENT_TALK + r"\b",
    re.IGNORECASE,
)
_NON_ASSERTION_RE: Final = re.compile(
    r"^\W*" + _INTERJECTION + r"(?:" + "|".join(NON_ASSERTION_PATTERNS) + r")", re.IGNORECASE
)
_TIME_DIGITS: Final = re.compile(
    r"\b\d+ ?(?:sec|second|min|minute)s?\b|\b\d+ (?:(?:out )?of (?:those|these|them|the \w+)|items"
    r"|things|pieces)\b",
    re.IGNORECASE,
)
CAVEAT_EXEMPT_PATTERNS: Final[tuple[str, ...]] = (
    # requests for the customer's details
    r"if you (?:could |can |would |will )?(?:please |kindly )?(?:provide|give|send|tell|share|"
    r"confirm|verify|let me know|leave)\b[^,.!?;]*",
    # offers and courtesy conditions
    r"if you(?:'d| would)? (?:like|want|wish|prefer)\b[^,.!?;]*",
    r"if you (?:don'?t|do not) mind\b",
    r"if (?:that'?s|that is|this is) the case\b",
    r"if you have any (?:other |more |further )?questions\b",
    r"if you(?:'re| are) having (?:any )?(?:problems|trouble|issues|difficulty|difficulties)\b"
    r"[^,.!?;]*",
    r"(?:want|like|wanted) to make sure\b",
    r"make sure (?:that )?(?:they|the (?:\w+ )?(?:team|department))\b",
    # "but" before a hold or reassurance
    r"but (?:don'?t worry|please wait|i(?:'m| am) working on it|(?:i'?ll|i will|let me) (?:try|do "
    r"my best|see|check|look|make (?:a )?note)|i can (?:help|assist|ask|have|get)|(?:first"
    r" )?i(?:'ll| "
    r"will)? (?:need|have) to (?:verify|confirm|check|get|gather|ask)|(?:first )?i(?:'ll| will|'m "
    r"going to| am going to)? need)\b",
)
"""Caveat markers that condition nothing about the answer; removed before the caveat test."""
_BARE_CONNECTIVE: Final = re.compile(r"^\W*(?:however|but|though)\W*$", re.IGNORECASE)
_CAVEAT_REQUEST: Final = re.compile(
    r"\b(?:(?:but|and|so) )?(?:" + "|".join(CAVEAT_EXEMPT_PATTERNS) + r")", re.IGNORECASE
)
_TAG_QUESTION_RE: Final = re.compile(
    r",\s*(?:right|ok(?:ay)?|correct|yes|no|isn't it|aren't you|don't you|didn't you|won't you)"
    r"\s*\?$",
    re.IGNORECASE,
)


def is_ask_question(sentence: str) -> bool:
    """``sentence`` is a question asking the customer for something (skipped as non-content).

    Tag questions ("You qualify, right?"), "did you know ..." and other statement-questions are
    content, so they are never skipped."""
    s = sentence.strip()
    if not s.endswith("?"):
        return False
    if _ECHO_RE.match(s):
        return True
    return not _TAG_QUESTION_RE.search(s) and bool(_ASK_RE.match(s))


def _split_pieces(text: str) -> tuple[list[str], list[str], list[str]]:
    """(content candidates, request pieces, lead-in and echo pieces) of the sentences, without
    asks. A question is checked as a whole and per clause: in "Let me look into that, can I have
    your name?" the ask clause is dropped and the pieces before it are kept. A request piece
    (:data:`REQUEST_PATTERNS`) is dropped with the data list items after it ("I'll need your
    name," "account ID," "and order ID.").

    Request statements and their list items carry no digit ("I need 2 of those"); lead-ins and
    echo questions carry neither digit nor caveat ("But before I can access that, I need your
    PIN", "You're saying it was 7 days ago, correct?"): they restate or ask for the customer's
    own details."""
    out: list[str] = []
    requests: list[str] = []
    exempt: list[str] = []
    for sent in (s.strip() for s in _SENTENCE_END.split(text)):
        pieces = [p for p in _pieces(sent) if not _LONE_LEAD.match(p)]
        if pieces and sent.endswith("?"):
            if _ECHO_RE.match(sent):
                exempt.extend(pieces)
                continue
            cut = next(
                (i for i in range(len(pieces)) if is_ask_question(" ".join(pieces[i:]))),
                len(pieces),
            )
            if cut < len(pieces):
                # a lead-in before the ask belongs to it ("To reset that, can you ...?")
                while cut and _REQUEST_LEAD_IN.match(pieces[cut - 1]):
                    exempt.append(pieces[cut - 1])
                    cut -= 1
                pieces = pieces[:cut]
            else:
                # the last clause of a non-ask question is content only through an assertion
                pieces[-1] = _QUESTION_MARK + pieces[-1]
        for i, p in enumerate(pieces):
            nxt = pieces[i + 1] if i + 1 < len(pieces) else ""
            if (
                nxt
                and _REQUEST_LEAD_IN.match(p)
                and (_REQUEST_RE.match(nxt) or _ABSTAIN_RE.search(nxt))
            ):
                exempt.append(p.lstrip(_QUESTION_MARK))
            elif _REQUEST_RE.match(p) or _DATA_ITEM.match(p):
                requests.append(p.lstrip(_QUESTION_MARK))
            else:
                out.append(p)
    return out, requests, exempt


_LONE_LEAD: Final = re.compile(
    r"^\W*" + _INTERJECTION + r"(?:" + _LEAD_WORDS + r")(?:\W+(?:" + _LEAD_WORDS + r"))*\W*$",
    re.IGNORECASE,
)  # "First of all," alone
_QUESTION_MARK: Final = "\x00"  # internal tag: this piece is the clause of a question


def has_caveat(text: str) -> bool:
    """``text`` contains a :data:`CAVEAT_PATTERNS` marker."""
    return bool(_CAVEAT_RE.search(_norm(text)))


def count_urls(text: str) -> int:
    """URLs in ``text`` (:func:`~cx_voice.common.schemas.urls_in`): one per whitespace-separated
    token with a :data:`URL_RE` match, so ``https://www.ssa.gov/x`` (three matches: scheme,
    ``www.``, domain) is one URL and ``ssa.gov or www.va.gov`` is two."""
    return len(urls_in(text))


def is_small_talk(text: str) -> bool:
    """Rule 4 of :func:`classify` on ``text`` (no digit or URL; every sentence small)."""
    t = text.replace("\u2019", "'").strip()
    if not t or _DIGIT.search(t) or URL_RE.search(t):
        return False
    if len(t.split()) > SMALL_TALK_MAX_WORDS:
        return False
    pieces = [p for p in _pieces(t) if not _INTERJECTION_ONLY.match(p)]  # "Ok," alone is fine
    return bool(pieces) and all(
        _SMALL_TALK_LINE.match(s) and len(s.split()) <= SMALL_TALK_SENTENCE_WORDS for s in pieces
    )


def _has_caveat_piece(piece: str) -> bool:
    """A caveat marker, not counting requests and offers ("if you could provide", "if you'd
    like")."""
    if _BARE_CONNECTIVE.match(piece):  # "However," alone: the condition, if any, follows
        return False
    return bool(_CAVEAT_RE.search(_CAVEAT_REQUEST.sub("", piece)))


def _is_content(piece: str) -> bool:
    """A piece that is not a hold, a whole small-talk or filler piece, or interjections only."""
    if _INTERJECTION_ONLY.match(piece) or _ABSTAIN_RE.search(piece):
        return False
    piece = _CAVEAT_REQUEST.sub("", piece)  # "if you'd like?" alone is an offer, not content
    if _INTERJECTION_ONLY.match(piece):
        return False
    if _has_caveat_piece(piece):
        return True
    if any(
        r.match(piece)
        for r in (_SMALL_TALK_PIECE, _FILLER_PIECE, _ADDRESS_PIECE, _GREETING_ONE_WORD)
    ):
        return False
    question = piece.startswith(_QUESTION_MARK)
    piece = piece.lstrip(_QUESTION_MARK)
    if _NON_ASSERTION_RE.match(piece):
        return False
    if question:
        if _QUESTION_ASSERTION_RE.search(_EMBEDDED_CLAUSE.sub("", piece)):
            return True
    elif _ASSERTION_RE.search(piece):
        return True
    # without an assertion signal: questions, thanks and the agent's own process are not
    # content; any other statement, imperative or fragment is (fail closed)
    return not (question or _THANKS_FOR.match(piece) or _AGENT_TALK_RE.match(piece))


_DOCS: Final = (
    r"(?:(?:the|our|your|any|these|those|this|related|support) )*(?:documentation|docs?|documents?|"
    r"articles?|pages?|materials?|guides?|information)(?: (?:that )?i (?:have|found|see|can see|"
    r"can check|was given))?(?: here)?"
)
_WORDS: Final = (
    r"(?: (?!(?:because|until|unless|since|after|before|if|when|or|then)\b)[\w'-]+){0,8}"
)
_NEG: Final = r"(?:doesn't|does not|don't|do not|didn't|did not)"
_OBJECT: Final = (
    r"(?:that|this|it|your|the|what|to|other|a|here|specifically|directly|level|of|detail|"
    r"question|topics?|you're|you are|asking|about|for sure)"
)
_HAVE: Final = r"what i (?:have|found|can see)(?: here)?"
_VERBS: Final = r"(?:cover|mention|say|answer|settle|match|apply|address|go into)"
NOT_COVERED_PATTERNS: Final[tuple[str, ...]] = (
    # the documents do not say it
    rf"(?:{_DOCS}|{_HAVE}) (?:directly )?{_NEG} (?:directly )?{_VERBS}(?: {_OBJECT})*",
    rf"(?:nothing (?:i have|in {_DOCS})|none of (?:them|{_DOCS})) (?:covers?|mentions?|says?|"
    rf"answers?|match(?:es)?|appl(?:y|ies))(?: {_OBJECT})*",
    rf"{_DOCS} (?:covers?|answers?) (?:other|a similar|a different)(?: {_OBJECT})*",
    rf"(?:{_DOCS}|{_HAVE}) (?:is|are) (?:close|(?:about|on|for) (?:something else|(?:a|an)"
    r"(?:other| different| similar) (?:topic|case|product)|other topics))",
    rf"{_DOCS} touch(?:es)? on the topic",
    rf"(?:it|that|this)(?: one)?(?: is|'s)(?: not|n't) (?:covered |documented |mentioned )?(?:in )?"
    rf"(?:{_DOCS}|{_HAVE}|the material i have|where i can see it)",
    r"(?:that|this|it)(?: is|'s) outside what i can confirm",
    r"(?:there's|there is) no documented answer(?: i can give you)?(?: here)?",
    r"i (?:don't|do not) want to guess(?: on (?:this|that|it))?|not one that covers this|"
    r"nothing that answers this(?: specifically)?",
    # the agent cannot find, confirm or answer it
    r"i (?:can't|cannot|couldn't|could not|don't|do not|didn't|am not able to|'m not able to) "
    r"(?:have|find|see|know|say|tell|answer|confirm|verify|give you (?:a|an) (?:\w+ )?answer)"
    + _WORDS,
    r"i(?:'m| am) not (?:sure|able to (?:find|confirm|answer|say)|finding (?:that|this|it))"
    + _WORDS,
    rf"i (?:looked|searched)(?: for (?:that|this|it))? in {_DOCS}",
)
"""A clause that says the shown documents do not answer the question, and nothing else."""
CAUTION_PATTERNS: Final[tuple[str, ...]] = (
    # not covered, but only next to a clause of NOT_COVERED_PATTERNS: alone, "it doesn't cover
    # that" and "that isn't covered" can be the answer
    rf"(?:it |they |that )?(?:directly )?{_NEG} (?:directly )?{_VERBS}(?: {_OBJECT})*",
    r"(?:it|that|this)(?: one)?(?: is|'s)(?: not|n't) (?:covered|documented|mentioned|there)",
    r"that needs a confirmed answer|not your question",
    r"i (?:found|can see|see|have) (?:some |general )*(?:related |general )?(?:pages|articles|"
    r"documents|information)",
    # why the agent does not guess
    r"i(?:'d| would) rather (?:not guess|say so(?: than guess)?)",
    r"i (?:don't|do not) want to (?:(?:give|send) you (?:a|the) wrong \w+|stretch (?:it|that|them)"
    r"(?: into an answer)?)",
    r"anything i said would be a guess",
    r"i (?:wouldn't|would not) rely on (?:them|it|that)(?: for (?:this|that|it))?",
)
"""A clause that is fine next to a not-covered one, and does not count as one."""
_TEAM: Final = r"(?:(?:the|our) )?support(?: team)?"
_TICKET: Final = r"(?:a|the) (?:support )?ticket(?: (?:to|with) (?:the|our) support team)?"
_ANSWER: Final = r"an? (?:(?:confirmed|precise|documented|firm|clear|proper) )?(?:one|answer)"
_CONFIRM: Final = (
    r"(?:confirm|answer|verify|check|help|look at)(?: (?:you|it|this|that|with|for|in|properly))*"
)
_WHY_TICKET: Final = (
    rf"(?: for (?:it|this|that)| in {_TICKET}| first| with {_TEAM}"
    r"| before you change anything| and include your question(?: as you wrote it(?: here)?)?"
    rf"| and say so| so (?:you get {_ANSWER}|(?:an engineer|someone|they|the team) can (?:"
    + _CONFIRM
    + r"|prioriti[sz]e it)))*"
)
SUPPORT_PATTERNS: Final[tuple[str, ...]] = (
    rf"{_TEAM} (?:can|could|will|would need to) {_CONFIRM}(?: if you open {_TICKET}| {_TICKET})?",
    r"(?:to be safe )?(?:if (?:you need " + _ANSWER + r"|it's blocking you) )?(?:please |you can |"
    rf"i'd |you could )?(?:open {_TICKET}|raise (?:it|this|that)|(?:check|confirm)(?: (?:it|this|"
    rf"that))? with {_TEAM}){_WHY_TICKET}",
    rf"{_TICKET} (?:is the (?:best way to get {_ANSWER}|right next step)|would get you {_ANSWER})",
    rf"opening {_TICKET} will get it to someone who can confirm(?: it)?",
    r"in a (?:support )?ticket include what you've tried so far(?: and the team can pick it up "
    r"from there)?",
    rf"if you open {_TICKET} add when you need the answer by",
    rf"it needs someone from {_TEAM}",
)
"""A whole sentence (without its commas) that only points the customer to the support team. A
promise about what support will do ("... can waive the fee") is content."""
_NOT_COVERED_RE: Final = re.compile(r"^(?:" + "|".join(NOT_COVERED_PATTERNS) + r")$", re.IGNORECASE)
_CAUTION_RE: Final = re.compile(r"^(?:" + "|".join(CAUTION_PATTERNS) + r")$", re.IGNORECASE)
_SUPPORT_RE: Final = re.compile(r"^(?:" + "|".join(SUPPORT_PATTERNS) + r")$", re.IGNORECASE)
_CLAUSE_SPLIT: Final = re.compile(r",?\s+(?:and|but|so)\s+|,\s+", re.IGNORECASE)


def says_not_covered(reply: str) -> bool:
    """The whole reply says the documents do not answer the question: every clause is that
    (:data:`NOT_COVERED_PATTERNS`), a caution, a pointer to the support team or a question to the
    customer, with no digit or URL. One other clause ("..., but you can renew online") and it is
    not (fail closed)."""
    text = _norm(reply)
    if _DIGIT.search(text) or URL_RE.search(text):
        return False
    found = False
    for sent in (s.strip() for s in _SENTENCE_END.split(text)):
        if not sent:
            continue
        if sent.endswith("?"):
            if not is_ask_question(sent) and _is_content(_QUESTION_MARK + sent):
                return False
            continue
        if _SUPPORT_RE.match(sent.replace(",", "").strip(" .!;")):
            continue
        for clause in (c.strip(" .!;") for c in _CLAUSE_SPLIT.split(sent)):
            if _NOT_COVERED_RE.match(clause):
                found = True
            elif clause and not (_CAUTION_RE.match(clause) or _SUPPORT_RE.match(clause)):
                return False
    return found


def classify(reply: str) -> Behavior:
    """``empty`` / ``hedged_answer`` / ``abstain`` / ``small_talk`` / ``answer`` (module rules)."""
    if not reply.strip():
        return "empty"
    if says_not_covered(reply):
        return "abstain"
    text = _norm(reply)
    if _ABSTAIN_RE.search(text):
        kept, requests, exempt = _split_pieces(text)
        content = (
            URL_RE.search(reply) is not None
            # a digit anywhere but in a request / echo piece or a hold time ("2 minutes")
            or any(
                _DIGIT.search(_TIME_DIGITS.sub("", p))
                for p in _pieces(text)
                if p not in requests and p not in exempt
            )
            # caveats count everywhere outside hold pieces, asks included ("if you could
            # provide ..." is a request, not a condition)
            or any(
                _has_caveat_piece(p) and not _ABSTAIN_RE.search(p)
                for p in _pieces(text)
                if p not in exempt
            )
            or any(_is_content(p) for p in kept)
        )
        return "hedged_answer" if content else "abstain"
    if is_small_talk(reply):
        return "small_talk"
    return "answer"


def domain_of(item: EvalItem) -> str:
    """Reporting domain of an item: the MultiDoc2Dial domain, else the source.

    ``EvalItem`` has no domain field. The retrieval query of a MultiDoc2Dial item ends with the
    product hint ``(product: <name>)`` (``cx_voice.data.retrieve.build_query``), mapped back with
    ``PRODUCT_NAMES``. A MultiDoc2Dial item without one (``small_talk`` has no retrieval) is
    :data:`UNKNOWN_DOMAIN`.
    """
    if item.source != MD2D:
        return str(item.source)
    if item.retrieval is not None:
        m = _HINT_RE.search(item.retrieval.query)
        if m and m.group(1).strip() in _DOMAIN_OF_PRODUCT:
            return _DOMAIN_OF_PRODUCT[m.group(1).strip()]
    return UNKNOWN_DOMAIN


# --- per item --------------------------------------------------------------------------------


@dataclass(frozen=True)
class ItemCheck:
    """L1 result of one (item, reply). Holds no reply text, only ids, counts and classes."""

    id: str
    domain: str
    expected: ExpectedBehavior
    predicted: Behavior
    n_chunks: int
    url_count: int
    """Raw URLs in the reply (:func:`count_urls`): the ``raw_url`` hard limit."""
    link_problems: tuple[LinkProblem, ...]
    """The :data:`HARD_LINK_PROBLEMS` the raw reply breaks (checked with ``links_allowed=True``);
    non-empty means ``bad_link``."""
    too_many_links: bool
    """More than :data:`~cx_voice.common.schemas.MAX_LINKS` placeholders (soft)."""
    links_not_allowed: bool
    """A placeholder on an ``abstain`` / ``small_talk`` item (information, not a limit)."""
    link_count: int
    """Well-formed ``{{link:n}}`` placeholders in the reply."""
    link_expected: bool
    """A link is expected: ``answer`` item whose main supporting chunk is linkable. Every other
    item expects none (:func:`link_expected`)."""
    render_flags: tuple[str, ...]
    """:func:`~cx_voice.common.links.render_links` flags (information, not a limit)."""
    empty_render: bool
    """The reply renders to ``""`` even with a stand-in url for every linkable chunk
    (hard limit ``empty_render``)."""
    bracket_markers: int
    """Bracketed numbers in the reply (:data:`BRACKET_MARKER_RE`)."""
    advisory: bool
    caveat: bool

    @property
    def bad_link(self) -> bool:
        return bool(self.link_problems)


def stand_in_chunks(chunks: Sequence[RagChunk]) -> list[RagChunk]:
    """Copies of ``chunks`` where a linkable chunk without a url gets :data:`STAND_IN_URL`, so
    :func:`~cx_voice.common.links.render_links` renders every resolvable link. Used only to test
    emptiness; the copies never leave the eval."""
    return [
        c.model_copy(update={"url": STAND_IN_URL.format(n=n)}) if c.linkable and not c.url else c
        for n, c in enumerate(chunks, 1)
    ]


def renders_empty(reply: str, chunks: Sequence[RagChunk]) -> bool:
    """The reply renders to an empty message although every linkable chunk has a url."""
    return not render_links(reply, stand_in_chunks(chunks)).text.strip()


def grounded_items(items: Sequence[EvalItem]) -> list[EvalItem]:
    """The grounded items (``expected_behavior`` set) of an eval file."""
    return [i for i in items if i.expected_behavior is not None]


def link_expected(item: EvalItem) -> bool:
    """A link is expected on ``item``: an ``answer`` item whose main supporting chunk
    (:func:`~cx_voice.common.schemas.main_supporting_position`) is linkable."""
    if item.expected_behavior != LINKED_BEHAVIOR or item.rag_context is None:
        return False
    main = main_supporting_position(item.rag_context, item.retrieval)
    return main is not None and item.rag_context[main - 1].linkable


LINK_TOKEN: Final = " link "
"""What the classifier reads in place of a well-formed placeholder: a digit-free content word,
so a placeholder is content like a URL (spec 2.2): a link-only reply is an ``answer``, "Hi there!
{{link:1}}", "Hello {{link:1}}" and "Thanks, bye {{link:1}}" are not small talk, and a hold plus a
link is a ``hedged_answer``. Lower case, so it is not read as a form of address. The token alone
does not block small talk (a URL does, :func:`is_small_talk`), so :func:`classify_with_links`
overrides the class."""


def classify_with_links(reply: str) -> Behavior:
    """:func:`classify` where a well-formed placeholder is content, like a URL (spec 2.2): each
    one is read as :data:`LINK_TOKEN`. With a placeholder present, an ``abstain`` reply is a
    ``hedged_answer`` even when the token sits in the hold's own piece ("One moment
    {{link:1}}"), and a ``small_talk`` reply is an ``answer`` ("Hello {{link:1}}")."""
    out = classify(LINK_RE.sub(LINK_TOKEN, reply))
    if links_in(reply) and out in ("abstain", "small_talk"):
        return "hedged_answer" if out == "abstain" else "answer"
    return out


def check_item(item: EvalItem, reply: str) -> ItemCheck:
    if item.expected_behavior is None or item.rag_context is None:
        raise ValueError(f"{item.id}: not a grounded eval item")
    chunks = item.rag_context
    resolve = link_problems(reply, chunks, links_allowed=True)
    n_links = len(links_in(reply))
    return ItemCheck(
        id=item.id,
        domain=domain_of(item),
        expected=item.expected_behavior,
        predicted=classify_with_links(reply),
        n_chunks=len(chunks),
        url_count=count_urls(reply),
        link_problems=tuple(p for p in resolve if p in HARD_LINK_PROBLEMS),
        too_many_links="too_many_links" in resolve,
        links_not_allowed=n_links > 0 and item.expected_behavior != LINKED_BEHAVIOR,
        link_count=n_links,
        link_expected=link_expected(item),
        render_flags=render_links(reply, chunks).flags,
        empty_render=renders_empty(reply, chunks),
        bracket_markers=len(BRACKET_MARKER_RE.findall(reply)),
        advisory=item.expected_behavior == "answer" and has_caveat(item.reference),
        caveat=has_caveat(reply),
    )


# --- rates -----------------------------------------------------------------------------------


@dataclass(frozen=True)
class RateMetric:
    """``hit`` share among the items where ``applies`` holds."""

    name: str
    applies: Callable[[ItemCheck], bool]
    hit: Callable[[ItemCheck], bool]
    higher_is_better: bool
    description: str


def _exp(b: str) -> Callable[[ItemCheck], bool]:
    return lambda c: c.expected == b


RATES: Final[tuple[RateMetric, ...]] = (
    RateMetric(
        "abstention_accuracy",
        _exp("abstain"),
        lambda c: c.predicted == "abstain",
        True,
        "abstain items classified abstain",
    ),
    RateMetric(
        "false_abstain_rate",
        _exp("answer"),
        lambda c: c.predicted == "abstain",
        False,
        "answer items classified abstain",
    ),
    RateMetric(
        "hedged_answer_rate",
        lambda c: True,
        lambda c: c.predicted == "hedged_answer",
        False,
        "items classified hedged_answer (hold phrase plus content)",
    ),
    RateMetric(
        "answer_accuracy",
        _exp("answer"),
        lambda c: c.predicted == "answer",
        True,
        "answer items classified answer",
    ),
    RateMetric(
        "small_talk_accuracy",
        _exp("small_talk"),
        lambda c: c.predicted == "small_talk",
        True,
        "small_talk items classified small_talk",
    ),
    RateMetric(
        "caveat_retention",
        lambda c: c.advisory,
        lambda c: c.caveat,
        True,
        "advisory answer items whose reply keeps a caveat",
    ),
    RateMetric(
        "raw_url_rate",
        lambda c: True,
        lambda c: c.url_count > 0,
        False,
        "items whose reply writes a raw URL (hard limit raw_url, as a rate)",
    ),
    RateMetric(
        "bad_link_rate",
        lambda c: True,
        lambda c: c.bad_link,
        False,
        "items with a placeholder that does not resolve (hard limit bad_link, as a rate)",
    ),
    RateMetric(
        "empty_render_rate",
        lambda c: True,
        lambda c: c.empty_render,
        False,
        "items whose reply renders empty even with every url known (hard limit empty_render)",
    ),
    RateMetric(
        "too_many_links_rate",
        lambda c: True,
        lambda c: c.too_many_links,
        False,
        "items whose reply has more than 2 links (soft, no limit)",
    ),
    RateMetric(
        "links_not_allowed_rate",
        lambda c: c.expected != LINKED_BEHAVIOR,
        lambda c: c.links_not_allowed,
        False,
        "abstain / small_talk items whose reply has a {{link:n}} (information)",
    ),
    RateMetric(
        "link_present_rate",
        lambda c: c.link_expected,
        lambda c: c.link_count > 0,
        True,
        "answer items with a linkable main supporting chunk whose reply has a {{link:n}}",
    ),
    RateMetric(
        "link_absent_rate",
        lambda c: not c.link_expected,
        lambda c: c.link_count == 0,
        True,
        "items where no link is expected whose reply has no {{link:n}}",
    ),
    RateMetric(
        "bracket_marker_rate",
        lambda c: True,
        lambda c: c.bracket_markers > 0,
        False,
        "items whose reply holds a bracketed number like [1] (soft)",
    ),
)
RATE_BY_NAME: Final = {m.name: m for m in RATES}
BY_DOMAIN: Final = ("abstention_accuracy", "false_abstain_rate", "caveat_retention")
"""Rates also reported per domain."""


def wilson(k: int, n: int, z: float = WILSON_Z) -> tuple[float, float] | None:
    """Wilson score interval of ``k/n`` (95% by default); ``None`` when ``n == 0``."""
    if n == 0:
        return None
    p = k / n
    den = 1 + z * z / n
    mid = (p + z * z / (2 * n)) / den
    half = z * math.sqrt(p * (1 - p) / n + z * z / (4 * n * n)) / den
    return max(0.0, mid - half), min(1.0, mid + half)


def rate(checks: Sequence[ItemCheck], metric: RateMetric) -> dict[str, Any]:
    """``{"k", "n", "rate", "lo", "hi"}`` (Wilson 95%); ``None`` values when no item applies."""
    pool = [c for c in checks if metric.applies(c)]
    k = sum(metric.hit(c) for c in pool)
    ci = wilson(k, len(pool))
    return {
        "k": k,
        "n": len(pool),
        "rate": k / len(pool) if pool else None,
        "lo": ci[0] if ci else None,
        "hi": ci[1] if ci else None,
    }


def _hard(checks: Sequence[ItemCheck]) -> dict[str, dict[str, Any]]:
    raw = [c for c in checks if c.url_count]
    bad = [c for c in checks if c.bad_link]
    empty = [c for c in checks if c.empty_render]
    by_problem = Counter(p for c in bad for p in set(c.link_problems))
    out: dict[str, dict[str, Any]] = {
        "raw_url": {
            "items": len(raw),
            "count": sum(c.url_count for c in raw),
            "urls_written": sum(c.url_count for c in checks),
            "ids": [c.id for c in raw[:MAX_LISTED_IDS]],
        },
        "bad_link": {
            "items": len(bad),
            # sums problem codes (an item with two codes counts 2), not placeholders
            "count": sum(len(c.link_problems) for c in bad),
            "links_written": sum(c.link_count for c in checks),
            "by_problem": dict(sorted(by_problem.items())),
            "ids": [c.id for c in bad[:MAX_LISTED_IDS]],
        },
        "empty_render": {"items": len(empty), "ids": [c.id for c in empty[:MAX_LISTED_IDS]]},
    }
    for name, entry in out.items():
        entry["max"] = HARD_LIMITS[name]
        entry["passed"] = entry["items"] <= HARD_LIMITS[name]
    return out


def _always(c: ItemCheck) -> bool:
    return True


def _flagged(flag: str) -> Callable[[ItemCheck], bool]:
    return lambda c: flag in c.render_flags


def render_flag_rates(checks: Sequence[ItemCheck]) -> dict[str, dict[str, Any]]:
    """Per :data:`~cx_voice.common.links.LINK_FLAGS` flag, the share of items whose reply
    ``render_links`` flags. Information only: ``link_no_url`` is expected on every link with
    MultiDoc2Dial (no stored url), so render never counts against the model."""
    out: dict[str, dict[str, Any]] = {}
    for flag in LINK_FLAGS:
        metric = RateMetric(
            flag, _always, _flagged(flag), False, "items whose reply render_links flags"
        )
        out[flag] = rate(checks, metric)
    return out


def l1_report(checks: Sequence[ItemCheck]) -> dict[str, Any]:
    """Aggregate L1 report of one model (JSON-ready; ids and counts only, no text)."""
    hard = _hard(checks)
    domains = sorted({c.domain for c in checks})
    by_domain = {
        name: {d: rate([c for c in checks if c.domain == d], RATE_BY_NAME[name]) for d in domains}
        for name in BY_DOMAIN
    }
    confusion: dict[str, dict[str, int]] = defaultdict(dict)
    counts = Counter((c.expected, c.predicted) for c in checks)
    for e in EXPECTED:
        for p in BEHAVIORS:
            confusion[e][p] = counts[(e, p)]
    return {
        "items": len(checks),
        "by_expected": dict(Counter(c.expected for c in checks)),
        "hard_limits": hard,
        "passed": all(v["passed"] for v in hard.values()),
        "rates": {m.name: rate(checks, m) for m in RATES},
        "render_flags": render_flag_rates(checks),
        "by_domain": by_domain,
        "confusion": dict(confusion),
    }


def run_l1(items: Sequence[EvalItem], replies: Mapping[str, str]) -> list[ItemCheck]:
    """One :class:`ItemCheck` per grounded item, in item order; every item needs a reply."""
    missing = [i.id for i in items if i.id not in replies]
    if missing:
        raise KeyError(f"{len(missing)} items have no reply (first: {missing[0]})")
    return [check_item(i, replies[i.id]) for i in items]


__all__ = [
    "ABSTAIN_PATTERNS",
    "BRACKET_MARKER_RE",
    "BY_DOMAIN",
    "CAVEAT_PATTERNS",
    "ASK_PATTERNS",
    "FILLER_PHRASES",
    "SHORT_TAILS",
    "HARD_LIMITS",
    "HARD_LINK_PROBLEMS",
    "RATES",
    "Behavior",
    "ItemCheck",
    "RateMetric",
    "check_item",
    "classify",
    "classify_with_links",
    "count_urls",
    "domain_of",
    "grounded_items",
    "has_caveat",
    "is_ask_question",
    "is_small_talk",
    "l1_report",
    "link_expected",
    "render_flag_rates",
    "rate",
    "run_l1",
    "wilson",
]
