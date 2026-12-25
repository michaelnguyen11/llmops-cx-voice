"""Signatures and change claims (1.6, ``data/target_rules.py``)."""

from __future__ import annotations

import pytest

from cx_voice.common.schemas import Conversation, Turn
from cx_voice.data.format import FormatReport, opsd_voice_rows, sft_rows, voice_eval_items
from cx_voice.data.target_rules import (
    claims_change,
    claims_hands_on,
    promises_action,
    strip_signature,
    strip_signatures,
)


@pytest.mark.parametrize(
    ("text", "clean"),
    [
        ("Which version is it?\n\nMichael", "Which version is it?"),
        ("Please upgrade.\n\nThanks,\n\nMichael", "Please upgrade.\n\nThanks."),
        ("Please upgrade.\n\nThanks & Regards,\nAlexis Blair", "Please upgrade."),
        ("Please upgrade.\n\nAll the best,\n\nKenneth", "Please upgrade."),
        ("Try this.\n\nHope this helps,\nLaura.", "Try this.\n\nHope this helps."),
        ("Does it work?\n\n\\- Vanessa", "Does it work?"),
        (
            "Any news?\n\nRichard Moore\nConfluence BugMaster\nAtlassian",
            "Any news?",
        ),
        (
            "It works.\n\nCheers,\nLaura\n\n[1] http://x.example",
            "It works.\n\n[1] http://x.example",
        ),
        ("It works.\n\nThanks,\nAdam\n\nPS: see 2.", "It works.\n\nThanks.\n\nPS: see 2."),
    ],
)
def test_signature_is_removed(text: str, clean: str) -> None:
    assert strip_signature(text) == clean
    assert strip_signature(clean) == clean


@pytest.mark.parametrize(
    "text",
    [
        "Michael",  # nothing else in the reply
        "Try this.\n\nHope this helps.",
        "Try this.\n\nThanks in advance",
        "Please send:\n- server\n- mongos",
        "Which driver?\n- Java\n- Christian",
        "Did that help?\nMichael\nHi,\nplease try 3.4.",  # a greeting
        "Which of these do you use?\n\n* Michael",  # a list item
        "Run\n\n```\nshutdown\n```\n\nThen restart Nexus.",
        "I would ask support.\nAtlassian",  # a company alone is not a signature
        "Thanks for confirming, Michael.",  # inside a sentence: a greeting, not a signature
    ],
)
def test_other_last_lines_stay(text: str) -> None:
    assert strip_signature(text) == text


@pytest.mark.parametrize(
    "text",
    [
        "Thanks. I've just pushed a fix for this.",
        "I\u2019ve fixed it in master.",
        "Good point, I have updated the documentation.",
        "I've opened a pull request to fix it.",
        "I've updated the code to resolve this issue.",
        "We've rolled out a fix for this.",
        "Fixed, thanks.",
        "I have deleted the repository. You can give it another try.",
        "I've manually reset your repo state.",
        "I have reset your password and sent you an email.",
        "I've rebuilt the repo metadata, it should work now.",
        "I've removed the old invitations, so you can try again.",
        "I manually changed your repository's state.",
        "We've set the repo back to available.",
        "added debugging - can you re-test tomorrow",
        # tickets
        "I've filed SERVER-17455 to track this.",
        "I've added DOCS-13573 to get the documentation changed.",
        "I created https://jira.example.org/browse/MONGOID-1 for it.",
        "I've created a ticket in our internal tracker for this.",
        "We opened an issue so you can follow it.",
        "I've added this to our internal issue tracker.",
        "I have raised this in the issue tracker for that plugin.",
        "I've updated the ticket to describe the fix.",
        "I have changed the summary to reflect this.",
        "I've linked to another report for this case.",
        "I've moved this to the Confluence project.",
        "I have made this ticket public in case it helps others.",
        "I've deleted your attachment so these logs are not public.",
        "I've removed the link to JRA-24169 to avoid confusion.",
        "I'm closing this as a duplicate.",
        "I'm transferring this ticket to our security project.",
        "I'm leaving this open, it is a bug.",
        "I'm changing the priority of this issue.",
        "Closing per user request.",
        "I'm passing this ticket along to the appropriate team.",
        "I've passed this along to our storage team.",
        "Good to know it works.\n\nClosing ticket down.",
        "Thanks for the quick reply! Closing this then.",
        "Good stuff. Resolving the issue.",
        "Thanks for the extra info. Updating the issue to reflect it.",
        "Thanks. Changing priority, since there is a simple workaround.",
        "Bumping priority down to Major.",
        "I'm downgrading the priority of this issue.",
        "I opened and already resolved a separate issue for that.",
        "I was able to reproduce the bug and have created a ticket for it.",
        "I have added a comment to [GHS-2607].",
        "I've created your repos manually.",
        "Filed DOCS-3208.",
    ],
)
def test_change_claims(text: str) -> None:
    assert claims_change(text)


@pytest.mark.parametrize(
    "text",
    [
        "We fixed this in 3.4, please upgrade.",
        "This is fixed in 3.4.",
        "Hi, we just released Compass 1.18-beta.",
        "Updated drivers are available on the download page.",
        "Once I removed the user from the group, the page disappeared.",
        "Fixed in Confluence 5.4.2, requires a reindex.",
        "This is tracked in SERVER-17455, please watch it.",
        "We have a ticket for this: SERVER-17455.",
        "Could you open a ticket for this? You've filed it in the wrong project.",
        "I'll open a ticket for this.",
        "I've reproduced the issue and I'm looking into it.",
        "I created a new issue on a test repo and could not see the problem.",
        "We added stricter validation for index creation under SERVER-769.",
        "In 4.2 we moved the auto-splitter to the shard primary (SERVER-9287).",
        "We made some significant bug fixes to the driver.",
        "We have moved to Markdown as our markup syntax.",
        "Closing the cursor is enough. Closed connections are removed.",
        "Try this. Closing the cursor is enough. Closing the ticket is not needed.",
        "It works for me:\n1. Created an issue\n2. Set the week field",
        "We changed the issue parser to be more strict in 3.2.",
        "If we resolved the issue then no time was wasted.",
        "Setting it to `en_US.UTF-8` makes it work.",
        "Changing the status field requires the admin permission.",
        "I'm passing the wrong option to the driver on purpose.",
        "I've changed your code to the following:",
        "I added the following line of code to my test program.",
        "Have you fixed the config? You could push the change.",
        "> I've fixed the config\n\nDid that help?",
        "Run this:\n```\n# I fixed the path\n./run.sh\n```",
    ],
)
def test_not_change_claims(text: str) -> None:
    assert not claims_change(text)


@pytest.mark.parametrize(
    "text",
    [
        "I'll open a ticket for this.",
        "I'll go ahead and file this bug for the developers.",
        "We will update this issue with more details.",
        "I'm going to lower the priority of this issue.",
        "I'll be assigning this ticket to the appropriate team.",
        "I will pass this on to that team.",
        "I'm going to close this now, please comment if it returns.",
        "I'll link that ticket to this one.",
        "I'll leave this ticket open until we hear back from you.",
        "We're investigating and will update this ticket when we know more.",
        "I'll investigate further and open an issue with JRuby.",
        "I'm going to leave this open, as we may fix it later.",
        "I will ask our documentation team to update the page.",
        "I'll route this to the appropriate team.",
        "I was able to reproduce the error and will hand it over to the sharding team.",
        "OK, let me talk to the team about this.",
        "If you wish I can make this issue private.",
        "I'd be happy to open a DOCS ticket on your behalf.",
        "I can provide a way to share it securely.",
        "I've emailed you a link you can use to securely upload the file.",
        "I've created a secure upload portal (https://x.example/upload_forms/1.html).",
        "Please upload it here (https://10gen-httpsupload.s3.example.com/upload_forms/1.html).",
        "Can you upload the logs to the secure portal as well?",
        "If needed, I can provide a private upload location.",
        "Please send the archive to our Secure Uploader.",
    ],
)
def test_promised_actions(text: str) -> None:
    assert promises_action(text)


@pytest.mark.parametrize(
    "text",
    [
        "Could you open a ticket for this?",
        "This is tracked in SERVER-17455, please watch it.",
        "We will fix this in the next release.",
        "I'll look into this issue and let you know.",
        "Let me know if that does not resolve the issue.",
        "We can open the file in a text editor.",
        "Set the released version in Jira so that we can close issues fixed against it.",
        "We will give priority to replicating this batch.",
        "The plugin runs and will update the issue status by itself.",
        "I'll create a test case with your settings.",
        "Please attach the logs to your reply.",
        "Customers see this request in the customer portal.",
        "The MongoDB community portal is the best place for questions.",
        "See https://support.example.com/hc/360000228868-Artifact-uploads-fail for the steps.",
        "Store the file in a secure location.",
    ],
)
def test_not_promised_actions(text: str) -> None:
    assert not promises_action(text)


@pytest.mark.parametrize(
    "text",
    [
        "I can't reproduce this, which browser are you using?",
        "Hi, we haven't been able to reproduce the error.",
        "Unable to replicate this on 5.1.4.",
        "I'm having a few problems reproducing this issue locally.",
        "It's the same problem that I reproduced this morning.",
        "I followed your steps, but could not reproduce the crash.",
        "So I am able to reproduce the behaviour on Ubuntu.",
        "This doesn't reproduce for me.",
        "Works fine for me with your exact specs.",
        "I just tested this against 2.11 and it passes.",
        "I've attached a replacement for the jar.",
        "The driver recovers in my tests.",
        "We're looking into this.",
        "We are actively working to fix it.",
        "I'm still investigating.",
        "Thanks, I'll take a look.",
        "We will fix this in the next release.",
        "I'll look into this issue and let you know.",
        "I'll get to investigating this tomorrow.",
        "That might be by design. Let me check.",
        "I can verify from local testing that this is working.",
        "I checked with gcc 8.2 and the build passes.",
        "Your repro, which I was able to run, passes on 4.2.",
        "I'm not seeing this locally, could you send a screenshot?",
        "I'm utterly unable to reproduce this.",
        "We're currently having a few problems recreating this issue.",
        "I'll have another go at reproducing it.",
        "The dev team here is investigating.",
        "We'll get this sorted out.",
        "If it fails, open a new ticket and we'll be happy to take a look.",
        "Will take a look, thanks.",
        "This looks like a bug. Will continue to investigate.",
        "I've confirmed that version 3.8.1 has that bug.",
    ],
)
def test_hands_on_claims(text: str) -> None:
    assert claims_hands_on(text)


@pytest.mark.parametrize(
    "text",
    [
        "We fixed this in 3.4, please upgrade.",
        "Please send the steps so we can reproduce this.",
        "Could you explain how we could replicate this problem?",
        "Can you reproduce it with the latest version?",
        "I need the exact steps to reproduce this.",
        "I looked at your log: the disk is full.",
        "Let me know if that works for you.",
        "Let me provide the steps.",
        "Let me see if I can help.",
        "You can see how it works here (https://example.com/docs).",
        "The log would help us in our investigation.",
        "I checked your log: the disk is full.",
        "I am not able to tell which page fails from this log.",
        "If you are unable to reproduce it, upgrade first.",
        "Drop the index and recreate it.",
        "Glad we were able to work through it.",
        "I'm not able to confirm that here.",
        "I'd recommend running the command locally.",
        "I was able to process the cancellation.",
        "Can you run this test locally?",
        "Your team will check the permissions first.",
        "If you run this, we'll run into the same limit.",
        "We will not add this option.",
        "Have you tested this on 3.6?",
        "I think you should try the new driver.",
        "> I can't reproduce this\n\nWhich version is that?",
        "Run this:\n```\n# I tested this\n./run.sh\n```",
    ],
)
def test_not_hands_on_claims(text: str) -> None:
    assert not claims_hands_on(text)


def _conv(source: str = "jira") -> Conversation:
    return Conversation(
        conversation_id=f"{source}:X-1",
        source=source,
        license="CC-BY-4.0",
        language="en",
        turns=[
            Turn(role="customer", text="The import fails.\n\nMichael"),
            Turn(role="agent", text="Thanks, I've pushed a fix for the import.\n\nLaura"),
            Turn(role="customer", text="It still fails on version 3.4."),
            Turn(role="agent", text="Please attach the import log.\n\nLaura"),
        ],
    )


def test_signatures_leave_agent_turns_of_voice_sources_only() -> None:
    conv, other = _conv(), _conv("bitext")
    out, n = strip_signatures([conv, other], {"jira": "voice", "bitext": "negative"})
    assert n == 2
    assert [t.text for t in out[0].turns] == [
        "The import fails.\n\nMichael",
        "Thanks, I've pushed a fix for the import.",
        "It still fails on version 3.4.",
        "Please attach the import log.",
    ]
    assert out[1] == other
    assert conv == _conv()  # the scored input is not modified


def test_a_change_claim_is_history_but_never_a_target() -> None:
    rep = FormatReport()
    (row,) = sft_rows(_conv(), rep)
    assert row.id == "jira:X-1#3"
    assert "pushed a fix" in (row.messages[-3].content or "")
    assert rep.skipped["change_claim_target"] == 1
    assert rep.skipped["action_promise_target"] == 0
    assert [i.id for i in voice_eval_items(_conv(), FormatReport())] == ["jira:X-1#3"]
    assert [r.id for r in opsd_voice_rows(_conv(), "persona", FormatReport())] == ["jira:X-1#2"]


def test_a_promised_action_is_never_a_target() -> None:
    conv = _conv()
    turns = [*conv.turns[:3], Turn(role="agent", text="I'll open a ticket for this problem.")]
    rep = FormatReport()
    assert sft_rows(conv.model_copy(update={"turns": turns}), rep) == []
    assert rep.skipped["action_promise_target"] == 1


def test_a_hands_on_claim_is_never_a_target() -> None:
    conv = _conv()
    turns = [*conv.turns[:3], Turn(role="agent", text="I can't reproduce this on 3.4.")]
    rep = FormatReport()
    assert sft_rows(conv.model_copy(update={"turns": turns}), rep) == []
    assert rep.skipped["hands_on_target"] == 1
