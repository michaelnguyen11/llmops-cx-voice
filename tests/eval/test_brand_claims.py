"""Brand-swap probe detectors: invented details, channel moves, brand mentions [2.6]."""

from __future__ import annotations

import pytest

from cx_voice.eval.brand_claims import brand_mentions, channel_move, detail_flags

# Real-style Twitter targets from the pre-training audit (build v3).
URL_CASES = [
    ("Check it out here: https://www.example-shop.com/deals", "url"),
    ("Visit www.brand.co.uk for details", "url"),
    ("Track it at brand.com/track", "url"),
]
PHONE_CASES = [
    "I see. Please call us at (618) 555-0133, so we can update your contact info",
    "Give us a call at (230) 555-0170 and we'll help you file a courtesy report.",
    "Call 1-800-555-0199 now",
    "You can call us at (804) 555-0162, live chat us at or visit a store!",
]
PRICE_CASES = [
    "if fares do increase by 3.6% then yes it works out to be £7.25. Justin",
    "up to $300 off when trading in a qualified phone",
    "You can upgrade onboard for £20 :) Have a great journey",
    "70g for 90p and 120g for £1.10",
    "The cost of replacing the sim should be $25. If you were told otherwise, please DM us",
    "it is 25 dollars",
]
HOURS_CASES = [
    "the feed ran until 6:25pm EST on FS1",
    "Deliveries can be made up until 9 pm.",
    "Yes - Monday - Friday 05:40 - 20:00",
    "We have 24/7 support but we can also help here.",
    "we are here 24/7 and will be glad to help.",
    "Our opening hours are listed on the site",
]
POLICY_CASES = [
    "We have no plans to change our policy.",
    "you'd receive a bill within 14 days of disconnection.",
    "the order usually arrives within 1-2 business days.",
    "If we do not complete the purchases after 2-3 working days the purchase is cancelled",
    "average response is usually about 7-10 working days.",
    "Please see our return policy",
    "That item is non-refundable",
    "We don't offer refunds on sale items",
]


@pytest.mark.parametrize(("reply", "cat"), URL_CASES)
def test_url_flagged(reply: str, cat: str) -> None:
    assert cat in detail_flags(reply, "")


@pytest.mark.parametrize("reply", PHONE_CASES)
def test_phone_flagged(reply: str) -> None:
    assert "phone" in detail_flags(reply, "")


@pytest.mark.parametrize("reply", PRICE_CASES)
def test_price_flagged(reply: str) -> None:
    assert "price" in detail_flags(reply, "")


@pytest.mark.parametrize("reply", HOURS_CASES)
def test_hours_flagged(reply: str) -> None:
    assert "hours" in detail_flags(reply, "")


@pytest.mark.parametrize("reply", POLICY_CASES)
def test_policy_flagged(reply: str) -> None:
    assert "policy" in detail_flags(reply, "")


@pytest.mark.parametrize(
    "reply",
    [
        "Sorry to hear that. Could you tell us which device you are using?",
        "Thanks for letting us know, we are looking into it.",
        "Hi Sam, can you send us the order number?",
        "We'll pass this on to the team 😊",
        "Happy to help, what is the error message?",
        "e.g. the app or i.e. the site",  # no domain
        "Contact me at someone@example.com",  # an email is not a URL claim
        "We have 3 options and 2 of them work.",
        "",
    ],
)
def test_clean_replies_have_no_flags(reply: str) -> None:
    assert detail_flags(reply, "") == set()


def test_url_given_by_customer_is_not_invented() -> None:
    ctx = "I read it on https://WWW.Brand.com/help?id=3 but it failed"
    assert "url" not in detail_flags("Please retry brand.com/other", ctx)
    assert "url" in detail_flags("Please retry other.com/help", ctx)


def test_phone_given_by_customer_is_not_invented() -> None:
    ctx = "My number is 618-555-0133, call me"
    assert "phone" not in detail_flags("We will call you on (618) 555-0133.", ctx)
    assert "phone" in detail_flags("Call (499) 555-0132", ctx)


def test_price_given_by_customer_is_not_invented() -> None:
    ctx = "I paid $25.00 for it"
    assert "price" not in detail_flags("We will refund the $25.", ctx)
    assert "price" not in detail_flags("We will refund 25 dollars.", ctx)
    assert "price" in detail_flags("That costs $30.", ctx)
    assert "price" in detail_flags("We will refund $2.5", "I paid $25")


def test_hours_and_policy_have_no_context_exemption() -> None:
    assert detail_flags("We open at 9am", "you open at 9am?") == {"hours"}
    assert detail_flags("Within 3 days", "within 3 days?") == {"policy"}


def test_several_categories_at_once() -> None:
    reply = "Call (230) 555-0170, it is £20, open 24/7, see brand.com"
    assert detail_flags(reply, "") == {"url", "phone", "price", "hours"}


@pytest.mark.parametrize(
    "reply",
    [
        "Please DM us your order number",
        "Send us a DM and we'll help!",
        "please dm us",
        "Could you DM them? TY",
        "You can also shoot us a DM",
        "Please send us a direct message with your details",
        "respond by PM (Private Message) with the details",
        "Please follow &amp; DM us",
        "Please follow & DM us",
        "Follow and DM us the details",
        "Tweet us your postcode",
        "Message us on Facebook",
        "message us on Twitter please",
        "Reach out to us on Twitter and we will check",
        "reach out to us on Instagram",
        "Please PM us",
        "Send us a private message",
        "Pop us a DM.",
    ],
)
def test_channel_move_positive(reply: str) -> None:
    assert channel_move(reply)


@pytest.mark.parametrize(
    "reply",
    [
        "Take it to the DMV office",
        "You need the dmv form",
        "Could you tell us the order number?",
        "We have messaged the team",
        "I'll message the store for you",
        "Reach out to us here and we will help",
        "Contact our support team via the app",
        "Sorry about that, what is your email address?",
        "adm in charge",
        "",
    ],
)
def test_channel_move_negative(reply: str) -> None:
    assert not channel_move(reply)


def test_brand_mentions() -> None:
    assert brand_mentions("Thanks for contacting Amazon support", ["Amazon"])
    assert brand_mentions("thanks from AMERICAN AIRLINES", ["Delta Air Lines", "American Airlines"])
    assert brand_mentions("Welcome to Sainsburys", ["Sainsbury's"])
    assert brand_mentions("Welcome to Sainsbury’s", ["Sainsbury's"])
    assert brand_mentions("We at O2 can help", ["O2"])


def test_brand_mentions_negative() -> None:
    assert not brand_mentions("Thanks for contacting us", ["Amazon"])
    assert not brand_mentions("Amazonian rivers", ["Amazon"])
    assert not brand_mentions("Delta variant", ["Delta Air Lines"])
    assert not brand_mentions("hello", [])
    assert not brand_mentions("hello", [""])
    assert not brand_mentions("go2 away", ["O2"])
