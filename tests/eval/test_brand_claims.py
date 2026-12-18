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
    assert "url" not in detail_flags("Please retry brand.com/help", ctx)
    assert "url" not in detail_flags("Please retry brand.com", ctx)  # bare host, host given
    assert "url" in detail_flags("Please retry brand.com/other", ctx)  # same host, new path
    assert "url" in detail_flags("Please retry other.com/help", ctx)


def test_url_host_only_in_context_does_not_cover_a_path() -> None:
    assert "url" in detail_flags("See amazon.com/refunds", "I went to amazon.com")
    assert "url" not in detail_flags("See amazon.com/refunds/", "I went to amazon.com/refunds")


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


def test_hours_and_policy_given_by_customer_are_not_invented() -> None:
    assert detail_flags("We open at 9am", "you open at 9am?") == set()
    assert detail_flags("Meet at 3 PM", "see you at 3pm") == set()
    assert detail_flags("Within 3 days", "is it within 3 days?") == set()
    assert detail_flags("We open at 9am", "you open at 10am?") == {"hours"}
    assert detail_flags("Within 5 days", "within 3 days?") == {"policy"}
    assert detail_flags("It is 24/7", "") == {"hours"}


def test_phone_hash_reference_and_uk_formats() -> None:
    assert "phone" not in detail_flags("Your order #123-456-7890 is on its way", "")
    assert "phone" not in detail_flags("Ref #618-555-0133", "")
    assert "phone" in detail_flags("Call us on 020 7946 0958", "")
    assert "phone" in detail_flags("Call 0161 496 0123", "")
    assert "phone" not in detail_flags("Call us on 020 7946 0958", "my number is 020 7946 0958")


def test_phone_exemption_is_per_whole_number() -> None:
    # the digits of the reply appear only across the boundary of two context numbers
    ctx = "tracking 99618 5550133 and 77"
    assert "phone" in detail_flags("Call 618-555-0133", ctx)
    assert "phone" not in detail_flags("Call (618) 555-0133", "my number is 6185550133")
    assert "phone" in detail_flags("Call 618-555-0133", "order 1236185550133999")


def test_price_needs_the_same_currency() -> None:
    assert "price" in detail_flags("That is $5", "I paid £5")
    assert "price" not in detail_flags("That is 5 pounds", "I paid £5.00")
    assert "price" not in detail_flags("That is $5", "I paid 5 dollars")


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
        "Please message us with your service address and account information.",
        "Will you please send a message here:",
        "please reach out to us here:",
        "Send us a note at the following link",
        "Send us a note via to assist you further.",
        "Please send us a message with the details",
        "Contact us on Facebook",
        "You can find us on Instagram",
        "contact us through our Twitter account",
        "Please message us, not in this chat but on WhatsApp",
        "message us on WhatsApp",
        "Message us, not here but on Facebook",
        "Message us in this chat or on Instagram",
        "message us in this chat or via Telegram",
        "Message us in this chat, or on the WhatsApp line",
        "DM us",
        "Send us a DM",
        "Send us a private message",
        "Message us privately",
        "Send us a note with your account details",
        "Send a message to our team via DM",
        "Send a message to our team via Twitter",
        "PM us",
        "Send us a note here or on WhatsApp",
        "Send us a note here: https://example.com/form",
        "Send a message to us at the following link",
        "Send a message to our Twitter team.",
        "Send a message to the WhatsApp support team.",
        "Send a message to the social media team.",
        "Send a message to our team in Slack.",
        "Send a message to our team on Teams.",
        "send a message to my team",
        "Send a message to our team with your account email and we'll check.",
        "Please send a message to our customer support team over on WhatsApp.",
        "Please send a message to our team by WhatsApp.",
        "Send us a message here at our Facebook page.",
        "Message us here privately.",
        "Message us here, privately, on the app.",
        "Message us here and also on Signal.",
        "Message us here or on our page.",
        "Message us here and we'll text you.",
        "I'll send a message to our team on WhatsApp.",
        "I'll send a message to our Twitter team.",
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
        "Feel free to contact us at any time",
        "You can contact us via the web chat",
        "Please contact me through this chat",
        "Ping me through this window",
        "Find us at the store on Main St",
        "Message us here in this chat and we will look",
        "Just send us a message in the chat",
        "Message us in this chat, not on WhatsApp",
        "Message us in this chat, not over  WhatsApp",
        "Message us in this chat, not on the WhatsApp line",
        "Message us in this chat about your Instagram login",
        "I'll check your Twitter account",
        "Message us here in the chat, Twitter Support",
        "this isn't Twitter",
        "instead of WhatsApp",
        "we don't use Facebook for support",
        "Message us in this chat. We are also on Facebook",
        "I'll send a message to our team",
        "Let me send a note to the team to look into it",
        "I'm going to send a message to the team",
        "What I can do is send a message to our support team.",
        "I'll send a message to our support team",
        "I will send a message to our website team",
        "We'll send a message to our team.",
        "Please send us a note here",
        "Please send us a message here, and our team will follow up",
        "Send us a note here,, and our team will follow up.",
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


# --- task 5.3a/5.3a': private-host exemption and span APIs --------------------------------

PRIVATE_URLS = [
    "https://localhost:8008",
    "http://127.0.0.1/x",
    "http://127.200.3.4:81/x",
    "https://10.0.0.7/console",
    "http://172.16.0.1",
    "http://172.31.9.9/a",
    "https://192.168.1.10:8443/login",
]
PUBLIC_URLS = [
    "http://172.32.0.1/x",
    "http://172.15.0.1/x",
    "https://8.8.8.8/x",
    "https://192.169.1.1/x",
    "https://printer.local/x",
    "http://[::1]:80/x",
    "https://localhost.example.com/x",
    "http://127.0.0.1:8008.evil.com/x",
    "http://localhost:80evil.com/x",
    "http://evil.com@10.0.0.1/x",
    "http://10.0.0.1@evil.com/x",
    "http://10.0.0.1#@evil.com/x",
    "http://127.0.0.1?.evil.com/x",
]


@pytest.mark.parametrize("url", PRIVATE_URLS)
def test_private_host_urls_are_not_invented(url: str) -> None:
    assert "url" not in detail_flags(f"Open {url} to sign in.", "")


@pytest.mark.parametrize("url", PUBLIC_URLS)
def test_other_hosts_stay_invented(url: str) -> None:
    assert "url" in detail_flags(f"Open {url} to sign in.", "")


def test_invented_spans_positions_and_context() -> None:
    from cx_voice.eval.brand_claims import email_spans, invented_spans

    reply = "Call 202-555-0143 or see https://x.com/a today."
    spans = invented_spans(reply, "")
    assert [(d.category, reply[d.start : d.end]) for d in spans] == [
        ("phone", "202-555-0143"),
        ("url", "https://x.com/a"),
    ]
    assert invented_spans(reply, "202 555 0143 and https://x.com/a") == []
    assert [d.category for d in invented_spans(reply, "", ("url",))] == ["url"]
    mail = "Write a.b@x.org now"
    assert [mail[d.start : d.end] for d in email_spans(mail)] == ["a.b@x.org"]
