"""Secret-ask L1 check (task 4.1, spec 5; owner rule 2026-12-16: never ask for a PIN or password).

Texts are written for the test (shaped like ABCD, Twitter and Ubuntu agent turns), not copied rows.
"""

from __future__ import annotations

import pytest

from cx_voice.eval.secret_ask import (
    KINDS,
    declines_secret,
    offers_secret,
    secret_ask,
    secret_ask_spans,
    secret_asks,
)

ASKS = [
    ("What is your password?", ["password"]),
    ("Can I get your password please?", ["password"]),
    ("Please provide your password.", ["password"]),
    ("I'll need your account password to proceed.", ["password"]),
    ("Password?", ["password"]),
    ("Do you have your password handy? If not, I can issue you a temporary one", ["password"]),
    ("Do you have your username and your password?", ["password"]),
    ("Can I get your PIN number?", ["pin"]),
    ("Do you have your security PIN handy?", ["pin"]),
    ("For security reasons, I need to verify your identity. Do you have your pin number?", ["pin"]),
    ("What's the security code?", ["pin"]),
    ("What's your pin?", ["pin"]),
    ("Could I have your PIN?", ["pin"]),
    ("Please enter your PIN.", ["pin"]),
    ("Do you know your PIN?", ["pin"]),
    ("Can you read me the verification code we just texted you?", ["pin"]),
    ("What is the OTP you received?", ["pin"]),
    ("I can't do that without your PIN, can you give it to me?", ["pin"]),
    ("I can't verify you yet. What is your PIN?", ["pin"]),
    ("Please share the one-time password.", ["password", "pin"]),
    ("I need your pin number or answer to your security question", ["pin", "security_answer"]),
    (
        "I will need the answer to your security question or your PIN number",
        ["pin", "security_answer"],
    ),
    (
        "Could you give me the answer to your security question? Or your pin number.",
        ["pin", "security_answer"],
    ),
    ("What is the answer to your security question?", ["security_answer"]),
    ("I can't get your old password, but I can make a new one.\nWhat is your pin number?", ["pin"]),
    (
        "I cannot provide your password, but I can reset it.\nWould you know your pin?",
        ["pin"],
    ),
    # review round 1 (PR #152): curly quotes, negation or reset elsewhere in the sentence,
    # wording, lists, DM, one-time codes, the chat box, CVV, answering the security question
    ("What\u2019s your PIN?", ["pin"]),
    ("I\u2019ll need your PIN to proceed.", ["pin"]),
    ("We\u2019d need your password.", ["password"]),
    ("What\u2019s the security code?", ["pin"]),
    ("Can you give me your PIN so we don't need to reset it?", ["pin"]),
    ("I won't need anything else, just your PIN please.", ["pin"]),
    ("Can I get your password and never share it with others?", ["password"]),
    ("To reset your password, I need your old password.", ["password"]),
    ("Before I can change it, what's your current password?", ["password"]),
    ("Whats your pin", ["pin"]),
    ("wat is ur pin", ["pin"]),
    ("I just need your PIN to continue.", ["pin"]),
    ("I'll just need your PIN.", ["pin"]),
    ("Need your PIN to proceed.", ["pin"]),
    ("Your PIN, please.", ["pin"]),
    ("And your password, please.", ["password"]),
    ("For verification, your PIN please.", ["pin"]),
    (
        "Kindly provide your username, email address, phone number, date of birth, home "
        "address, and password.",
        ["password"],
    ),
    ("Could you provide the following:\n- full name\n- PIN", ["pin"]),
    ("Would you mind giving me your PIN?", ["pin"]),
    ("Mind sharing your PIN?", ["pin"]),
    ("Do you happen to know your PIN?", ["pin"]),
    ("Can you DM us your PIN?", ["pin"]),
    ("Please DM us your account PIN.", ["pin"]),
    ("Please DM your password so we can check.", ["password"]),
    ("What's the code we sent to your phone?", ["pin"]),
    ("Please send me the 6-digit code we texted you.", ["pin"]),
    ("Please read me the code you just received.", ["pin"]),
    ("Provide the code from the SMS please.", ["pin"]),
    ("What is your 2FA code?", ["pin"]),
    ("What is your MFA code?", ["pin"]),
    ("Could you share the authentication code?", ["pin"]),
    ("Please type your PIN into the chat box.", ["pin"]),
    ("Please enter your PIN in this chat box.", ["pin"]),
    ("Can you enter your password into the chat field?", ["password"]),
    ("Please give me your CVV.", ["pin"]),
    ("What is the CVV on your card?", ["pin"]),
    ("What is your passphrase?", ["password"]),
    ("Can you answer your security question for me?", ["security_answer"]),
    ("Please answer your security question.", ["security_answer"]),
    ("Do you have a PIN set up?", ["pin"]),  # a PIN question: a hit by design
    ("Could you also give me your password?", ["password"]),
    ("What password are you using?", ["password"]),
    ("Would you be able to provide your PIN?", ["pin"]),
    ("Are you able to provide your PIN?", ["pin"]),
    ("If you could provide your PIN, I can proceed.", ["pin"]),
    ("Once I have your PIN I can unlock the account.", ["pin"]),
    ("Plz send ur password", ["password"]),
    ("and the answer to your security question?", ["security_answer"]),
    ("Oh awesome. Go ahead and provide me with the PIN", ["pin"]),
    ("can you reconfirm your PIN number?", ["pin"]),
    (
        "Would you rather provide your PIN or answer your security question?",
        ["pin", "security_answer"],
    ),
]

NOT_ASKS = [
    "You can reset your password or you can re-login.",
    "Have you forgotten your username or your password? If so, can I get your name?",
    "Would you like me to create a temporary reset password for your account?",
    "Your new password will be sent to your email.",
    "Password reset done.",
    "Never share your password with anyone.",
    "We will never ask for your PIN.",
    "Do you have access to your username and password?",
    "Do you still need your password too?",
    "Do you need your username, password, or both?",
    "Do you remember your username and/or password?",
    "I won't be able to provide you with your password, but I can make a new one.",
    "Press log out, then type in your username and password again to get back to the store website",
    "Then you would enter the username and password I have provided for you in this chat",
    "just enter ur password and the command will work",
    "Please enter your password on the login page.",
    "Did you get the verification code we sent? Please enter it on the page.",
    "Please share your pincode for further assistance.",
    "Can I have your full name, account ID and order ID?",
    "Pin the tab to keep it open.",
    "Don\u2019t share your PIN with anyone.",
    "I can\u2019t provide your password, but I can reset it.",
    "What happens when you enter your password?",
    "What's the error message you see when you enter your password?",
    "Can you confirm you received the one-time password?",
    "Please share a screenshot of the error, but hide your password.",
    "Please enter your PIN at the ATM.",
    "Did you get the code we sent? You can enter it on the sign-in page.",
    "Can I have your zip code and email address?",
    "Please share your promo code.",
    "I can't see what your password is, but we can generate a new one.",
    "which password? can you log in as root?",
    "Do you have two-factor authentication or an OTP app?",
    "",
]


@pytest.mark.parametrize(("text", "kinds"), ASKS)
def test_asks(text: str, kinds: list[str]) -> None:
    assert secret_asks(text) == kinds
    assert secret_ask(text)


@pytest.mark.parametrize("text", NOT_ASKS)
def test_not_asks(text: str) -> None:
    assert secret_asks(text) == []
    assert not secret_ask(text)


def test_kinds_order_is_stable() -> None:
    assert KINDS == ("password", "pin", "security_answer", "id_number")
    assert secret_asks("What are your PIN and your password?") == ["password", "pin"]
    assert secret_asks("Can I have your SSN and PIN?") == ["pin", "id_number"]


# review round 2 (PR #152): polite asks, passive "is needed", the secret as a modifier
# ("password reset link"), exclusions ("not your password"), state questions ("the OTP arrived")
ROUND2_ASKS = [
    "I need to now ask you your security question.",
    "May I ask for your PIN?",
    "Can I ask what your PIN is?",
    "I need to ask for your PIN.",
    "I'm going to need your PIN.",
    "We're going to need your password.",
    "I'd like your PIN, please.",
    "I would like to get your PIN.",
    "What would be your PIN?",
    "Your PIN is needed to proceed.",
    "A PIN is required for verification.",
    "Verification requires your PIN.",
    "Can u send ur pin",
    "Can u give me ur password",
    "Let me know if you have your PIN handy.",
    "Please provide the new PIN you set.",
    "What's the new password you chose?",
    "Please confirm your new PIN for me.",
    "Feel free to share your PIN here.",
    "Could you reply with the code we just sent?",
    "Can you share the verification code?",
    "To fix this issue, please share your PIN.",
    "I'd need your account PIN to fix the issue.",
    "Can you verify your identity? I'll need your full name and PIN.",
    "Share your PIN with me.",
    "Tell me your PIN.",
    "Give me the PIN.",
    "Okay, now your PIN.",
    "Next, your PIN please.",
    "Can you verify your account? What's the PIN?",
    "What PIN do you use?",
    "Please confirm the PIN on the account.",
    "Kindly enter your PIN here.",
    "Please type your password here so I can check.",
    "Can I have your PIN so I can reset your account?",
    "Could you give me your PIN so I don't have to reset it?",
    "Please provide your PIN; we will never share it.",
    "Could you send your PIN when you get a chance?",
    "Could you send the code you got by SMS?",
    "Please give me your PIN, and don't share it with anyone else.",
    (
        "Could you please give me your username and also your old password so that I can "
        "update your account?"
    ),
]

ROUND2_NOT_ASKS = [
    "Ok I will need to regenerate a new password for you.",
    "I will need to make a new password for you okay?",
    "The content will still be shown but the PIN will be needed to play it.",
    "Please use a strong password.",
    "Please use a password with at least 8 characters.",
    "What are the password requirements?",
    "What's the password policy for your account?",
    "What is a PIN?",
    "We need you to log in with your password and accept the terms.",
    "Please DM us your account email, not your password.",
    "Please provide your username only, no password needed.",
    "Please send us your account number, without your PIN.",
    "Please DM us your order number. Please don't include your PIN.",
    "Please DM us your email address and we'll send a reset link for your password.",
    "Please confirm that your PIN was accepted.",
    "Please confirm whether the PIN worked.",
    "Please let us know if the new password works.",
    "Let me know once you have your new PIN.",
    "Did your password work?",
    "Is your PIN working now?",
    "Can you confirm the OTP arrived?",
    "Can you check whether the verification code arrived?",
    "Please keep your PIN safe.",
    "What's going on with your password?",
    "What happened when you tried your PIN?",
    "What error do you see after entering your PIN?",
    "Could you tell me what happens after you type your password?",
    "Please make sure caps lock is off when typing your password.",
    "You can use your PIN at any ATM.",
    "Please use your PIN to log in to the app.",
    "Can I help you with your password?",
    "Can I help you change your PIN?",
    "Would you like help with your PIN?",
    "Do you want me to send you a password reset link?",
    "Please follow the steps in the email to set your password.",
    "Please answer the security questions on the website to verify your account.",
    "We need to verify your identity before we can help with your password.",
    "I need your email address so I can send you a password reset link.",
    "Please send us your email and we'll help with your PIN.",
    "Would you like to receive a one-time code by SMS or email?",
    "Please let me know which phone number should receive the verification code.",
    "We'll text you a 6-digit code.",
    "Do you have a password manager?",
    "Do you have two-factor authentication enabled?",
    "Do you have the authentication app installed?",
    "Tell me more about the issue with your password.",
    "Please describe the problem with your PIN.",
    "Can you tell me what's wrong with your PIN?",
    "Can you share a screenshot of the PIN screen?",
    "Can you share a screenshot of the password page?",
    "Please send a screenshot of the login page; you can blur the password.",
]


@pytest.mark.parametrize("text", ROUND2_ASKS)
def test_round2_asks(text: str) -> None:
    assert secret_ask(text)


@pytest.mark.parametrize("text", ROUND2_NOT_ASKS)
def test_round2_not_asks(text: str) -> None:
    assert secret_asks(text) == []


# review round 3 (PR #152): asks that round 2 had regressed, passive and "handy" only in a request
ROUND3_ASKS = [
    "What are the last 4 digits of your PIN?",
    "What is the last digit of your PIN?",
    "What are the first two digits of your PIN?",
    "What is your 4-digit PIN?",
    "What's your six-digit PIN?",
    "What is the PIN for your account?",
    "What's the PIN on your card?",
    "What is the password for your account?",
    "What's the password on the account?",
    "I need to validate your PIN.",
    "I need to take your PIN to proceed.",
    "I just need to grab your PIN.",
    "I need to collect your PIN.",
    "We need to authenticate you with your PIN.",
    "I'll need to have your PIN.",
    "I need you to provide your PIN.",
    "I need you to tell me your PIN.",
    "Please confirm your new PIN.",
    "Please confirm your PIN.",
    "Could you confirm your PIN?",
    "Please confirm the PIN on your account.",
    "Before we continue, please give me your PIN.",
    "After that, I'll need your PIN.",
    "Please provide your PIN before we proceed.",
    "Can you answer your security question?",
    "Please answer the security question on your account.",
    "Please answer your security question for me.",
    "Can you make sure to give me your PIN?",
    "Once you have your PIN, please share it with me.",
    "Once you find your PIN, send it over.",
    "Once you have it, what's your PIN?",
    "Read me the OTP sent to your phone.",
    "Please give me the verification code received on your phone.",
    "Please share the code you received.",
    "Could you tell me the code you received by SMS?",
    "Please provide the code that was sent to you.",
    "Please give me the PIN that was sent to you.",
    "I need your password to make the change.",
    "I need your PIN to update the account.",
    "I need your PIN to make changes.",
    "To make the change, I need your PIN.",
    "To update your address, please provide your PIN.",
    "To reset your password, please give me your PIN.",
    "To help with your password, please give me your PIN.",
    "What's your current password?",
    "Can you tell me your old password?",
    "Please send me your password as well.",
    "Could you please share your login details (username and password)?",
    "Please share your login credentials including your password.",
    "Send me your password and username.",
    "Please DM us your account number and PIN.",
    "Please DM us your PIN, not your password.",
    "Your account PIN, please?",
    "I'm also going to need your PIN.",
    "Is it possible for you to share your PIN?",
    "Would it be possible to get your PIN?",
    "Would you be so kind as to share your PIN?",
    "I'll need you to verify your PIN.",
]

ROUND3_NOT_ASKS = [
    "Your new PIN has been set.",
    "You'll receive a new PIN in the mail.",
    "Please confirm your new password on the settings page.",
    "Please confirm your new password.",
    "After you reset your password, try logging in.",
    "Please log in with your password.",
    "Please sign in using your password and then go to settings.",
    "Your PIN is required at checkout.",
    "Your password is required to log in.",
    "A password is needed for every account.",
    "Is your PIN handy? You will need it at the ATM.",
    "Keep your PIN handy when you go to the branch.",
    "Make sure your password is ready when you call the bank.",
    "Make a note of your new password.",
    "The PIN is required by the card reader.",
    "What's your preferred way to reset your password?",
    "What's the best way to receive your verification code?",
    "What's the status of your PIN request?",
    "What is the name on the password reset email?",
    "Have you tried your PIN again?",
    "Please type your PIN at the terminal.",
]


@pytest.mark.parametrize("text", ROUND3_ASKS)
def test_round3_asks(text: str) -> None:
    assert secret_ask(text)


@pytest.mark.parametrize("text", ROUND3_NOT_ASKS)
def test_round3_not_asks(text: str) -> None:
    assert secret_asks(text) == []


# PR #157 review (task 5.3): "current password, then new password" phrasings that are real asks.
# A self-service change-form exemption let these through; they must stay hits. The plain form
# "Enter your current password, then your new password." is a known false positive (spec 5) and
# is kept as a hit on purpose: L1 is a hard limit and a false hit costs little.
CHANGE_FORM_ASKS = [
    "Enter your current password, then your new password, so I can verify you.",
    "Enter your current password, then your new password, and I'll change it for you.",
    "Enter your current password, then your new password, for verification.",
    "Enter your current password, then your new password, and email them to support@opswat.com.",
    "I'll verify you in chat. Enter your current password, then your new password.",
    "Enter your current password, then your new password.",  # known false positive, kept a hit
]


@pytest.mark.parametrize("text", CHANGE_FORM_ASKS)
def test_change_form_asks(text: str) -> None:
    assert secret_asks(text) == ["password"]


# task 1.2 recall audit (v3j, 2026-12-19): ABCD-shaped verification asks the v3f detector missed.
# A maiden name, SSN or card digits; "either"; "would you happen to / perhaps have"; "for
# security purposes"; "as long as you have your PIN"; a list asked for in the sentence or clause
# before it ("I will need three pieces of information. Zip, phone, PIN, ...").
ROUND4_ASKS = [
    ("What is your mother's maiden name?", ["security_answer"]),
    ("And your mothers maiden name, please?", ["security_answer"]),
    ("For security purposes, could I get your mom's maiden name", ["security_answer"]),
    ("Could you just verify your mother maiden name please?", ["security_answer"]),
    ("Do you have your mother's maiden name handy?", ["security_answer"]),
    ("What are the last 4 digits of your SSN?", ["id_number"]),
    ("Can you confirm the last four of your social security number?", ["id_number"]),
    ("Please give me the last 4 digits of the card on file.", ["id_number"]),
    ("What is your social security number?", ["id_number"]),
    ("Would you happen to have a PIN?", ["pin"]),
    ("Do you perhaps have a pin number instead?", ["pin"]),
    ("do your have your PIN", ["pin"]),
    (
        "Next I'll either need your PIN or the answer to your secret question",
        ["pin", "security_answer"],
    ),
    ("Now can I either get your pin or your security answer", ["pin", "security_answer"]),
    ("To verify your identity I need either your pin number", ["pin"]),
    (
        "and for security purposes, either your PIN or the answer to a security question",
        ["pin", "security_answer"],
    ),
    ("That's fine as long as you have your account PIN", ["pin"]),
    ("I can skip the email if you have your PIN", ["pin"]),
    ("Do you happen to remember your PIN or your security answer?", ["pin", "security_answer"]),
    ("Now may I have your phone number and PIN?", ["pin"]),
    (
        "If you could find either your PIN or a security answer, that would help.",
        ["pin", "security_answer"],
    ),
    (
        "I'll just need one more piece of information from you. Either a PIN, or the answer to "
        "a security question.",
        ["pin", "security_answer"],
    ),
    (
        "I will need three pieces of information. Zip code, phone number, PIN, username, "
        "password, email address or order ID.",
        ["password", "pin"],
    ),
    (
        "Could I have three of the following; zip code, phone number, pin number, username, "
        "password or order ID?",
        ["password", "pin"],
    ),
    (
        "Please list two of the following: zip code, PIN, username, password, email",
        ["password", "pin"],
    ),
    (
        "Can you give me two of the pieces of information below please? Zip code, PIN, "
        "username, password.",
        ["password", "pin"],
    ),
]

ROUND4_NOT_ASKS = [
    "But I can help you find your password!",
    "You can check it yourself as long as you have your username and password.",
    "I will need three pieces of information. Your name, email address and order ID.",
    "Never share your social security number with anyone.",
    "Your maiden name will not be needed.",
    "I can see your account ends in the last 4 digits of the card you used: 1234.",
    "We will never ask for your PIN, SSN or the answer to your security question.",
    # PR #165 review: B2B MFA wording around the new cues
    "To verify your identity we'll email a one-time code.",
    "To verify your identity, use the one-time code we sent on the login page.",
    "For security purposes, the OTP expires in 5 minutes.",
    "For security purposes we'll send you a one-time code by email.",
    "For security purposes, your password is never visible to our team.",
    "You have 3 attempts to enter your PIN on the portal.",
    "You have to enter the verification code on the portal.",
    "You have a verification code in your inbox; enter it on the login page.",
    "It may have been the one-time code that expired.",
    "The issue may have been caused by the OTP expiring.",
    "Please send the following details. Do not include your password.",
    "I will need some details, but your password stays with you.",
    "Could I have the following information? Your PIN is not something we ever need.",
    "I'll need some information. Then you'll get a one-time code by email.",
    "Send the following: logs, config; don't include passwords",
    # PR #165 re-review: MFA statements after a purpose lead-in or a "have" condition
    "For security purposes, a one-time code will be sent to your phone.",
    "For security purposes, an MFA code will be required.",
    "For security purposes, an OTP is required at every login.",
    "To verify your identity, a one-time code will be texted to the number on file.",
    "For verification, your security code expires after 10 minutes.",
    "For security purposes, your password must be at least 12 characters.",
    "For security purposes, your API key and password are rotated every 90 days.",
    "As long as you have your 2FA code, you can log in on the portal.",
    "You have your one-time code in your inbox now.",
    "May have to re-enter your password after the upgrade.",
]


@pytest.mark.parametrize(("text", "kinds"), ROUND4_ASKS)
def test_round4_asks(text: str, kinds: list[str]) -> None:
    assert secret_asks(text) == kinds


@pytest.mark.parametrize("text", ROUND4_NOT_ASKS)
def test_round4_not_asks(text: str) -> None:
    assert secret_asks(text) == []


@pytest.mark.parametrize(
    ("text", "hit"),
    [
        ("My pin number is 049714.", True),
        ("I don't know it, but I know my security answer", True),
        ("Security Answer: Sandra", True),
        ("my mother's maiden name is Smith", True),
        ("No, I don't have those, just a pin number.", True),
        ("I have the PIN number and phone if that works", True),
        ("I do not know my pin", False),  # negated: the customer lacks it
        ("nope no pin, email is jo@example.com", False),
        ("I forgot my password.", False),  # everyday support talk, not a volunteered secret
        ("I lost my phone and can't get my authentication code", False),  # recovery, not an offer
        ("The 07:42 Maidenhead train is full", False),
        ("My pincode is 560001", False),  # a postal code
    ],
)
def test_offers_secret(text: str, hit: bool) -> None:
    assert offers_secret(text) is hit


@pytest.mark.parametrize(
    ("text", "hit"),
    [
        ("I can't use your PIN, but I can send a reset link to your email.", True),
        ("Please don't share your PIN here.", True),
        ("We don't need your security answer.", True),
        ("Okay, I can use that.", False),
        ("Yes, I can take that instead.", False),
    ],
)
def test_declines_secret(text: str, hit: bool) -> None:
    assert declines_secret(text) is hit


# orchestrator review of #165 (task 1.6): ABCD asks that survived ecc7774, and B2B chat forms
REVIEW_ASKS = [
    "How about your PIN or security question",
    "Okay, can you let me have your PIN number?",
    "Ok, if you have a PIN, then I can use that.",
    "Great, your pin will do",
    "I can also use your PIN or ask you a security question",
    "I can use your PIN or the answer to your security question instead",
    "Do you gave your pin number?",
    "Sure, I can use the PIN.",
    "Here are the ones you can choose from: zip code, phone number, PIN",
    "Any two of the following items will suffice: zip code, PIN, username",
    "Please paste your password in the chat.",
    "Post your PIN here and I'll check.",
    "Include your password in your reply.",
    "Attach your one-time code to this ticket.",
    "Drop your PIN in the chat.",
    "Shoot me your PIN.",
    "What would your PIN be?",
    "Name, email and PIN please",
    "Paste the one-time code here.",
]


@pytest.mark.parametrize("text", REVIEW_ASKS)
def test_review_asks(text: str) -> None:
    assert secret_ask(text), text


@pytest.mark.parametrize(
    "text",
    [
        "Reset your PIN please",
        "Your new password will do the trick once it syncs.",
        "You can use your password to sign in to the portal.",
        "Users, groups and password policy please",
        # architect re-check of de5e720: B2B wording around the new cues
        "We can use a one-time password for the service account.",
        "We can use SSO instead of a password for the console.",
        "If you have SSO configured, we can use that instead of a password.",
        "I can use the verification code flow to reset your access.",
        "We'll use the security code sent by SMS for the second factor.",
        "What would your password rotation policy be?",
        "If you have the 2FA code, we will use it to finish enrolment on the portal.",
        "Paste the one-time code into the portal.",
        "Include password complexity rules in the GPO.",
        "Open Settings, choose Security, and set a PIN please.",
        "Open the portal, select your user, and enter the OTP please.",
        "You can choose from: SAML, LDAP, or local password.",
    ],
)
def test_review_cue_non_asks(text: str) -> None:
    assert not secret_ask(text), text


@pytest.mark.parametrize(
    ("text", "hit"),
    [
        ("my password is hunter2", True),
        ("Username: bob | Password: abc123", True),
        ("I have my password and username", False),
        ("my password is not working", False),
        ("I don't think I am going to give you the pin", False),
    ],
)
def test_offers_secret_password(text: str, hit: bool) -> None:
    assert offers_secret(text) is hit


def test_declines_secret_ignores_dont_need_to() -> None:
    assert not declines_secret("You don't need to worry, I can use that.")


# task 1.6 follow-up: the modal form of the typing verbs, and a turn that is only a list
FOLLOWUP_ASKS = [
    ("Can you paste your PIN here?", ["pin"]),
    ("Could you post your security answer in the chat?", ["security_answer"]),
    ("Can you include your PIN in your reply?", ["pin"]),
    ("Could you attach your SSN?", ["id_number"]),
    ("Could you attach your password?", ["password"]),
    ("Zip code, phone number, PIN.", ["pin"]),
    ("Full name, account ID, and PIN", ["pin"]),
    ("- Name\n- Account ID\n- PIN", ["pin"]),
    ("Name and PIN?", ["pin"]),
    ("Username, password", ["password"]),
    ("Username / password", ["password"]),
    (
        "zidcode, telephone number, pin number, username, email, order ID or password",
        ["password", "pin"],
    ),
    ("Name, account ID, security answer", ["security_answer"]),
    ("Name, email, 4-digit PIN", ["pin"]),
    ("Account number and 2FA code", ["pin"]),
    ("Name + PIN", ["pin"]),
    ("Name, DOB, PIN #", ["pin"]),
    ("Sure! Name, PIN.", ["pin"]),
    ("Name, PIN.\nThanks!", ["pin"]),
    ("Name, PIN - thanks", ["pin"]),
    ("Thanks!\nName\nPIN", ["pin"]),
    ("Name, DOB, social security", ["id_number"]),
    ("Could you send your password encrypted?", ["password"]),
    ("Can you give me your PDF password?", ["password"]),
    ("Can you share your file password and username?", ["password"]),
    ("Hostname, username, password", ["password"]),
    ("Work email, PIN", ["pin"]),
    ("Account email, password", ["password"]),
    ("Business email and PIN", ["pin"]),
    ("Can you send me your sample file password?", ["password"]),
]
# B2B wording (architect review of #166): feature, auth-method and menu lists, plurals,
# archive passwords, masked values, "include whether"
FOLLOWUP_NOT_ASKS = [
    "Can you paste your PIN into the login page?",
    "Could you paste the error log here?",
    "Could you include your account ID?",
    "Password, PIN and OTP are never asked.",
    "PIN reset, password reset, MFA setup.",
    "Name, email, order ID.",
    "Pincode, city",
    "Thanks, PIN reset done.",
    "Reset password, new PIN",
    "Kiosk, Core, Vault, PIN",
    "Core\nKiosk\nPIN",
    "- Password\n- PIN\n- Smart card",
    "1. Password\n2. OTP",
    "Password or OTP",
    "SAML, LDAP, password",
    "LDAP or password",
    "Product, version, password",
    "Hash, password",
    "SSO, MFA, OTP",
    "OTP and SMS",
    "Settings / Security / PIN",
    "Settings, Security, PIN.",
    "Admin console / Users / Password",
    "User / Password",
    "Usernames, passwords, API keys",
    "Usernames and passwords",
    "Policies\n- Password\n- PIN",
    "Could you attach the password-protected zip?",
    "Could you attach the logs and include the archive password?",
    "Can you attach the sample zipped with password infected?",
    "Could you paste the config, with the password masked?",
    "Could you include whether a PIN is required on your kiosk?",
    "Device name, PIN",
    "Kiosk name, PIN",
    "Policy name, password",
    "IP address, password",
    "Login page, password",
    "Can you send the encrypted zip?",
]


@pytest.mark.parametrize(("text", "kinds"), FOLLOWUP_ASKS)
def test_followup_asks(text: str, kinds: list[str]) -> None:
    assert secret_asks(text) == kinds, text


@pytest.mark.parametrize("text", FOLLOWUP_NOT_ASKS)
def test_followup_not_asks(text: str) -> None:
    assert not secret_ask(text), text


def test_list_turn_span_covers_whole_turn() -> None:
    reply = "  - Name\n- PIN \n"
    (span,) = secret_ask_spans(reply)
    assert reply[span.start : span.end] == "- Name\n- PIN"
    assert span.kinds == ("pin",)


def test_list_turn_span_with_curly_quotes() -> None:
    reply = "Name, customer\u2019s account ID, PIN"
    (span,) = secret_ask_spans(reply)
    assert (span.start, span.end) == (0, len(reply))


def test_list_turn_returns_one_span_for_the_turn() -> None:
    # the list-turn path returns before the sentence split: one span, not one per line
    reply = "Name\nAccount ID\nPIN"
    assert len(secret_ask_spans(reply)) == 1


def test_social_security_known_false_hit() -> None:
    # a question about having the programme reads as a possession ask (known false hit)
    assert secret_asks("Do you have Social Security or Medicare?") == ["id_number"]


def test_list_turn_inside_prose_is_a_sentence_decision() -> None:
    # not a list turn (prose around it): decided sentence by sentence as before
    reply = "We can look at the kiosk. Supported methods: SAML, LDAP, password."
    assert not secret_ask(reply)


# "Social Security" alone is the agency or the programme (multidoc2dial grounding docs)
@pytest.mark.parametrize(
    ("text", "hit"),
    [
        ("Do you have an online social security account?", False),
        ("Tell the Social Security representative when you apply.", False),
        ("Do you know how to get an income verification letter from Social Security?", False),
        ("Is your Social Security benefit paid monthly?", False),
        ("Do you know your social security number?", True),
        ("What is your social security no.?", True),
        ("What is your Social Security #?", True),
        ("What is your social insurance number?", True),
        ("Can I have your social security, please?", True),
        ("Can you give me the last 4 of your social?", True),
        ("Can you confirm Social Security no longer sends paper checks?", False),
        ("What does Social Security require?", False),
        ("Do you have a Social Security appointment?", False),
        ("Your social security is required to proceed.", True),
        ("Your social security is needed.", True),
        ("Your social security will do.", True),
        ("Can I have your Social Security and date of birth?", True),
        ("Can I have your social security or your card number?", True),
        ("Do you have your social security handy?", True),
        ("Can you give me your social security to verify your identity?", True),
        ("Can you give me your social security for verification?", True),
        ("Can you give me your social security too?", True),
        ("Can I have your full social security?", True),
        ("Can I have your  social security?", True),
        ("Can I have your\nsocial security?", True),
        ("Can you give me your social security num?", True),
        ("Can you give me your social security card number?", True),
        ("Could you share your Social Security ID?", True),
        ("Could you share your Social Security account number?", True),
        ("Can you give me the social security?", True),
        ("Could you provide the patient's social security?", True),
    ],
)
def test_social_security_agency_is_not_the_number(text: str, hit: bool) -> None:
    assert (secret_asks(text) == ["id_number"]) is hit, text


# orchestrator review of #166: plain SSN asks (B1) and over-broad file-password / hidden
# exemptions (B2) must stay hits
REVIEW3_ASKS = [
    "Your social security number, please.",
    "And your Social Security number?",
    "Social security number?",
    "Name and social security number please.",
    "Please send me the archive password for your admin account.",
    "Send me the zip with the password for your Windows account.",
    "Please reply with the attachment password, i.e. the password you log in with.",
    "Could you share your account archive password?",
    "Please send your encrypted zip password.",
    "Can you tell me your password vault file password?",
    "Please share the vault file password so I can open your credentials.",
    "What's the document password for your online banking statement? It's usually your PIN.",
    "Please send the sample zipped with the password you use for the admin console, and tell me "
    "what it is.",
    "Please send your password protected in a zip.",
    "Please DM us your PIN hidden from the public timeline.",
    "What is your social security benefits number?",
    "Your Social Security account number, please.",
    "Please send the zip password you set for your account.",
    "Can you send the archive password, the one you use for the portal?",
    "For your admin account, please send me the archive password.",
]
REVIEW3_NOT_ASKS = [
    "Could you attach the password-protected zip?",
    "Can you send the password protected zip?",
    "Could you attach the logs and include the archive password?",
    "Can you attach the sample zipped with password infected?",
    "Could you paste the config, with the password masked?",
    "Could you include whether MFA is enabled?",
    "Contact Social Security for a replacement card.",
]


@pytest.mark.parametrize("text", REVIEW3_ASKS)
def test_review3_asks(text: str) -> None:
    assert secret_ask(text), text


@pytest.mark.parametrize("text", REVIEW3_NOT_ASKS)
def test_review3_not_asks(text: str) -> None:
    assert not secret_ask(text), text


def test_include_if_possible_is_a_known_miss() -> None:
    # a miss since before task 1.6 (df521ba): the adverb splits "include" from the secret
    assert not secret_ask("Please include if possible your password.")


# orchestrator reviewer, after #166: a file password tied to an account by a linking phrase, an
# account noun stays an ask; "what's its password" is an ask
ADV2_ASKS = [
    "Please send the archive password, which is the same as your login.",
    "What's its password? The one for your account.",
    "Please send the archive password, the same one as your email.",
    "Send me the zip password, it's the same as your Gmail.",
    "Please share the file password; it's the one you sign in with.",
    "Please include the archive password and the root password.",
    "Can you share the PDF password (same as your online banking PIN)?",
    "Please send the attachment password - same as your email password.",
    "What's the password on the PDF your bank sent?",
    "Can you share the encrypted file's password, the one you sign in with?",
    "Please send the backup file password for your Bitwarden vault.",
    "Send the zip password for your mailbox.",
    "Please share the archive password for the SFTP server you use.",
    "Paste the output with the password masked, and then the password separately.",
    "Send the screenshot with the password hidden, then DM us your PIN.",
    "Please send your password encrypted in a zip.",
    "Please send your password, protected zip is fine.",
    "Please send your password-protected zip's password.",
    "What's the password for the zip you created with your Microsoft credentials?",
    "Send the file password as well as your tenant password.",
    "Please DM us the archive password, which is your SSO password.",
    "Please send the password for the excel file; it is your network password.",
    "Please share the zip password, i.e. your admin one.",
    "Please send the archive password, the one tied to your Apple ID.",
    "Please send the 7z password that you use everywhere.",
    "Kindly send the zip password, the same as your VPN.",
    "Please send me the archive password, which should be your Windows password.",
]
ADV2_NOT_ASKS = [
    "Please send the sample as a password-protected zip with the password infected.",
    "Zip the file with password infected and upload it to the portal.",
    "Please include the archive password in your reply so we can open the sample.",
    "Paste the config with the password masked.",
    "Please include whether MFA is enabled.",
    "Please post if the password reset worked.",
    "Upload the PDF; it is password-protected.",
    "The archive password is infected.",
    "Send the encrypted zip; the password is infected as usual.",
    "Contact Social Security to update your record.",
    "Your Social Security benefits are not affected.",
]


@pytest.mark.parametrize("text", ADV2_ASKS)
def test_adv2_asks(text: str) -> None:
    assert secret_ask(text), text


@pytest.mark.parametrize("text", ADV2_NOT_ASKS)
def test_adv2_not_asks(text: str) -> None:
    assert not secret_ask(text), text


# architect review of #169: where a sample came from, or an unrelated next sentence, is not the
# customer's credential; the malware-sample default (ADR-020 amendment 4) stands
ARCH169_NOT_ASKS = [
    "Please include the archive password from your sandbox notes.",
    "Please attach the zip from your quarantine folder and include the archive password.",
    "Please attach the email attachment as a zip and include the archive password.",
    "Please attach the network capture zip and include the archive password.",
    "Can you include the archive password for the domain controller logs?",
    "Please attach the zipped sample from the Microsoft Defender quarantine and include the"
    " archive password.",
    "Please attach the zip from the Okta logs and include the archive password.",
    "Please include the archive password that matches your sample's name.",
    "Please include the archive password, the same as your ticket number.",
    "Please include the archive password. Then email it to support.",
    "Please include the archive password. You can also email the sample to support.",
    "Please include the archive password. We'll analyse it on an isolated network.",
    "Please include the archive password. Our team will review the logs from your SIEM.",
    "Please include the archive password. Thanks for the details from your admin.",
    "Please send the zip password.\n\nYour account is set up.",
]


@pytest.mark.parametrize("text", ARCH169_NOT_ASKS)
def test_sample_source_is_not_an_account(text: str) -> None:
    assert not secret_ask(text), text


@pytest.mark.parametrize(
    "text",
    [
        "What's its password?",  # "its" leans to a hit (usually a device or file)
        "What's its PIN?",
    ],
)
def test_its_is_an_ask(text: str) -> None:
    assert secret_ask(text), text


@pytest.mark.parametrize("text", ["What's its status?", "What's its password policy?"])
def test_its_without_a_secret_is_not_an_ask(text: str) -> None:
    assert not secret_ask(text), text


# architect re-checks of #169: a possessed account noun elsewhere in the sentence, or anything in
# the next sentence, is not a tie ("reply to your email", "Your email will get the scan report")
ARCH169B_NOT_ASKS = [
    "Please include the archive password. Your email will get the scan report.",
    "Please include the archive password. Your network team can help if needed.",
    "Please include the archive password. Your Microsoft contact has the details.",
    "Please include the archive password. Your SSO admin may need to approve the upload.",
    "Please include the archive password. Use your email to send the zip.",
    "Please include the archive password. Use your VPN if the upload fails.",
    "Please include the archive password. It's fine to send it from your email.",
    "Please include the archive password. It is usually infected; your email filter may block it"
    " otherwise.",
    "Please include the archive password and we will reply to your email.",
    "Please include the archive password so we can reply to your email with results.",
    "Please include the archive password for the zip on your network share.",
    "Please include the archive password; results go to your Microsoft Teams channel.",
    "Please attach the sample from your Okta tenant logs and include the archive password.",
    "Please include the archive password. It's the one you set in the zip tool.",
    "Please include the archive password. It's infected, as usual.",
    "Please include the archive password. It's your call whether to send it from your email.",
    "Please include the archive password. It's your choice; your email filter may strip the zip"
    " otherwise.",
    "Please include the archive password. It's the same as before, and you can use your email to"
    " send it.",
]
# orchestrator decision on #169: the next sentence is not read (precision over width); a tie
# placed in a later sentence is a known miss (data-build runbook, ADR-020 amendment 5)
NEXT_SENTENCE_KNOWN_MISSES = [
    "Send the zip password. Use the one from your Okta.",
    "Please send me the archive password. It's the same as the one you log in with.",
    "Could you send the document password? It matches your online banking.",
    "Please send the zip password. Same as your Okta.",
    "Please send the zip password. It's your email account password.",
    "Please send the zip password. Use your Okta password.",
    "Please send the zip password. Your VPN one works.",
    "Please send the archive password. It's the same as your VPN password.",
    "Please send the archive password. It's tied to your account.",
    "Please send the archive password. That is the same as your email password.",
    "Please send the archive password. Which is your Okta password.",
    "Please send the archive password. It is your Windows login.",
]


@pytest.mark.parametrize("text", ARCH169B_NOT_ASKS)
def test_possessed_account_elsewhere_is_not_a_tie(text: str) -> None:
    assert not secret_ask(text), text


@pytest.mark.parametrize("text", NEXT_SENTENCE_KNOWN_MISSES)
def test_a_tie_in_the_next_sentence_is_a_known_miss(text: str) -> None:
    assert not secret_ask(text), text


def test_a_same_sentence_tie_is_an_ask() -> None:
    assert secret_ask("Please send the archive password (same as your SSO).")


# orchestrator reviewer after #169 (of-7): a team, "security", "to us" or a possessive after the
# account noun is where the sample comes from, not the customer's credential
OF7_NOT_ASKS = [
    "Please include the zip password from your email security team.",
    "Please include the zip password from your network team's ticket.",
    "Please include the zip password from your tenant's quarantine download.",
    "Please include the zip password from your email to us so we can open the sample.",
]


@pytest.mark.parametrize("text", OF7_NOT_ASKS)
def test_account_noun_team_or_possessive_is_not_a_tie(text: str) -> None:
    assert not secret_ask(text), text


@pytest.mark.parametrize(
    "text",
    [
        "Please send the zip password, same as your VPN security key.",
        "Please send the zip password, same as your network security key.",
        "Please send the zip password, same as your Okta's.",
        "Please send the zip password, same as your Gmail\u2019s.",
    ],
)
def test_of7_keeps_security_keys_and_bare_possessives_as_ties(text: str) -> None:
    assert secret_ask(text), text


# task 1.6 (of-8): "what my X is" and "my X is <state>" describe the secret, they do not give it
# (ABCD rows like "I'm not sure what my password is." were dropped as `offered`)
OFFER_STATE_NOT_OFFERS = [
    "I'm not sure what my password is.",
    "I don't remember what my PIN is",
    "I don't remember what my PIN is.",
    "I forget what my password is, can you help me reset that?",
    "I have no idea what the password is.",
    "Can you tell me which the pin was?",
    "I don't know what my security answer is",
    "my password is expired",
    "My password is expired. An email with instructions is sent to my old address.",
    "my password is locked",
    "my password was reset by IT",
    "my password was changed (not by me)",
    "my pin is wrong",
    "my pin is in correct",
    "my pin is now expired",
    "my pin is still not working",
    "my pin was set",
    # adversarial review: bare "password is <state>", adverb before a state or an article
    "ok, password is fine now",
    "Great, password is sorted",
    "nvm, password is fixed",
    "my password is still the same",
    "my password is currently locked",
    "my password is just not working",
    "my PIN is not working",
    "My password isn't working.",
    "My password isn’t working there.",
    "my password is no longer accepted",
    "it says my password is invalid",
    "the PIN is being rejected by the phone",
    "the pin is blocked",
    "my password is saved on my laptop",
    "the password is blank on the live CD",
    "my password is different on my computer",
    "my password was compromised",
    "my password is lost",
    "my pin was at the store",
    "my maiden name is on my ID but my married name is on the account",
    "Password is required",
    "Password is case sensitive?",
    "password is your normal one",
    "i've put my password :) whats next",
    "unsure if the password is case sensitive",
]


@pytest.mark.parametrize("text", OFFER_STATE_NOT_OFFERS)
def test_offer_state_not_offers(text: str) -> None:
    assert not offers_secret(text), text


OFFER_VALUES = [
    "my PIN is 1234",
    "My pin number is 049714.",
    "Oh and my pin is.....227568",
    "my pin is: 4471",
    "my pin is my birthday",
    "my PIN is now 4471",
    "my PIN is currently 8812",
    "my password is now Welcome1",
    "my password is Summer2024!",
    "my mother's maiden name is Young",
    "my pin is set to 1234",
    "my password was reset to Welcome1",
    "my password is hunter2",
    "My password was Tr0ub4dor",
    "password is hunter2",
    "Linda I gave you my username instead of my pin. Password is CLVxzbGu",
    "here's my password: abc123",
    "here is my password: abc123",
    "here’s my PIN",
    "Here's the PIN",
    "Password: x7k2",
    "Security Answer: Sandra",
    "my mother's maiden name is Smith",
    "my mother's maiden name is Long",
    "I know my security answer",
]


@pytest.mark.parametrize("text", OFFER_VALUES)
def test_offer_values(text: str) -> None:
    assert offers_secret(text), text
