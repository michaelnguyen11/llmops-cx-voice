"""Secret-ask L1 check (task 4.1, spec 5; owner rule 2026-12-16: never ask for a PIN or password).

Texts are written for the test (shaped like ABCD, Twitter and Ubuntu agent turns), not copied rows.
"""

from __future__ import annotations

import pytest

from cx_voice.eval.secret_ask import KINDS, secret_ask, secret_asks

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
    assert KINDS == ("password", "pin", "security_answer")
    assert secret_asks("What are your PIN and your password?") == ["password", "pin"]
