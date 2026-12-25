"""Credentials in technical tickets that carry no usual label (task 1.6)."""

from __future__ import annotations

import pytest

from cx_voice.data.redact import SECRET, technical_spans

JWT = "eyJ0eXAiOiJKV1QiLCJhbGciOiJIUzI1NiJ9.eyJmb2xkZXJfaWQiOiIxNDM4In0.c2lnbmF0dXJl"


@pytest.mark.parametrize(
    ("text", "secret"),
    [
        ("_auth=YWRtaW46YWRtaW4xMjM=", "YWRtaW46YWRtaW4xMjM="),
        ("curl -v -u admin:admin123 http://host/x", "admin123"),
        ("curl --user 'joe:s3cret!' http://host/x", "s3cret!"),
        ("<password>deployment123</password>", "deployment123"),
        ("<anonymousPassword>\n{X1fN2SbEo9U=}\n</anonymousPassword>", "{X1fN2SbEo9U=}"),
        (f"upload it to https://files.example.net/public/upload/{JWT}", JWT),
    ],
)
def test_found(text: str, secret: str) -> None:
    found = [text[s.start : s.end] for s in technical_spans(text) if s.entity == SECRET]
    assert found == [secret]


@pytest.mark.parametrize(
    "text",
    [
        "docker run -u 1000:1000 image",
        "curl -u name:password http://host",
        "g++ -pthread a.cc",
        "x -u C:\\temp1",
        "<password>****</password>",
    ],
)
def test_not_a_secret(text: str) -> None:
    assert not [s for s in technical_spans(text) if s.entity == SECRET]
