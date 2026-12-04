import pytest

from ticketiq.data import cleaning


def test_support_text_unescapes_newlines_and_redacts_email():
    text = cleaning.clean_support_text("Hi,\\n\\n  mail   me: jo@example.com ")
    assert text == "Hi,\nmail me: <email>"


@pytest.mark.parametrize(
    "body",
    [
        "Dear Customer Support Team,\nThe portal is down.",
        "Hello Customer Support, I hope this message finds you well. The portal is down.",
        "The portal is down.",
    ],
)
def test_strip_greeting(body):
    assert cleaning.strip_greeting(body) == "The portal is down."


def test_strip_greeting_keeps_words_that_only_start_like_a_greeting():
    assert cleaning.strip_greeting("History export fails.") == "History export fails."


def test_issue_text_removes_markup_and_leaky_keys():
    text = cleaning.clean_issue_text("{code:java}run(){code} duplicate of HBASE-42 by x@y.org")
    assert "{code" not in text and "HBASE-42" not in text and "x@y.org" not in text
    assert "run()" in text and "<issue_key>" in text


def test_has_code_detects_stack_traces():
    assert cleaning.has_code("at org.apache.Foo$Bar.run(Foo.java:12)")
    assert not cleaning.has_code("meet me at noon")


def test_normalize_for_matching():
    assert cleaning.normalize_for_matching("  Can't   LOG_in! ") == "can t log in"
