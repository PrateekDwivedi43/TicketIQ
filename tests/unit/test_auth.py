"""Token verification with keys generated here, and the settings that guard the keys."""

import time
from types import SimpleNamespace

import jwt
import pytest
from cryptography.hazmat.primitives.asymmetric import ec

from ticketiq.api.auth import InvalidToken, KeysUnavailable, TokenVerifier
from ticketiq.core.settings import Settings

URL = "https://ref.supabase.co"
KEY = ec.generate_private_key(ec.SECP256R1())


class Keys:
    """Stands in for the project's published key set."""

    def __init__(self, public_key=None, error=None):
        self.public_key, self.error = public_key or KEY.public_key(), error

    def get_signing_key_from_jwt(self, token):
        if self.error:
            raise self.error
        return SimpleNamespace(key=self.public_key)


def token(key=KEY, algorithm="ES256", drop=(), **changes) -> str:
    claims = {
        "iss": f"{URL}/auth/v1",
        "aud": "authenticated",
        "role": "authenticated",
        "sub": "11111111-1111-1111-1111-111111111111",
        "exp": int(time.time()) + 600,
        "is_anonymous": False,
        **changes,
    }
    for name in drop:
        del claims[name]
    return jwt.encode(claims, key, algorithm=algorithm)


def test_valid_token_gives_the_user():
    user = TokenVerifier(URL, Keys()).verify(token())
    assert user.id == "11111111-1111-1111-1111-111111111111"


@pytest.mark.parametrize(
    "bad",
    [
        token(exp=int(time.time()) - 60),
        token(iss="https://other.supabase.co/auth/v1"),
        token(aud="anon"),
        token(role="service_role"),
        token(is_anonymous=True),
        token(sub="x" * 37),
        token(drop=["sub"]),
        token(drop=["exp"]),
        token(key=ec.generate_private_key(ec.SECP256R1())),
        token(key="a-shared-secret-of-sufficient-length-1234", algorithm="HS256"),
        token(key=None, algorithm="none"),
        "not-a-token",
    ],
    ids=[
        "expired",
        "issuer",
        "audience",
        "role",
        "anonymous",
        "long-sub",
        "no-sub",
        "no-exp",
        "wrong-key",
        "hs256",
        "unsigned",
        "garbage",
    ],  # fmt: skip
)
def test_untrustworthy_tokens_are_rejected(bad):
    with pytest.raises(InvalidToken):
        TokenVerifier(URL, Keys()).verify(bad)


def test_unreachable_keys_are_not_reported_as_a_bad_token():
    keys = Keys(error=jwt.PyJWKClientConnectionError("down"))
    with pytest.raises(KeysUnavailable):
        TokenVerifier(URL, keys).verify(token())


def settings(**options) -> Settings:
    return Settings(database_url="sqlite://", artifacts_dir=None, nltk_dir=None, **options)


def test_sign_in_settings():
    assert not settings().accounts
    assert settings(supabase_url=URL, supabase_key="sb_publishable_x").accounts
    for options in (
        {"supabase_url": URL},
        {"supabase_key": "sb_publishable_x"},
        {"supabase_url": URL, "supabase_key": "sb_secret_x"},
        {"supabase_url": URL, "supabase_key": "eyJhbGciOiJIUzI1NiJ9.service"},
        {"supabase_url": "http://ref.supabase.co", "supabase_key": "sb_publishable_x"},
    ):
        with pytest.raises(ValueError):
            settings(**options)


def test_sign_in_settings_from_the_environment(monkeypatch):
    monkeypatch.setenv("TICKETIQ_SUPABASE_URL", f" {URL}/ ")
    monkeypatch.setenv("TICKETIQ_SUPABASE_KEY", "sb_publishable_x")
    assert Settings.from_env().supabase_url == URL
