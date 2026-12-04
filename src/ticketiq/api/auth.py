"""Verify Supabase access tokens. The server holds no secret: it checks signatures with the
project's public keys.

    python -m ticketiq.api.auth     # check that the configured project publishes usable keys
"""

import os
import sys
from dataclasses import dataclass
from pathlib import Path

import jwt

from ticketiq.core.settings import Settings, load_env_file

# Asymmetric only. Accepting HS256 would mean holding the project's signing secret.
ALGORITHMS = ["ES256", "RS256"]


class InvalidToken(Exception):
    """The caller's token must not be trusted."""


class KeysUnavailable(Exception):
    """The public keys could not be fetched, so no token can be judged."""


@dataclass(frozen=True)
class User:
    id: str


class TokenVerifier:
    def __init__(self, supabase_url: str, keys=None) -> None:
        self.issuer = f"{supabase_url}/auth/v1"
        self.keys = keys or jwt.PyJWKClient(
            f"{self.issuer}/.well-known/jwks.json", cache_keys=True, lifespan=600, timeout=5
        )

    def verify(self, token: str) -> User:
        try:
            key = self.keys.get_signing_key_from_jwt(token).key
            claims = jwt.decode(
                token,
                key,
                algorithms=ALGORITHMS,
                audience="authenticated",
                issuer=self.issuer,
                options={"require": ["exp", "sub", "aud", "iss"]},
                leeway=10,
            )
        except jwt.PyJWKClientConnectionError as error:
            raise KeysUnavailable from error
        except jwt.PyJWTError as error:
            raise InvalidToken(type(error).__name__) from error
        if claims.get("role") != "authenticated" or claims.get("is_anonymous"):
            raise InvalidToken("not a signed-in user")
        if not 0 < len(str(claims["sub"])) <= 36:
            raise InvalidToken("unexpected user id")
        return User(id=str(claims["sub"]))


def main() -> None:
    load_env_file(Path(".env"), os.environ)
    settings = Settings.from_env()
    if not settings.accounts:
        sys.exit("set TICKETIQ_SUPABASE_URL and TICKETIQ_SUPABASE_KEY (see docs/sign-in.md)")
    verifier = TokenVerifier(settings.supabase_url)
    try:
        keys = verifier.keys.get_signing_keys()
    except jwt.PyJWTError as error:
        sys.exit(
            f"no usable signing keys: {error}\nIn Supabase, open the project's JWT Keys "
            "settings and use an asymmetric (ECC or RSA) signing key."
        )
    print(f"sign-in keys: {len(keys)} found for {settings.supabase_url}")


if __name__ == "__main__":
    main()
