from datetime import UTC, datetime, timedelta
from typing import Any

import jwt
from cryptography.fernet import Fernet, InvalidToken


class SecurityConfigurationError(RuntimeError):
    pass


class InvalidSessionTokenError(ValueError):
    pass


class TokenCipher:
    def __init__(self, key: str | None) -> None:
        if not key:
            raise SecurityConfigurationError("Token encryption is not configured.")
        try:
            self._fernet = Fernet(key.encode())
        except (TypeError, ValueError) as error:
            raise SecurityConfigurationError("Token encryption key is invalid.") from error

    def encrypt(self, value: str) -> str:
        return self._fernet.encrypt(value.encode()).decode()

    def decrypt(self, value: str) -> str:
        try:
            return self._fernet.decrypt(value.encode()).decode()
        except InvalidToken as error:
            raise InvalidSessionTokenError("Stored credential could not be decrypted.") from error


class SessionTokenService:
    issuer = "ai-notes-api"

    def __init__(self, signing_key: str | None, lifetime: timedelta = timedelta(hours=8)) -> None:
        if not signing_key or len(signing_key) < 32:
            raise SecurityConfigurationError("Session signing key is not configured securely.")
        self._signing_key = signing_key
        self._lifetime = lifetime

    def issue(self, user_id: str, session_version: int) -> str:
        now = datetime.now(UTC)
        payload = {
            "sub": user_id,
            "ver": session_version,
            "iss": self.issuer,
            "iat": now,
            "exp": now + self._lifetime,
        }
        return jwt.encode(payload, self._signing_key, algorithm="HS256")

    def decode(self, token: str) -> dict[str, Any]:
        try:
            return jwt.decode(
                token,
                self._signing_key,
                algorithms=["HS256"],
                issuer=self.issuer,
                options={"require": ["sub", "ver", "iat", "exp", "iss"]},
            )
        except jwt.PyJWTError as error:
            raise InvalidSessionTokenError("Session token is invalid or expired.") from error
