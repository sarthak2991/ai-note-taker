import logging

from sqlalchemy import select
from sqlalchemy.ext.asyncio import AsyncSession

from ai_notes.core.security import TokenCipher
from ai_notes.db.models import AiProviderCredential, User

logger = logging.getLogger(__name__)

GROQ_PROVIDER = "groq"


class AiCredentialService:
    def __init__(self, *, cipher: TokenCipher) -> None:
        self._cipher = cipher

    async def save_groq_key(self, session: AsyncSession, *, user: User, api_key: str) -> None:
        value = api_key.strip()
        if len(value) < 8:
            raise ValueError("Groq API key is too short.")
        credential = await self._credential(session, user.id)
        if credential is None:
            credential = AiProviderCredential(
                user_id=user.id,
                provider=GROQ_PROVIDER,
                encrypted_api_key=self._cipher.encrypt(value),
            )
            session.add(credential)
        else:
            credential.encrypted_api_key = self._cipher.encrypt(value)
        await session.commit()
        logger.info("Personal Groq credential saved actor_email=%s", user.email.strip().casefold())

    async def delete_groq_key(self, session: AsyncSession, *, user: User) -> bool:
        credential = await self._credential(session, user.id)
        if credential is None:
            return False
        await session.delete(credential)
        await session.commit()
        logger.info(
            "Personal Groq credential removed actor_email=%s", user.email.strip().casefold()
        )
        return True

    async def has_groq_key(self, session: AsyncSession, *, user: User) -> bool:
        return await self._credential(session, user.id) is not None

    async def groq_key(self, session: AsyncSession, *, user: User) -> str | None:
        credential = await self._credential(session, user.id)
        return self._cipher.decrypt(credential.encrypted_api_key) if credential else None

    @staticmethod
    async def _credential(session: AsyncSession, user_id: str) -> AiProviderCredential | None:
        return await session.scalar(
            select(AiProviderCredential).where(
                AiProviderCredential.user_id == user_id,
                AiProviderCredential.provider == GROQ_PROVIDER,
            )
        )
