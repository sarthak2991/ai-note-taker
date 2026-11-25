import logging

from sqlalchemy import select
from sqlalchemy.ext.asyncio import AsyncSession

from ai_notes.core.security import TokenCipher
from ai_notes.db.models import AiProviderCredential, User

logger = logging.getLogger(__name__)

GROQ_PROVIDER = "groq"
LLAMA_PARSE_PROVIDER = "llamaparse"
GEMINI_PROVIDER = "gemini"
NVIDIA_NIM_PROVIDER = "nvidia_nim"
OPENROUTER_PROVIDER = "openrouter"
ASSISTANT_PROVIDERS = frozenset(
    {GROQ_PROVIDER, GEMINI_PROVIDER, NVIDIA_NIM_PROVIDER, OPENROUTER_PROVIDER}
)


class AiCredentialService:
    def __init__(self, *, cipher: TokenCipher) -> None:
        self._cipher = cipher

    async def save_groq_key(self, session: AsyncSession, *, user: User, api_key: str) -> None:
        await self._save_key(
            session, user=user, provider=GROQ_PROVIDER, api_key=api_key, provider_name="Groq"
        )

    async def save_llama_parse_key(
        self, session: AsyncSession, *, user: User, api_key: str
    ) -> None:
        await self._save_key(
            session,
            user=user,
            provider=LLAMA_PARSE_PROVIDER,
            api_key=api_key,
            provider_name="LlamaParse",
        )

    async def save_provider_key(
        self, session: AsyncSession, *, user: User, provider: str, api_key: str
    ) -> None:
        if provider not in ASSISTANT_PROVIDERS:
            raise ValueError("Unsupported provider.")
        await self._save_key(
            session, user=user, provider=provider, api_key=api_key, provider_name=provider
        )

    async def provider_key(self, session: AsyncSession, *, user: User, provider: str) -> str | None:
        if provider not in ASSISTANT_PROVIDERS:
            raise ValueError("Unsupported provider.")
        credential = await self._credential(session, user.id, provider)
        return self._cipher.decrypt(credential.encrypted_api_key) if credential else None

    async def _save_key(
        self, session: AsyncSession, *, user: User, provider: str, api_key: str, provider_name: str
    ) -> None:
        value = api_key.strip()
        if len(value) < 8:
            raise ValueError(f"{provider_name} API key is too short.")
        credential = await self._credential(session, user.id, provider)
        if credential is None:
            credential = AiProviderCredential(
                user_id=user.id,
                provider=provider,
                encrypted_api_key=self._cipher.encrypt(value),
            )
            session.add(credential)
        else:
            credential.encrypted_api_key = self._cipher.encrypt(value)
        await session.commit()
        logger.info(
            "Personal provider credential saved actor_email=%s", user.email.strip().casefold()
        )

    async def delete_provider_key(
        self, session: AsyncSession, *, user: User, provider: str
    ) -> bool:
        if provider not in ASSISTANT_PROVIDERS:
            raise ValueError("Unsupported provider.")
        return await self._delete_key(session, user=user, provider=provider)

    async def has_groq_key(self, session: AsyncSession, *, user: User) -> bool:
        return await self._credential(session, user.id, GROQ_PROVIDER) is not None

    async def groq_key(self, session: AsyncSession, *, user: User) -> str | None:
        credential = await self._credential(session, user.id, GROQ_PROVIDER)
        return self._cipher.decrypt(credential.encrypted_api_key) if credential else None

    async def delete_llama_parse_key(self, session: AsyncSession, *, user: User) -> bool:
        return await self._delete_key(session, user=user, provider=LLAMA_PARSE_PROVIDER)

    async def _delete_key(self, session: AsyncSession, *, user: User, provider: str) -> bool:
        credential = await self._credential(session, user.id, provider)
        if credential is None:
            return False
        await session.delete(credential)
        await session.commit()
        logger.info(
            "Personal provider credential removed actor_email=%s", user.email.strip().casefold()
        )
        return True

    async def has_llama_parse_key(self, session: AsyncSession, *, user: User) -> bool:
        return await self._credential(session, user.id, LLAMA_PARSE_PROVIDER) is not None

    async def llama_parse_key(self, session: AsyncSession, *, user: User) -> str | None:
        credential = await self._credential(session, user.id, LLAMA_PARSE_PROVIDER)
        return self._cipher.decrypt(credential.encrypted_api_key) if credential else None

    @staticmethod
    async def _credential(
        session: AsyncSession, user_id: str, provider: str
    ) -> AiProviderCredential | None:
        return await session.scalar(
            select(AiProviderCredential).where(
                AiProviderCredential.user_id == user_id,
                AiProviderCredential.provider == provider,
            )
        )
