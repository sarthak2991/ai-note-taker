from fastapi import APIRouter, HTTPException, status
from pydantic import BaseModel, Field

from ai_notes.api.dependencies import CurrentAuth, DatabaseSession, Onboarding
from ai_notes.integrations.google_oauth import GoogleOAuthError
from ai_notes.services.onboarding import (
    MissingRefreshTokenError,
    OAuthConfigurationError,
    OnboardingError,
    SignInCommand,
)

router = APIRouter(tags=["authentication"])


class GoogleExchangeRequest(BaseModel):
    authorization_code: str = Field(min_length=8, max_length=4096)
    code_verifier: str = Field(min_length=43, max_length=128)
    redirect_uri: str = Field(min_length=8, max_length=2048)
    client_id: str = Field(min_length=8, max_length=512)


class UserResponse(BaseModel):
    id: str
    email: str
    display_name: str | None


class WorkspaceResponse(BaseModel):
    id: str
    name: str
    operating_mode: str


class SignInResponse(BaseModel):
    session_token: str
    token_type: str = "bearer"
    user: UserResponse
    workspace: WorkspaceResponse


class MeResponse(BaseModel):
    user: UserResponse
    workspace: WorkspaceResponse


@router.post("/google/exchange", response_model=SignInResponse)
async def exchange_google_code(
    payload: GoogleExchangeRequest,
    session: DatabaseSession,
    onboarding: Onboarding,
) -> SignInResponse:
    try:
        result = await onboarding.sign_in(
            session,
            SignInCommand(
                authorization_code=payload.authorization_code,
                code_verifier=payload.code_verifier,
                redirect_uri=payload.redirect_uri,
                client_id=payload.client_id,
            ),
        )
    except OAuthConfigurationError as error:
        raise HTTPException(
            status_code=status.HTTP_503_SERVICE_UNAVAILABLE,
            detail=str(error),
        ) from error
    except (MissingRefreshTokenError, OnboardingError) as error:
        raise HTTPException(status_code=status.HTTP_400_BAD_REQUEST, detail=str(error)) from error
    except GoogleOAuthError as error:
        raise HTTPException(status_code=status.HTTP_502_BAD_GATEWAY, detail=str(error)) from error

    return SignInResponse(
        session_token=result.session_token,
        user=UserResponse(
            id=result.user.id,
            email=result.user.email,
            display_name=result.user.display_name,
        ),
        workspace=WorkspaceResponse(
            id=result.workspace.id,
            name=result.workspace.name,
            operating_mode=result.workspace.operating_mode,
        ),
    )


@router.get("/me", response_model=MeResponse)
async def get_me(auth: CurrentAuth) -> MeResponse:
    return MeResponse(
        user=UserResponse(
            id=auth.user.id,
            email=auth.user.email,
            display_name=auth.user.display_name,
        ),
        workspace=WorkspaceResponse(
            id=auth.workspace.id,
            name=auth.workspace.name,
            operating_mode=auth.workspace.operating_mode,
        ),
    )


@router.delete("/google", status_code=status.HTTP_204_NO_CONTENT)
async def disconnect_google(
    auth: CurrentAuth,
    session: DatabaseSession,
    onboarding: Onboarding,
) -> None:
    try:
        await onboarding.disconnect_google(
            session,
            user=auth.user,
            workspace=auth.workspace,
        )
    except (OnboardingError, GoogleOAuthError) as error:
        raise HTTPException(status_code=status.HTTP_502_BAD_GATEWAY, detail=str(error)) from error
