from fastapi import APIRouter, HTTPException, status
from pydantic import BaseModel

from ai_notes.api.dependencies import CurrentAuth, DatabaseSession, Onboarding
from ai_notes.integrations.google_drive import GoogleDriveError
from ai_notes.integrations.google_oauth import GoogleOAuthError
from ai_notes.services.onboarding import DriveRootConflictError, OnboardingError

router = APIRouter(tags=["google-drive"])


class DriveRootResponse(BaseModel):
    drive_file_id: str
    name: str
    status: str


@router.post("/root", response_model=DriveRootResponse)
async def provision_drive_root(
    auth: CurrentAuth,
    session: DatabaseSession,
    onboarding: Onboarding,
) -> DriveRootResponse:
    try:
        result = await onboarding.provision_drive_root(
            session,
            user=auth.user,
            workspace=auth.workspace,
        )
    except DriveRootConflictError as error:
        raise HTTPException(status_code=status.HTTP_409_CONFLICT, detail=str(error)) from error
    except OnboardingError as error:
        raise HTTPException(status_code=status.HTTP_400_BAD_REQUEST, detail=str(error)) from error
    except (GoogleDriveError, GoogleOAuthError) as error:
        raise HTTPException(status_code=status.HTTP_502_BAD_GATEWAY, detail=str(error)) from error
    return DriveRootResponse(
        drive_file_id=result.drive_file_id,
        name=result.name,
        status=result.status,
    )
