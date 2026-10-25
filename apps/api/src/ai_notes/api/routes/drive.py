from fastapi import APIRouter, HTTPException, Request, Response, status
from pydantic import BaseModel

from ai_notes.api.dependencies import CurrentAuth, DatabaseSession, Onboarding, WorkspaceOperations
from ai_notes.integrations.google_drive import GoogleDriveError
from ai_notes.integrations.google_oauth import GoogleOAuthError
from ai_notes.services.onboarding import DriveRootConflictError, OnboardingError

router = APIRouter(tags=["google-drive"])


class DriveRootResponse(BaseModel):
    drive_file_id: str
    name: str
    status: str


class DriveNotificationResponse(BaseModel):
    active: bool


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


@router.post("/notifications/renew", response_model=DriveNotificationResponse)
async def renew_drive_notifications(
    auth: CurrentAuth,
    session: DatabaseSession,
    operations: WorkspaceOperations,
) -> DriveNotificationResponse:
    try:
        return DriveNotificationResponse(
            active=await operations.ensure_drive_change_subscription(
                session, user=auth.user, workspace=auth.workspace
            )
        )
    except (GoogleDriveError, GoogleOAuthError) as error:
        raise HTTPException(status_code=status.HTTP_502_BAD_GATEWAY, detail=str(error)) from error


@router.post("/notifications", status_code=status.HTTP_204_NO_CONTENT)
async def receive_drive_notification(
    request: Request,
    session: DatabaseSession,
    operations: WorkspaceOperations,
) -> Response:
    try:
        await operations.handle_drive_change_notification(
            session,
            channel_id=request.headers.get("x-goog-channel-id"),
            channel_token=request.headers.get("x-goog-channel-token"),
            resource_id=request.headers.get("x-goog-resource-id"),
            message_number=request.headers.get("x-goog-message-number"),
        )
    except (GoogleDriveError, GoogleOAuthError):
        raise HTTPException(status_code=status.HTTP_503_SERVICE_UNAVAILABLE) from None
    return Response(status_code=status.HTTP_204_NO_CONTENT)
