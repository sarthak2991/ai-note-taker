import * as AuthSession from 'expo-auth-session';
import { useCallback, useEffect, useMemo, useState } from 'react';
import { Platform } from 'react-native';

import {
  exchangeGoogleCode,
  getCurrentSession,
  provisionDriveRoot,
  type DriveRootResult,
  type SignInResult,
} from '../api/client';
import { clearSessionToken, getSessionToken, saveSessionToken } from './session-storage';

const discovery: AuthSession.DiscoveryDocument = {
  authorizationEndpoint: 'https://accounts.google.com/o/oauth2/v2/auth',
  tokenEndpoint: 'https://oauth2.googleapis.com/token',
  revocationEndpoint: 'https://oauth2.googleapis.com/revoke',
};

const scopes = [
  'openid',
  'email',
  'profile',
  'https://www.googleapis.com/auth/drive.file',
];

type OnboardingState =
  | { kind: 'idle' }
  | { kind: 'authorizing' }
  | { kind: 'provisioning' }
  | { kind: 'complete'; signIn: SignInResult; root: DriveRootResult }
  | { kind: 'error'; message: string };

function getClientId(): string | undefined {
  const platformClientId = Platform.select({
    ios: process.env.EXPO_PUBLIC_GOOGLE_IOS_CLIENT_ID,
    android: process.env.EXPO_PUBLIC_GOOGLE_ANDROID_CLIENT_ID,
    web: process.env.EXPO_PUBLIC_GOOGLE_WEB_CLIENT_ID,
  });
  return platformClientId?.trim() || process.env.EXPO_PUBLIC_GOOGLE_CLIENT_ID?.trim() || undefined;
}

export function useGoogleOnboarding(apiAvailable: boolean) {
  const [state, setState] = useState<OnboardingState>({ kind: 'idle' });
  const [signedIn, setSignedIn] = useState<SignInResult | null>(null);
  const clientId = getClientId();
  const redirectUri = useMemo(
    () =>
      process.env.EXPO_PUBLIC_GOOGLE_REDIRECT_URI ??
      AuthSession.makeRedirectUri({ scheme: 'ai-notes', path: 'oauth/google' }),
    [],
  );
  const [request, , promptAsync] = AuthSession.useAuthRequest(
    {
      clientId: clientId ?? 'google-client-not-configured',
      redirectUri,
      responseType: AuthSession.ResponseType.Code,
      scopes,
      usePKCE: true,
      extraParams: {
        access_type: 'offline',
        prompt: 'consent',
        include_granted_scopes: 'true',
      },
    },
    discovery,
  );

  useEffect(() => {
    if (!apiAvailable) return;
    let isActive = true;
    void getSessionToken()
      .then(async (sessionToken) => {
        if (!sessionToken) return;
        let current;
        try {
          current = await getCurrentSession(sessionToken);
        } catch {
          await clearSessionToken();
          return;
        }
        const restored: SignInResult = {
          session_token: sessionToken,
          token_type: 'bearer',
          ...current,
        };
        if (!isActive) return;
        setSignedIn(restored);
        try {
          const root = await provisionDriveRoot(sessionToken);
          if (isActive) setState({ kind: 'complete', signIn: restored, root });
        } catch (error) {
          if (isActive) {
            setState({
              kind: 'error',
              message: error instanceof Error ? error.message : 'Google Drive setup failed.',
            });
          }
        }
      })
      .catch(() => undefined);
    return () => {
      isActive = false;
    };
  }, [apiAvailable]);

  const connect = useCallback(async () => {
    if (signedIn) {
      try {
        setState({ kind: 'provisioning' });
        const root = await provisionDriveRoot(signedIn.session_token);
        setState({ kind: 'complete', signIn: signedIn, root });
      } catch (error) {
        setState({
          kind: 'error',
          message: error instanceof Error ? error.message : 'Google Drive setup failed.',
        });
      }
      return;
    }
    if (!clientId || !request?.codeVerifier) {
      setState({ kind: 'error', message: 'Google OAuth client ID is not configured.' });
      return;
    }
    try {
      setState({ kind: 'authorizing' });
      const result = await promptAsync();
      if (result.type === 'dismiss' || result.type === 'cancel') {
        setState({ kind: 'idle' });
        return;
      }
      if (result.type !== 'success' || !result.params.code) {
        const message = result.type === 'error' ? result.error?.message : undefined;
        setState({ kind: 'error', message: message ?? 'Google sign-in failed.' });
        return;
      }

      setState({ kind: 'provisioning' });
      const signIn = await exchangeGoogleCode({
        authorization_code: result.params.code,
        code_verifier: request.codeVerifier,
        redirect_uri: redirectUri,
        client_id: clientId,
      });
      setSignedIn(signIn);
      await saveSessionToken(signIn.session_token);
      const root = await provisionDriveRoot(signIn.session_token);
      setState({ kind: 'complete', signIn, root });
    } catch (error) {
      setState({
        kind: 'error',
        message: error instanceof Error ? error.message : 'Google Drive setup failed.',
      });
    }
  }, [clientId, promptAsync, redirectUri, request, signedIn]);

  return {
    state,
    connect,
    canConnect:
      apiAvailable &&
      Boolean(signedIn || (clientId && request)) &&
      state.kind !== 'provisioning' &&
      state.kind !== 'authorizing',
    clientConfigured: Boolean(clientId),
    needsDriveRetry: Boolean(signedIn && state.kind === 'error'),
  };
}
