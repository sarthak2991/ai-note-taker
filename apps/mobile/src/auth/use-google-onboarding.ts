import * as AuthSession from 'expo-auth-session';
import { useCallback, useEffect, useRef, useState } from 'react';
import { Platform } from 'react-native';

import {
  exchangeGoogleCode,
  getGoogleOAuthPublicConfig,
  getCurrentSession,
  provisionDriveRoot,
  type DriveRootResult,
  type GoogleOAuthPublicConfig,
  type SignInResult,
} from '../api/client';
import { clearSessionToken, getSessionToken, saveSessionToken } from './session-storage';
import { PublicApiError } from '../notification-model';

const discovery: AuthSession.DiscoveryDocument = {
  authorizationEndpoint: 'https://accounts.google.com/o/oauth2/v2/auth',
  tokenEndpoint: 'https://oauth2.googleapis.com/token',
  revocationEndpoint: 'https://oauth2.googleapis.com/revoke',
};

const scopes = [
  'openid',
  'email',
  'profile',
  'https://www.googleapis.com/auth/drive',
];

type OnboardingState =
  | { kind: 'restoring' }
  | { kind: 'idle' }
  | { kind: 'authorizing' }
  | { kind: 'provisioning' }
  | { kind: 'complete'; signIn: SignInResult; root: DriveRootResult }
  | { kind: 'error'; message: string };

function getOAuthPlatform(): 'ios' | 'android' | 'web' | undefined {
  return Platform.select({ ios: 'ios', android: 'android', web: 'web' });
}

export function useGoogleOnboarding(apiAvailable: boolean) {
  const [state, setState] = useState<OnboardingState>({ kind: 'restoring' });
  const [signedIn, setSignedIn] = useState<SignInResult | null>(null);
  const restorationGeneration = useRef(0);
  const [oauthConfig, setOauthConfig] = useState<GoogleOAuthPublicConfig | null>(null);
  const oauthPlatform = getOAuthPlatform();
  const redirectUri = oauthConfig?.redirect_uri ?? AuthSession.makeRedirectUri({
    scheme: 'ai-notes',
    path: 'oauth/google',
  });
  const [request, , promptAsync] = AuthSession.useAuthRequest(
    {
      clientId: oauthConfig?.client_id ?? 'google-client-not-configured',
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
    if (!apiAvailable || !oauthPlatform) return;
    let isActive = true;
    void getGoogleOAuthPublicConfig(oauthPlatform)
      .then((config) => {
        if (isActive) setOauthConfig(config);
      })
      .catch(() => {
        if (isActive) setOauthConfig(null);
      });
    return () => {
      isActive = false;
    };
  }, [apiAvailable, oauthPlatform]);

  useEffect(() => {
    if (!apiAvailable) return;
    let isActive = true;
    const generation = restorationGeneration.current;
    const isCurrent = () => isActive && restorationGeneration.current === generation;
    void getSessionToken()
      .then(async (sessionToken) => {
        if (!sessionToken) {
          if (isCurrent()) setState({ kind: 'idle' });
          return;
        }
        let current;
        try {
          current = await getCurrentSession(sessionToken);
        } catch (error) {
          if (!isCurrent()) return;
          if (isUnauthorized(error)) {
            await clearSessionToken();
            if (isCurrent()) setState({ kind: 'idle' });
          } else if (isCurrent()) {
            setState({
              kind: 'error',
              message: error instanceof Error ? error.message : 'Session restoration failed.',
            });
          }
          return;
        }
        const restored: SignInResult = {
          session_token: sessionToken,
          token_type: 'bearer',
          ...current,
        };
        if (!isCurrent()) return;
        setSignedIn(restored);
        try {
          const root = await provisionDriveRoot(sessionToken);
          if (isCurrent()) setState({ kind: 'complete', signIn: restored, root });
        } catch (error) {
          if (isCurrent()) {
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
    const generation = restorationGeneration.current;
    const isCurrent = () => restorationGeneration.current === generation;
    if (signedIn) {
      try {
        setState({ kind: 'provisioning' });
        const root = await provisionDriveRoot(signedIn.session_token);
        if (!isCurrent()) return;
        setState({ kind: 'complete', signIn: signedIn, root });
      } catch (error) {
        if (isCurrent()) setState({
          kind: 'error',
          message: error instanceof Error ? error.message : 'Google Drive setup failed.',
        });
      }
      return;
    }
    if (!oauthConfig || !request?.codeVerifier) {
      setState({ kind: 'error', message: 'Google OAuth client ID is not configured.' });
      return;
    }
    try {
      setState({ kind: 'authorizing' });
      const result = await promptAsync();
      if (!isCurrent()) return;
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
        client_id: oauthConfig.client_id,
      });
      if (!isCurrent()) return;
      setSignedIn(signIn);
      await saveSessionToken(signIn.session_token);
      const root = await provisionDriveRoot(signIn.session_token);
      if (isCurrent()) setState({ kind: 'complete', signIn, root });
    } catch (error) {
      if (isCurrent()) setState({
        kind: 'error',
        message: error instanceof Error ? error.message : 'Google Drive setup failed.',
      });
    }
  }, [oauthConfig, promptAsync, redirectUri, request, signedIn]);

  const logout = useCallback(async () => {
    restorationGeneration.current += 1;
    setSignedIn(null);
    setState({ kind: 'idle' });
    await clearSessionToken();
  }, []);

  return {
    state,
    connect,
    logout,
    canConnect:
      apiAvailable &&
      Boolean(signedIn || (oauthConfig && request)) &&
      state.kind !== 'provisioning' &&
      state.kind !== 'authorizing',
    clientConfigured: Boolean(oauthConfig),
    needsDriveRetry: Boolean(signedIn && state.kind === 'error'),
  };
}

function isUnauthorized(error: unknown): boolean {
  return error instanceof PublicApiError && (error.status === 401 || error.code === 'sign_in_required');
}
