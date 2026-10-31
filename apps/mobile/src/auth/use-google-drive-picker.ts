import * as AuthSession from 'expo-auth-session';
import { useCallback, useEffect, useState } from 'react';
import { Platform } from 'react-native';

import { getGoogleOAuthPublicConfig, type GoogleOAuthPublicConfig } from '../api/client';

const discovery: AuthSession.DiscoveryDocument = {
  authorizationEndpoint: 'https://accounts.google.com/o/oauth2/v2/auth',
};

function getOAuthPlatform(): 'ios' | 'android' | 'web' | undefined {
  return Platform.select({ ios: 'ios', android: 'android', web: 'web' });
}

/** Open Google's per-file picker without expanding the application's Drive scope. */
export function useGoogleDrivePicker(apiAvailable: boolean) {
  const [oauthConfig, setOauthConfig] = useState<GoogleOAuthPublicConfig | null>(null);
  const platform = getOAuthPlatform();
  const redirectUri = oauthConfig?.redirect_uri ?? AuthSession.makeRedirectUri({
    scheme: 'ai-notes',
    path: 'oauth/google-picker',
  });
  const [request, , promptAsync] = AuthSession.useAuthRequest(
    {
      clientId: oauthConfig?.client_id ?? 'google-client-not-configured',
      redirectUri,
      responseType: AuthSession.ResponseType.Code,
      scopes: ['https://www.googleapis.com/auth/drive.file'],
      usePKCE: true,
      extraParams: {
        prompt: 'consent',
        trigger_onepick: 'true',
        allow_multiple: 'true',
      },
    },
    discovery,
  );

  useEffect(() => {
    if (!apiAvailable || !platform) return;
    let active = true;
    void getGoogleOAuthPublicConfig(platform)
      .then((config) => {
        if (active) setOauthConfig(config);
      })
      .catch(() => {
        if (active) setOauthConfig(null);
      });
    return () => {
      active = false;
    };
  }, [apiAvailable, platform]);

  const pick = useCallback(async (): Promise<string[]> => {
    if (!oauthConfig || !request) {
      throw new Error('Google Drive picker is not configured.');
    }
    const result = await promptAsync();
    if (result.type === 'dismiss' || result.type === 'cancel') return [];
    if (result.type !== 'success') {
      throw new Error(result.type === 'error' ? result.error?.message ?? 'Google Drive picker failed.' : 'Google Drive picker failed.');
    }
    return (result.params.picked_file_ids ?? '')
      .split(',')
      .map((fileId) => fileId.trim())
      .filter(Boolean);
  }, [oauthConfig, promptAsync, request]);

  return { pick, ready: Boolean(oauthConfig && request) };
}
