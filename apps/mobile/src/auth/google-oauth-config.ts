/** Keep the Drive connection available for refresh and request only new scopes as needed. */
export const googleOnboardingExtraParams = {
  access_type: 'offline',
  include_granted_scopes: 'true',
} as const;
