import * as WebBrowser from 'expo-web-browser';

WebBrowser.maybeCompleteAuthSession();

/** Completes the web OAuth popup after Google redirects to this static route. */
export default function GoogleOAuthCallback() {
  return null;
}
