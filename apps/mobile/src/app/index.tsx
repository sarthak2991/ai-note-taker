import { StatusBar } from 'expo-status-bar';
import { useCallback, useEffect, useLayoutEffect, useRef, useState } from 'react';
import {
  ActivityIndicator,
  Animated,
  Pressable,
  StyleSheet,
  Text,
  View,
} from 'react-native';
import { SafeAreaView } from 'react-native-safe-area-context';

import { getApiHealth, type ApiHealth } from '../api/client';
import { useGoogleOnboarding } from '../auth/use-google-onboarding';
import { StatusCard } from '../components/StatusCard';
import { InternalToolsPanel } from '../components/InternalToolsPanel';
import { WorkspacePanel } from '../components/WorkspacePanel';
import { NotificationButton, useNotifications } from '../notifications';
import { shouldAnimateHomeSurface } from '../navigation/transitions';
import { useReducedMotion } from '../navigation/use-reduced-motion';
import { colors, radius, spacing } from '../theme';

type LoadState =
  | { kind: 'loading' }
  | { kind: 'ready'; health: ApiHealth }
  | { kind: 'error'; message: string };

async function loadApiState(): Promise<LoadState> {
  try {
    return { kind: 'ready', health: await getApiHealth() };
  } catch (error) {
    return {
      kind: 'error',
      message: error instanceof Error ? error.message : 'The API could not be reached.',
    };
  }
}

// React development remounts must share the page-load readiness check. A browser/app
// refresh resets this module; the Retry control below intentionally performs a fresh check.
let initialApiState: Promise<LoadState> | null = null;

function loadInitialApiState(): Promise<LoadState> {
  initialApiState ??= loadApiState();
  return initialApiState;
}

export default function App() {
  const [state, setState] = useState<LoadState>({ kind: 'loading' });
  const google = useGoogleOnboarding(state.kind === 'ready');
  const { reportError, clear } = useNotifications();
  const logoutGoogle = google.logout;
  const reducedMotion = useReducedMotion();
  const [homeOpacity] = useState(() => new Animated.Value(1));
  const previousGoogleState = useRef(google.state.kind);
  useLayoutEffect(() => {
    const previous = previousGoogleState.current;
    const current = google.state.kind;
    previousGoogleState.current = current;
    homeOpacity.stopAnimation();
    if (!shouldAnimateHomeSurface(previous, current, reducedMotion)) {
      homeOpacity.setValue(1);
      return;
    }
    homeOpacity.setValue(0);
    const animation = Animated.timing(homeOpacity, {
      toValue: 1,
      duration: 220,
      useNativeDriver: true,
    });
    animation.start();
    return () => animation.stop();
  }, [google.state.kind, homeOpacity, reducedMotion]);

  const logout = useCallback(async () => {
    clear();
    await logoutGoogle();
  }, [clear, logoutGoogle]);

  const checkApi = useCallback(async () => {
    setState({ kind: 'loading' });
    setState(await loadApiState());
  }, []);

  useEffect(() => {
    let isActive = true;
    void loadInitialApiState().then((nextState) => {
      if (isActive) setState(nextState);
    });
    return () => {
      isActive = false;
    };
  }, []);

  useEffect(() => {
    if (state.kind === 'error') reportError(new Error(state.message), 'Check connection');
  }, [reportError, state]);

  useEffect(() => {
    if (google.state.kind === 'error') reportError(new Error(google.state.message), 'Connect Google Drive');
  }, [google.state, reportError]);

  return (
    <SafeAreaView style={styles.safeArea}>
      <StatusBar style={google.state.kind === 'complete' ? 'dark' : 'light'} />
      <Animated.ScrollView contentContainerStyle={styles.page} style={{ opacity: homeOpacity }}>
        {(state.kind === 'error' || (google.state.kind !== 'complete' && google.state.kind !== 'restoring')) ? (
          <View style={styles.hero}>
            <View style={styles.brandRow}>
              <View style={styles.brandMark}>
                <Text style={styles.brandGlyph}>N</Text>
              </View>
              <Text style={styles.brand}>AI Notes</Text>
              <View style={styles.stagePill}>
                <Text style={styles.stageText}>NOTES + ORGANIZATION</Text>
              </View>
              <NotificationButton />
            </View>

            <Text style={styles.eyebrow}>YOUR KNOWLEDGE, WITH YOU</Text>
            <Text style={styles.title}>A calmer home for every idea.</Text>
            <Text style={styles.subtitle}>
              Capture notes on any device, keep the originals in your Google Drive,
              and bring in AI only when it is useful.
            </Text>

            <View style={styles.actions}>
              <Pressable
                accessibilityRole="button"
                accessibilityLabel="Connect Google Drive"
                disabled={!google.canConnect}
                onPress={google.connect}
                style={[
                  styles.primaryButton,
                  !google.canConnect && styles.buttonDisabled,
                ]}
              >
                <Text style={styles.primaryButtonText}>
                  {google.state.kind === 'authorizing'
                    ? 'Opening Google…'
                    : google.state.kind === 'provisioning'
                      ? 'Preparing your Drive…'
                      : google.needsDriveRetry
                        ? 'Retry Drive setup'
                        : 'Connect Google Drive'}
                </Text>
                <Text style={styles.buttonArrow}>→</Text>
              </Pressable>
              <Text style={styles.actionHint}>
                {google.clientConfigured
                  ? 'Sign in securely; the app requests access only to files it creates or you select.'
                  : 'Google sign-in is not configured by the API yet.'}
              </Text>
            </View>

            <View style={styles.workflowSection}>
              <Text style={styles.workflowLabel}>BUILT FOR YOUR WORKFLOW</Text>
              <View style={styles.featureGrid}>
                <FeatureCard
                  number="01"
                  title="Write in your Drive"
                  body="Create, edit, trash, and synchronize notes you own."
                />
                <FeatureCard
                  number="02"
                  title="One app, every screen"
                  body="A shared React Native experience for iOS, Android, and web."
                />
                <FeatureCard
                  number="03"
                  title="Organized your way"
                  body="Use folders and links, with direct workspace or folder RULES.md instructions."
                />
              </View>
            </View>
          </View>
        ) : null}

        {google.state.kind === 'complete' ? (
          <View style={styles.connectedToolbar}>
            <NotificationButton />
            <Pressable accessibilityRole="button" onPress={() => void logout()} style={styles.signOutButton}>
              <Text style={styles.signOutText}>Sign out</Text>
            </Pressable>
          </View>
        ) : null}

        <View style={styles.content}>
          {state.kind === 'loading' || google.state.kind === 'restoring' ? (
            <View style={styles.loadingCard}>
              <ActivityIndicator color={colors.ink} />
              <Text style={styles.loadingText}>Checking your workspace…</Text>
            </View>
          ) : (
            <StatusCard
              isAvailable={state.kind === 'ready'}
              environment={state.kind === 'ready' ? state.health.environment : undefined}
              detail={
                state.kind === 'ready'
                  ? `${state.health.service} is ready for requests.`
                  : state.message
              }
              onRetry={checkApi}
            />
          )}

          {google.state.kind === 'complete' ? (
            <View style={styles.workspacePanel}>
              <WorkspacePanel
                sessionToken={google.state.signIn.session_token}
                mcpUrl={state.kind === 'ready' ? state.health.mcp_url ?? null : null}
              />
              <InternalToolsPanel sessionToken={google.state.signIn.session_token} />
            </View>
          ) : null}

        </View>
      </Animated.ScrollView>
    </SafeAreaView>
  );
}

function FeatureCard({ number, title, body }: { number: string; title: string; body: string }) {
  return (
    <View style={styles.featureCard}>
      <Text style={styles.featureNumber}>{number}</Text>
      <Text style={styles.featureTitle}>{title}</Text>
      <Text style={styles.featureBody}>{body}</Text>
    </View>
  );
}

const styles = StyleSheet.create({
  safeArea: {
    flex: 1,
    backgroundColor: colors.ink,
  },
  page: {
    flexGrow: 1,
    backgroundColor: colors.paper,
  },
  hero: {
    backgroundColor: colors.ink,
    paddingHorizontal: spacing.lg,
    paddingTop: spacing.md,
    paddingBottom: 52,
  },
  brandRow: {
    alignItems: 'center',
    flexDirection: 'row',
    marginBottom: 64,
  },
  brandMark: {
    alignItems: 'center',
    backgroundColor: colors.accent,
    borderRadius: 9,
    height: 34,
    justifyContent: 'center',
    marginRight: spacing.sm,
    transform: [{ rotate: '-5deg' }],
    width: 34,
  },
  brandGlyph: {
    color: colors.ink,
    fontSize: 19,
    fontWeight: '900',
  },
  brand: {
    color: colors.white,
    fontSize: 18,
    fontWeight: '800',
    letterSpacing: -0.4,
  },
  stagePill: {
    borderColor: colors.inkMuted,
    borderRadius: radius.pill,
    borderWidth: 1,
    marginLeft: 'auto',
    paddingHorizontal: 10,
    paddingVertical: 5,
  },
  stageText: {
    color: colors.muted,
    fontSize: 9,
    fontWeight: '800',
    letterSpacing: 1.2,
  },
  eyebrow: {
    color: colors.accent,
    fontSize: 11,
    fontWeight: '800',
    letterSpacing: 1.8,
    marginBottom: spacing.md,
  },
  title: {
    color: colors.white,
    fontSize: 52,
    fontWeight: '800',
    letterSpacing: -2.2,
    lineHeight: 54,
    maxWidth: 650,
  },
  subtitle: {
    color: colors.muted,
    fontSize: 17,
    lineHeight: 26,
    marginTop: spacing.lg,
    maxWidth: 590,
  },
  actions: {
    alignItems: 'flex-start',
    marginTop: 36,
  },
  primaryButton: {
    alignItems: 'center',
    backgroundColor: colors.accent,
    borderRadius: radius.md,
    flexDirection: 'row',
    justifyContent: 'space-between',
    maxWidth: 360,
    paddingHorizontal: spacing.md,
    paddingVertical: 16,
    width: '100%',
  },
  buttonDisabled: {
    opacity: 0.55,
  },
  primaryButtonText: {
    color: colors.ink,
    fontSize: 15,
    fontWeight: '800',
  },
  buttonArrow: {
    color: colors.ink,
    fontSize: 20,
  },
  actionHint: {
    color: colors.muted,
    fontSize: 12,
    marginTop: spacing.sm,
  },
  workflowSection: {
    marginTop: 44,
  },
  workflowLabel: {
    color: colors.muted,
    fontSize: 10,
    fontWeight: '800',
    letterSpacing: 1.6,
    marginBottom: spacing.md,
  },
  authError: {
    color: '#FFAA98',
    fontSize: 13,
    lineHeight: 19,
    marginTop: spacing.md,
    maxWidth: 520,
  },
  connectedCard: {
    backgroundColor: colors.inkMuted,
    borderColor: '#66766D',
    borderRadius: radius.md,
    borderWidth: 1,
    marginTop: spacing.lg,
    maxWidth: 520,
    padding: spacing.md,
    width: '100%',
  },
  connectedKicker: {
    color: colors.accent,
    fontSize: 9,
    fontWeight: '900',
    letterSpacing: 1.4,
  },
  connectedTitle: {
    color: colors.white,
    fontSize: 17,
    fontWeight: '800',
    marginTop: spacing.xs,
  },
  connectedDetail: {
    color: colors.muted,
    fontSize: 13,
    lineHeight: 19,
    marginTop: spacing.xs,
  },
  content: {
    backgroundColor: colors.paper,
    paddingHorizontal: spacing.lg,
    paddingVertical: 40,
  },
  connectedToolbar: {
    alignItems: 'center',
    backgroundColor: colors.paper,
    flexDirection: 'row',
    gap: spacing.sm,
    justifyContent: 'flex-end',
    paddingHorizontal: spacing.lg,
    paddingTop: spacing.md,
  },
  signOutButton: {
    borderColor: colors.line,
    borderRadius: radius.pill,
    borderWidth: 1,
    paddingHorizontal: spacing.md,
    paddingVertical: 7,
  },
  signOutText: { color: colors.inkMuted, fontSize: 11, fontWeight: '800' },
  workspacePanel: {
    marginTop: 40,
  },
  loadingCard: {
    alignItems: 'center',
    backgroundColor: colors.white,
    borderColor: colors.line,
    borderRadius: radius.lg,
    borderWidth: 1,
    flexDirection: 'row',
    gap: spacing.sm,
    padding: spacing.lg,
  },
  loadingText: {
    color: colors.inkSoft,
    fontSize: 14,
  },
  featureGrid: {
    gap: spacing.sm,
  },
  featureCard: {
    backgroundColor: colors.inkMuted,
    borderColor: '#66766D',
    borderRadius: radius.lg,
    borderWidth: 1,
    padding: spacing.lg,
  },
  featureNumber: {
    color: colors.accent,
    fontSize: 11,
    fontWeight: '900',
    letterSpacing: 1,
    marginBottom: 28,
  },
  featureTitle: {
    color: colors.white,
    fontSize: 20,
    fontWeight: '800',
    letterSpacing: -0.5,
    marginBottom: spacing.sm,
  },
  featureBody: {
    color: colors.muted,
    fontSize: 14,
    lineHeight: 21,
  },
});
