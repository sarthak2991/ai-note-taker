import { StatusBar } from 'expo-status-bar';
import { useEffect, useState } from 'react';
import { ActivityIndicator, Pressable, ScrollView, StyleSheet, Text, View } from 'react-native';
import { router } from 'expo-router';
import { SafeAreaView } from 'react-native-safe-area-context';

import { getApiHealth } from '../api/client';
import { getSessionToken } from '../auth/session-storage';
import { KeyConfigurationPanel } from '../components/KeyConfigurationPanel';
import { McpSetupCard } from '../components/McpSetupCard';
import { NotificationButton } from '../notifications';
import { colors, radius, spacing } from '../theme';

export default function KeysRoute() {
  const [sessionToken, setSessionToken] = useState<string | null>(null);
  const [mcpUrl, setMcpUrl] = useState<string | null>(null);
  const [loading, setLoading] = useState(true);

  useEffect(() => {
    void getSessionToken()
      .then(setSessionToken)
      .finally(() => setLoading(false));
    void getApiHealth()
      .then((health) => setMcpUrl(health.mcp_url ?? null))
      .catch(() => setMcpUrl(null));
  }, []);

  return (
    <SafeAreaView style={styles.safeArea}>
      <StatusBar style="dark" />
      <ScrollView contentContainerStyle={styles.page}>
        <View style={styles.topBar}>
          <Pressable
            accessibilityRole="button"
            onPress={() => (router.canGoBack() ? router.back() : router.replace('/'))}
            style={styles.backButton}
          >
            <Text style={styles.backButtonLabel}>← Workspace</Text>
          </Pressable>
          <NotificationButton />
        </View>
        {loading ? (
          <View style={styles.loading}>
            <ActivityIndicator color={colors.ink} />
            <Text style={styles.helper}>Loading secure key settings…</Text>
          </View>
        ) : sessionToken ? (
          <>
            <KeyConfigurationPanel sessionToken={sessionToken} />
            <McpSetupCard mcpUrl={mcpUrl} />
          </>
        ) : (
          <Text style={styles.error}>Your session has expired. Return to the workspace and sign in again.</Text>
        )}
      </ScrollView>
    </SafeAreaView>
  );
}

const styles = StyleSheet.create({
  safeArea: { backgroundColor: colors.paper, flex: 1 },
  page: { flexGrow: 1, gap: spacing.lg, padding: spacing.lg },
  topBar: { alignItems: 'center', flexDirection: 'row', justifyContent: 'space-between' },
  backButton: {
    backgroundColor: colors.white,
    borderColor: colors.line,
    borderRadius: radius.md,
    borderWidth: 1,
    paddingHorizontal: 16,
    paddingVertical: 11,
  },
  backButtonLabel: { color: colors.ink, fontSize: 12, fontWeight: '800' },
  loading: { alignItems: 'center', flexDirection: 'row', gap: spacing.sm },
  helper: { color: colors.inkSoft, fontSize: 13 },
  error: { color: colors.coral, fontSize: 14, lineHeight: 20 },
});
