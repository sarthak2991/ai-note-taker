import { useState } from 'react';
import * as Clipboard from 'expo-clipboard';
import { Linking, Pressable, StyleSheet, Text, View } from 'react-native';

import { colors, radius, spacing } from '../theme';
import { useNotifications } from '../notifications';
import { CHATGPT_CONNECTOR_SETUP_URL, getClaudeConnectorSetupUrl } from './mcp-setup';

type Props = {
  mcpUrl: string | null;
};

export function McpSetupCard({ mcpUrl }: Props) {
  const [copied, setCopied] = useState(false);
  const { reportError } = useNotifications();

  if (!mcpUrl?.trim()) return null;

  const copyMcpUrl = async () => {
    try {
      await Clipboard.setStringAsync(mcpUrl);
      setCopied(true);
    } catch (error) {
      setCopied(false);
      reportError(error, 'Copy MCP server URL');
    }
  };

  const openSetup = async (url: string, action: string) => {
    try {
      await Linking.openURL(url);
    } catch (error) {
      reportError(error, action);
    }
  };

  return (
    <View style={styles.card}>
      <Text style={styles.eyebrow}>AI CONNECTORS</Text>
      <Text style={styles.title}>Connect your notes to an AI assistant</Text>
      <Text style={styles.body}>
        Add this MCP server in a supported assistant. You may need to sign in and approve access there;
        adding the URL alone does not connect your account.
      </Text>
      <View style={styles.actions}>
        <Pressable
          accessibilityRole="link"
          onPress={() => void openSetup(getClaudeConnectorSetupUrl(mcpUrl), 'Open Claude connector setup')}
          style={styles.primaryAction}
        >
          <Text style={styles.primaryLabel}>Set up in Claude ↗</Text>
        </Pressable>
        <Pressable
          accessibilityRole="link"
          onPress={() => void openSetup(CHATGPT_CONNECTOR_SETUP_URL, 'Open ChatGPT setup')}
          style={styles.secondaryAction}
        >
          <Text style={styles.secondaryLabel}>Open ChatGPT ↗</Text>
        </Pressable>
      </View>
      <Text style={styles.urlLabel}>MCP server URL</Text>
      <Text accessibilityLabel={`MCP server URL ${mcpUrl}`} selectable style={styles.url}>{mcpUrl}</Text>
      <Pressable accessibilityRole="button" onPress={() => void copyMcpUrl()} style={styles.copyAction}>
        <Text style={styles.copyLabel}>{copied ? 'Copied MCP URL' : 'Copy MCP URL'}</Text>
      </Pressable>
      <Text style={styles.note}>
        ChatGPT custom MCP connections are available on eligible web plans and workspace policies. From
        ChatGPT, open Plugins and choose Add custom MCP server, then paste this URL. If Claude’s link
        does not open the right page, add the server from its connector settings.
      </Text>
    </View>
  );
}

const styles = StyleSheet.create({
  card: {
    backgroundColor: colors.white,
    borderColor: colors.line,
    borderRadius: radius.lg,
    borderWidth: 1,
    gap: spacing.sm,
    padding: spacing.lg,
  },
  eyebrow: { color: colors.inkSoft, fontSize: 10, fontWeight: '800', letterSpacing: 1.2 },
  title: { color: colors.ink, fontSize: 18, fontWeight: '800' },
  body: { color: colors.inkSoft, fontSize: 13, lineHeight: 19 },
  actions: { flexDirection: 'row', flexWrap: 'wrap', gap: spacing.sm, marginTop: spacing.xs },
  primaryAction: {
    backgroundColor: colors.ink,
    borderRadius: radius.md,
    paddingHorizontal: spacing.md,
    paddingVertical: 11,
  },
  primaryLabel: { color: colors.white, fontSize: 12, fontWeight: '800' },
  secondaryAction: {
    borderColor: colors.line,
    borderRadius: radius.md,
    borderWidth: 1,
    paddingHorizontal: spacing.md,
    paddingVertical: 11,
  },
  secondaryLabel: { color: colors.ink, fontSize: 12, fontWeight: '800' },
  urlLabel: { color: colors.ink, fontSize: 12, fontWeight: '800', marginTop: spacing.xs },
  url: {
    backgroundColor: colors.paper,
    borderRadius: radius.md,
    color: colors.ink,
    fontFamily: 'monospace',
    fontSize: 12,
    lineHeight: 18,
    padding: spacing.sm,
  },
  copyAction: {
    alignSelf: 'flex-start',
    borderColor: colors.line,
    borderRadius: radius.md,
    borderWidth: 1,
    paddingHorizontal: spacing.md,
    paddingVertical: 10,
  },
  copyLabel: { color: colors.ink, fontSize: 12, fontWeight: '800' },
  note: { color: colors.inkSoft, fontSize: 11, lineHeight: 16 },
});
