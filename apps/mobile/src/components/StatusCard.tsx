import { Pressable, StyleSheet, Text, View } from 'react-native';

import { colors, radius, spacing } from '../theme';

type StatusCardProps = {
  isAvailable: boolean;
  environment?: string;
  detail: string;
  onRetry: () => void;
};

export function StatusCard({ isAvailable, environment, detail, onRetry }: StatusCardProps) {
  return (
    <View accessibilityRole="summary" style={styles.card}>
      <View style={[styles.indicator, isAvailable ? styles.available : styles.unavailable]} />
      <View style={styles.copy}>
        <Text style={styles.kicker}>SYSTEM STATUS</Text>
        <Text style={styles.title}>{isAvailable ? 'API connected' : 'API unavailable'}</Text>
        <Text style={styles.detail}>{detail}</Text>
        {environment ? <Text style={styles.environment}>{environment}</Text> : null}
      </View>
      {!isAvailable ? (
        <Pressable accessibilityRole="button" onPress={onRetry} style={styles.retryButton}>
          <Text style={styles.retryText}>Retry</Text>
        </Pressable>
      ) : null}
    </View>
  );
}

const styles = StyleSheet.create({
  card: {
    alignItems: 'flex-start',
    backgroundColor: colors.white,
    borderColor: colors.line,
    borderRadius: radius.lg,
    borderWidth: 1,
    flexDirection: 'row',
    padding: spacing.lg,
  },
  indicator: {
    borderRadius: 6,
    height: 12,
    marginRight: spacing.md,
    marginTop: 5,
    width: 12,
  },
  available: {
    backgroundColor: '#67B87A',
  },
  unavailable: {
    backgroundColor: colors.coral,
  },
  copy: {
    flex: 1,
  },
  kicker: {
    color: colors.inkSoft,
    fontSize: 9,
    fontWeight: '800',
    letterSpacing: 1.4,
    marginBottom: spacing.xs,
  },
  title: {
    color: colors.ink,
    fontSize: 18,
    fontWeight: '800',
    letterSpacing: -0.3,
  },
  detail: {
    color: colors.inkSoft,
    fontSize: 13,
    lineHeight: 19,
    marginTop: spacing.xs,
  },
  environment: {
    alignSelf: 'flex-start',
    backgroundColor: colors.paper,
    borderRadius: radius.pill,
    color: colors.inkSoft,
    fontSize: 10,
    fontWeight: '700',
    marginTop: spacing.sm,
    overflow: 'hidden',
    paddingHorizontal: 9,
    paddingVertical: 4,
    textTransform: 'uppercase',
  },
  retryButton: {
    borderColor: colors.ink,
    borderRadius: radius.pill,
    borderWidth: 1,
    marginLeft: spacing.sm,
    paddingHorizontal: 14,
    paddingVertical: 8,
  },
  retryText: {
    color: colors.ink,
    fontSize: 12,
    fontWeight: '800',
  },
});
