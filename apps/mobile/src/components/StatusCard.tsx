import { Pressable, StyleSheet, Text, View } from 'react-native';

import { colors, radius, spacing } from '../theme';

type StatusCardProps = {
  isAvailable: boolean;
  environment?: string;
  detail: string;
  onRetry: () => void;
};

export function StatusCard({ isAvailable, environment, detail, onRetry }: StatusCardProps) {
  const label = isAvailable ? 'API connected' : 'API unavailable';
  const content = (
    <>
      <View style={[styles.indicator, isAvailable ? styles.available : styles.unavailable]} />
      <Text style={styles.title}>{label}</Text>
      {environment ? <Text style={styles.environment}>{environment}</Text> : null}
      {!isAvailable ? <Text style={styles.retryText}>Retry</Text> : null}
    </>
  );

  return isAvailable ? (
    <View accessibilityLabel={`${label}. ${detail}`} accessibilityRole="summary" style={styles.card}>
      {content}
    </View>
  ) : (
    <Pressable
      accessibilityLabel={`${label}. ${detail}`}
      accessibilityRole="button"
      onPress={onRetry}
      style={styles.card}
    >
      {content}
    </Pressable>
  );
}

const styles = StyleSheet.create({
  card: {
    alignItems: 'flex-start',
    alignSelf: 'flex-start',
    backgroundColor: colors.white,
    borderColor: colors.line,
    borderRadius: radius.pill,
    borderWidth: 1,
    flexDirection: 'row',
    paddingHorizontal: spacing.md,
    paddingVertical: 10,
  },
  indicator: {
    borderRadius: 6,
    height: 12,
    marginRight: spacing.sm,
    marginTop: 4,
    width: 10,
  },
  available: {
    backgroundColor: '#67B87A',
  },
  unavailable: {
    backgroundColor: colors.coral,
  },
  title: {
    color: colors.ink,
    fontSize: 12,
    fontWeight: '800',
    letterSpacing: 0.1,
  },
  environment: {
    alignSelf: 'flex-start',
    backgroundColor: colors.paper,
    borderRadius: radius.pill,
    color: colors.inkSoft,
    fontSize: 10,
    fontWeight: '700',
    marginLeft: spacing.sm,
    marginTop: 0,
    overflow: 'hidden',
    paddingHorizontal: 9,
    paddingVertical: 4,
    textTransform: 'uppercase',
  },
  retryText: {
    color: colors.ink,
    fontSize: 12,
    fontWeight: '800',
    marginLeft: spacing.sm,
  },
});
