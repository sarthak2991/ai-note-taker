import { useEffect, useRef, useState } from 'react';
import { ActivityIndicator, Pressable, StyleSheet, Text, View } from 'react-native';

import { listDockerServices, runDockerOperation, watchDockerOperation } from '../api/client';
import { colors, radius, spacing } from '../theme';

type Props = { sessionToken: string };
type Action = 'build' | 'restart';
const PAGE_SIZE = 5;

export function DockerOperationsPanel({ sessionToken }: Props) {
  const [services, setServices] = useState<string[]>([]);
  const [busy, setBusy] = useState<string | null>(null);
  const [unavailable, setUnavailable] = useState(false);
  const [error, setError] = useState<string | null>(null);
  const [notice, setNotice] = useState<string | null>(null);
  const [offset, setOffset] = useState(0);
  const stopWatching = useRef<(() => void) | null>(null);

  useEffect(() => () => stopWatching.current?.(), []);

  useEffect(() => {
    let active = true;
    void listDockerServices(sessionToken, { limit: PAGE_SIZE, offset })
      .then((nextServices) => { if (active) setServices(nextServices); })
      .catch((reason: unknown) => {
        if (!active) return;
        const message = reason instanceof Error ? reason.message : 'Could not load Docker controls.';
        if (message === 'You do not have access to this action.') setUnavailable(true);
        else setError(message);
      });
    return () => { active = false; };
  }, [offset, sessionToken]);

  if (unavailable) return null;

  const operate = async (service: string, action: Action) => {
    setBusy(`${service}:${action}`); setError(null); setNotice(null);
    let watching = false;
    try {
      const operation = await runDockerOperation(sessionToken, { service, action });
      setNotice(`${operation.message} for ${service}.`);
      stopWatching.current?.();
      stopWatching.current = watchDockerOperation(
        sessionToken,
        operation.id,
        (event) => {
          setNotice(event.message);
          if (event.status === 'completed' || event.status === 'failed' || event.status === 'cancelled') {
            setBusy(null);
            stopWatching.current = null;
          }
        },
        (watchError) => { setError(watchError.message); setBusy(null); },
      );
      watching = true;
      return;
    } catch (reason) {
      setError(reason instanceof Error ? reason.message : 'Docker operation failed.');
    } finally {
      if (!watching) setBusy(null);
    }
  };

  return (
    <View style={styles.card}>
      <Text style={styles.kicker}>INTERNAL TOOL</Text>
      <Text style={styles.title}>Docker operations</Text>
      <Text style={styles.hint}>Build an image, then restart to recreate that service from its current image. Only server-configured services are available.</Text>
      {services.map((service) => <View key={service} style={styles.service}>
        <Text style={styles.serviceName}>{service}</Text>
        <View style={styles.actions}>
          <OperationButton label="Build image" busy={busy === `${service}:build`} disabled={busy !== null} onPress={() => void operate(service, 'build')} />
          <OperationButton label="Restart & recreate" busy={busy === `${service}:restart`} disabled={busy !== null} onPress={() => void operate(service, 'restart')} />
        </View>
      </View>)}
      {!error ? <View style={styles.pagination}><Pressable accessibilityRole="button" disabled={offset === 0 || busy !== null} onPress={() => setOffset((value) => Math.max(0, value - PAGE_SIZE))} style={[styles.button, (offset === 0 || busy !== null) && styles.buttonDisabled]}><Text style={styles.buttonText}>Previous</Text></Pressable><Text style={styles.pageLabel}>Page {Math.floor(offset / PAGE_SIZE) + 1}</Text><Pressable accessibilityRole="button" disabled={services.length < PAGE_SIZE || busy !== null} onPress={() => setOffset((value) => value + PAGE_SIZE)} style={[styles.button, (services.length < PAGE_SIZE || busy !== null) && styles.buttonDisabled]}><Text style={styles.buttonText}>Next</Text></Pressable></View> : null}
      {!error && !busy && services.length === 0 ? <Text style={styles.empty}>No Docker services are configured.</Text> : null}
      {busy ? <ActivityIndicator color={colors.ink} style={styles.loader} /> : null}
      {notice ? <Text style={styles.notice}>{notice}</Text> : null}
      {error ? <Text accessibilityRole="alert" style={styles.error}>{error}</Text> : null}
    </View>
  );
}

function OperationButton({ label, busy, disabled, onPress }: { label: string; busy: boolean; disabled: boolean; onPress: () => void }) {
  return <Pressable accessibilityRole="button" accessibilityState={{ disabled }} disabled={disabled} onPress={onPress} style={[styles.button, disabled && styles.buttonDisabled]}><Text style={styles.buttonText}>{busy ? 'Working…' : label}</Text></Pressable>;
}

const styles = StyleSheet.create({
  card: { backgroundColor: colors.white, borderColor: colors.line, borderRadius: radius.lg, borderWidth: 1, marginTop: spacing.lg, padding: spacing.lg },
  kicker: { color: colors.coral, fontSize: 10, fontWeight: '800', letterSpacing: 1.2 }, title: { color: colors.ink, fontSize: 22, fontWeight: '800', marginTop: 3 }, hint: { color: colors.inkMuted, fontSize: 12, lineHeight: 18, marginTop: spacing.sm },
  service: { borderTopColor: colors.line, borderTopWidth: 1, marginTop: spacing.md, paddingTop: spacing.md }, serviceName: { color: colors.ink, fontSize: 14, fontWeight: '800' }, actions: { flexDirection: 'row', flexWrap: 'wrap', gap: spacing.sm, marginTop: spacing.sm },
  button: { backgroundColor: colors.ink, borderRadius: radius.pill, paddingHorizontal: 12, paddingVertical: 8 }, buttonDisabled: { opacity: 0.55 }, buttonText: { color: colors.white, fontSize: 12, fontWeight: '800' },
  loader: { marginTop: spacing.md }, notice: { color: '#16794D', marginTop: spacing.md }, error: { color: '#B42318', marginTop: spacing.md }, empty: { color: colors.inkMuted, marginTop: spacing.md }, pagination: { alignItems: 'center', flexDirection: 'row', justifyContent: 'space-between', marginTop: spacing.lg }, pageLabel: { color: colors.inkMuted, fontSize: 12, fontWeight: '700' },
});
