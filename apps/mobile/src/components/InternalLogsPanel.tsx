import { useEffect, useState } from 'react';
import { ActivityIndicator, Pressable, ScrollView, StyleSheet, Text, TextInput, View } from 'react-native';

import {
  getOperationalLogFilterOptions,
  listOperationalEvents,
  type OperationalEvent,
  type OperationalLogFilterOptions,
  type OperationalLogFilters,
} from '../api/client';
import { colors, radius, spacing } from '../theme';

type Props = { sessionToken: string };
type Window = '1h' | '24h' | '7d' | 'all';
const PAGE_SIZE = 10;

function windowStart(window: Window): string | undefined {
  const milliseconds = { '1h': 3_600_000, '24h': 86_400_000, '7d': 604_800_000, all: 0 }[window];
  return milliseconds ? new Date(Date.now() - milliseconds).toISOString() : undefined;
}

export function InternalLogsPanel({ sessionToken }: Props) {
  const [events, setEvents] = useState<OperationalEvent[]>([]);
  const [options, setOptions] = useState<OperationalLogFilterOptions | null>(null);
  const [filters, setFilters] = useState<OperationalLogFilters>({});
  const [window, setWindow] = useState<Window>('24h');
  const [offset, setOffset] = useState(0);
  const [busy, setBusy] = useState(true);
  const [refreshToken, setRefreshToken] = useState(0);
  const [unavailable, setUnavailable] = useState(false);
  const [error, setError] = useState<string | null>(null);

  useEffect(() => {
    let active = true;
    const activeFilters = { ...filters, from_at: windowStart(window), limit: PAGE_SIZE, offset };
    void Promise.resolve().then(async () => {
      if (active) { setBusy(true); setError(null); }
      try {
        const [nextEvents, nextOptions] = await Promise.all([
          listOperationalEvents(sessionToken, activeFilters),
          getOperationalLogFilterOptions(sessionToken),
        ]);
        if (active) { setEvents(nextEvents); setOptions(nextOptions); }
      } catch (reason) {
        if (!active) return;
        const message = reason instanceof Error ? reason.message : 'Could not load operational logs.';
        if (message === 'You do not have access to this action.') setUnavailable(true);
        else setError(message);
      } finally {
        if (active) setBusy(false);
      }
    });
    return () => { active = false; };
  }, [filters, offset, refreshToken, sessionToken, window]);
  if (unavailable) return null;

  const update = (key: keyof OperationalLogFilters, value: string) => {
    setOffset(0);
    setFilters((current) => ({ ...current, [key]: value || undefined }));
  };

  const chooseWindow = (value: Window) => { setOffset(0); setWindow(value); };
  const setErrorStatus = () => { setOffset(0); setFilters((current) => ({ ...current, status_min: 400 })); };

  return (
    <View style={styles.card}>
      <View style={styles.headingRow}>
        <View><Text style={styles.kicker}>INTERNAL TOOL</Text><Text style={styles.title}>Operational logs</Text></View>
        <Pressable accessibilityRole="button" onPress={() => setRefreshToken((current) => current + 1)} style={styles.refresh}>
          <Text style={styles.refreshText}>Refresh</Text>
        </Pressable>
      </View>
      <Text style={styles.hint}>Privacy-safe request events, newest first. Request bodies, tokens, and note contents are never stored.</Text>
      <ScrollView horizontal showsHorizontalScrollIndicator={false} contentContainerStyle={styles.filters}>
        <FilterButton label="All time" active={window === 'all'} onPress={() => chooseWindow('all')} />
        <FilterButton label="1 hour" active={window === '1h'} onPress={() => chooseWindow('1h')} />
        <FilterButton label="24 hours" active={window === '24h'} onPress={() => chooseWindow('24h')} />
        <FilterButton label="7 days" active={window === '7d'} onPress={() => chooseWindow('7d')} />
        <FilterButton label="All levels" active={!filters.level} onPress={() => update('level', '')} />
        {['INFO', 'WARNING', 'ERROR'].map((level) => <FilterButton key={level} label={level} active={filters.level === level} onPress={() => update('level', level)} />)}
        <FilterButton label="Any status" active={!filters.status_min} onPress={() => update('status_min', '')} />
        <FilterButton label="4xx/5xx" active={filters.status_min === 400} onPress={setErrorStatus} />
      </ScrollView>
      <View style={styles.inputs}>
        <TextInput value={filters.search ?? ''} onChangeText={(value) => update('search', value)} placeholder="Search event message" placeholderTextColor={colors.inkMuted} style={styles.input} />
        <TextInput value={filters.request_id ?? ''} onChangeText={(value) => update('request_id', value)} placeholder="Request ID" placeholderTextColor={colors.inkMuted} style={styles.input} />
      </View>
      {options ? <ScrollView horizontal showsHorizontalScrollIndicator={false} contentContainerStyle={styles.filters}>
        {options.services.map((service) => <FilterButton key={service} label={service} active={filters.service === service} onPress={() => update('service', filters.service === service ? '' : service)} />)}
        {options.api_paths.map((path) => <FilterButton key={path} label={path} active={filters.api_path === path} onPress={() => update('api_path', filters.api_path === path ? '' : path)} />)}
        {options.actors.map((actor) => <FilterButton key={actor} label={actor} active={filters.actor_email === actor} onPress={() => update('actor_email', filters.actor_email === actor ? '' : actor)} />)}
      </ScrollView> : null}
      {busy ? <ActivityIndicator color={colors.ink} style={styles.loader} /> : null}
      {error ? <Text accessibilityRole="alert" style={styles.error}>{error}</Text> : null}
      {!busy && !error && events.length === 0 ? <Text style={styles.empty}>No events match these filters.</Text> : null}
      {events.map((event) => <View key={event.id} style={styles.event}>
        <View style={styles.eventTop}><Text style={[styles.level, event.level === 'ERROR' ? styles.errorLevel : event.level === 'WARNING' ? styles.warningLevel : null]}>{event.level}</Text><Text style={styles.time}>{new Date(event.created_at).toLocaleString()}</Text></View>
        <Text style={styles.eventTitle}>{event.method} {event.api_path} · {event.status_code} · {event.duration_ms}ms</Text>
        <Text style={styles.eventMessage}>{event.message}</Text>
        <Text style={styles.eventMeta}>{event.service} · {event.actor_email ?? 'anonymous'} · {event.request_id}</Text>
      </View>)}
      {!busy && !error ? <View style={styles.pagination}>
        <Pressable accessibilityRole="button" disabled={offset === 0} onPress={() => setOffset((current) => Math.max(0, current - PAGE_SIZE))} style={[styles.pageButton, offset === 0 && styles.pageButtonDisabled]}><Text style={styles.pageButtonText}>Previous</Text></Pressable>
        <Text style={styles.pageLabel}>Page {Math.floor(offset / PAGE_SIZE) + 1}</Text>
        <Pressable accessibilityRole="button" disabled={events.length < PAGE_SIZE} onPress={() => setOffset((current) => current + PAGE_SIZE)} style={[styles.pageButton, events.length < PAGE_SIZE && styles.pageButtonDisabled]}><Text style={styles.pageButtonText}>Next</Text></Pressable>
      </View> : null}
    </View>
  );
}

function FilterButton({ label, active, onPress }: { label: string; active: boolean; onPress: () => void }) {
  return <Pressable accessibilityRole="button" onPress={onPress} style={[styles.filter, active && styles.filterActive]}><Text style={[styles.filterText, active && styles.filterTextActive]}>{label}</Text></Pressable>;
}

const styles = StyleSheet.create({
  card: { backgroundColor: colors.white, borderColor: colors.line, borderRadius: radius.lg, borderWidth: 1, marginTop: spacing.lg, padding: spacing.lg },
  headingRow: { alignItems: 'center', flexDirection: 'row', justifyContent: 'space-between' }, kicker: { color: colors.coral, fontSize: 10, fontWeight: '800', letterSpacing: 1.2 }, title: { color: colors.ink, fontSize: 22, fontWeight: '800', marginTop: 3 }, hint: { color: colors.inkMuted, fontSize: 12, lineHeight: 18, marginTop: spacing.sm }, refresh: { backgroundColor: colors.ink, borderRadius: radius.pill, paddingHorizontal: 13, paddingVertical: 8 }, refreshText: { color: colors.white, fontSize: 12, fontWeight: '800' }, filters: { gap: 7, paddingTop: spacing.md }, filter: { borderColor: colors.line, borderRadius: radius.pill, borderWidth: 1, paddingHorizontal: 10, paddingVertical: 7 }, filterActive: { backgroundColor: colors.ink, borderColor: colors.ink }, filterText: { color: colors.ink, fontSize: 11, fontWeight: '700' }, filterTextActive: { color: colors.white }, inputs: { gap: spacing.sm, marginTop: spacing.md }, input: { borderColor: colors.line, borderRadius: radius.md, borderWidth: 1, color: colors.ink, fontSize: 13, paddingHorizontal: 12, paddingVertical: 10 }, loader: { marginTop: spacing.lg }, error: { color: '#B42318', marginTop: spacing.md }, empty: { color: colors.inkMuted, marginTop: spacing.lg }, event: { borderTopColor: colors.line, borderTopWidth: 1, marginTop: spacing.md, paddingTop: spacing.md }, eventTop: { flexDirection: 'row', justifyContent: 'space-between' }, level: { color: '#16794D', fontSize: 10, fontWeight: '900', letterSpacing: .8 }, warningLevel: { color: '#9A6700' }, errorLevel: { color: '#B42318' }, time: { color: colors.inkMuted, fontSize: 11 }, eventTitle: { color: colors.ink, fontSize: 13, fontWeight: '800', marginTop: 4 }, eventMessage: { color: colors.ink, fontSize: 12, lineHeight: 18, marginTop: 4 }, eventMeta: { color: colors.inkMuted, fontSize: 11, marginTop: 4 }, pagination: { alignItems: 'center', flexDirection: 'row', justifyContent: 'space-between', marginTop: spacing.lg }, pageButton: { backgroundColor: colors.ink, borderRadius: radius.pill, paddingHorizontal: 12, paddingVertical: 8 }, pageButtonDisabled: { opacity: .4 }, pageButtonText: { color: colors.white, fontSize: 12, fontWeight: '800' }, pageLabel: { color: colors.inkMuted, fontSize: 12, fontWeight: '700' },
});
