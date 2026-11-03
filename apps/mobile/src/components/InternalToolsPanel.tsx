import { useState } from 'react';
import { Pressable, ScrollView, StyleSheet, Text, View } from 'react-native';

import { colors, radius, spacing } from '../theme';
import { DockerOperationsPanel } from './DockerOperationsPanel';
import { IngestionInspectorPanel } from './IngestionInspectorPanel';
import { InternalLogsPanel } from './InternalLogsPanel';

type Props = { sessionToken: string };
type Tab = 'logs' | 'ingestion' | 'docker';

const tabs: { id: Tab; label: string }[] = [
  { id: 'logs', label: 'Operational logs' },
  { id: 'ingestion', label: 'Ingestion inspector' },
  { id: 'docker', label: 'Docker operations' },
];

export function InternalToolsPanel({ sessionToken }: Props) {
  const [activeTab, setActiveTab] = useState<Tab>('logs');
  return <View style={styles.container}>
    <Text style={styles.kicker}>INTERNAL TOOLS</Text>
    <ScrollView horizontal showsHorizontalScrollIndicator={false} contentContainerStyle={styles.tabs}>
      {tabs.map((tab) => <Pressable key={tab.id} accessibilityRole="tab" accessibilityState={{ selected: activeTab === tab.id }} onPress={() => setActiveTab(tab.id)} style={[styles.tab, activeTab === tab.id && styles.tabActive]}><Text style={[styles.tabText, activeTab === tab.id && styles.tabTextActive]}>{tab.label}</Text></Pressable>)}
    </ScrollView>
    {activeTab === 'logs' ? <InternalLogsPanel sessionToken={sessionToken} /> : null}
    {activeTab === 'ingestion' ? <IngestionInspectorPanel sessionToken={sessionToken} /> : null}
    {activeTab === 'docker' ? <DockerOperationsPanel sessionToken={sessionToken} /> : null}
  </View>;
}

const styles = StyleSheet.create({
  container: { marginTop: spacing.lg },
  kicker: { color: colors.coral, fontSize: 10, fontWeight: '800', letterSpacing: 1.2 },
  tabs: { gap: spacing.sm, paddingTop: spacing.sm },
  tab: { borderColor: colors.line, borderRadius: radius.pill, borderWidth: 1, paddingHorizontal: 12, paddingVertical: 8 },
  tabActive: { backgroundColor: colors.ink, borderColor: colors.ink },
  tabText: { color: colors.ink, fontSize: 12, fontWeight: '800' },
  tabTextActive: { color: colors.white },
});
