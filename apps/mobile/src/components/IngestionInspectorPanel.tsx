import { useEffect, useState } from 'react';
import { ActivityIndicator, Pressable, StyleSheet, Text, View } from 'react-native';

import {
  getIngestionDocument,
  listIngestionDocuments,
  type IngestionDocument,
  type IngestionDocumentDetail,
} from '../api/client';
import { colors, radius, spacing } from '../theme';

type Props = { sessionToken: string };
const PAGE_SIZE = 10;

function display(value: string | number | null | undefined): string {
  return value === null || value === undefined || value === '' ? '—' : String(value);
}

function formatTime(value: string | null): string {
  return value ? new Date(value).toLocaleString() : '—';
}

export function IngestionInspectorPanel({ sessionToken }: Props) {
  const [documents, setDocuments] = useState<IngestionDocument[]>([]);
  const [selected, setSelected] = useState<IngestionDocumentDetail | null>(null);
  const [busy, setBusy] = useState(true);
  const [detailBusy, setDetailBusy] = useState(false);
  const [unavailable, setUnavailable] = useState(false);
  const [error, setError] = useState<string | null>(null);
  const [refreshToken, setRefreshToken] = useState(0);
  const [offset, setOffset] = useState(0);
  const [chunkOffset, setChunkOffset] = useState(0);

  useEffect(() => {
    let active = true;
    void listIngestionDocuments(sessionToken, { limit: PAGE_SIZE, offset })
      .then((value) => { if (active) { setDocuments(value); setError(null); } })
      .catch((reason: unknown) => {
        if (!active) return;
        const message = reason instanceof Error ? reason.message : 'Could not load ingestion data.';
        if (message === 'You do not have access to this action.') setUnavailable(true);
        else setError(message);
      })
      .finally(() => { if (active) setBusy(false); });
    return () => { active = false; };
  }, [offset, refreshToken, sessionToken]);

  if (unavailable) return null;

  const inspect = async (document: IngestionDocument, nextChunkOffset = 0) => {
    setDetailBusy(true); setError(null);
    try {
      setChunkOffset(nextChunkOffset);
      setSelected(await getIngestionDocument(sessionToken, document.job_id, { limit: PAGE_SIZE, offset: nextChunkOffset }));
    } catch (reason) {
      setError(reason instanceof Error ? reason.message : 'Could not load document index details.');
    } finally {
      setDetailBusy(false);
    }
  };

  return (
    <View style={styles.card}>
      <View style={styles.heading}><View><Text style={styles.kicker}>INTERNAL TOOL</Text><Text style={styles.title}>Ingestion inspector</Text></View><Pressable accessibilityRole="button" onPress={() => { setBusy(true); setOffset(0); setRefreshToken((value) => value + 1); }} style={styles.refresh}><Text style={styles.refreshText}>Refresh</Text></Pressable></View>
      <Text style={styles.hint}>Attachment jobs and chunk previews are paginated. Complete extracted text and embedding vectors stay private.</Text>
      {busy ? <ActivityIndicator color={colors.ink} style={styles.loader} /> : null}
      {error ? <Text accessibilityRole="alert" style={styles.error}>{error}</Text> : null}
      {!busy && !error && documents.length === 0 ? <Text style={styles.empty}>No ingestion jobs in this workspace.</Text> : null}
      {documents.map((document) => <Pressable key={document.job_id} accessibilityRole="button" onPress={() => void inspect(document)} style={[styles.document, selected?.job_id === document.job_id && styles.documentSelected]}>
        <Text style={styles.status}>{document.job_status}</Text><Text style={styles.documentTitle}>{document.mime_type}</Text>
        <Text style={styles.meta}>attachment: {document.attachment_id}</Text><Text style={styles.meta}>revision: {document.source_revision_id}</Text>
        <Text style={styles.meta}>created: {formatTime(document.created_at)} · attempts: {document.attempt_count}</Text>
        {document.job_error_code ? <Text style={styles.error}>error: {document.job_error_code}</Text> : null}
      </Pressable>)}
      {!busy && !error ? <Pager offset={offset} itemCount={documents.length} onPrevious={() => { setSelected(null); setOffset((value) => Math.max(0, value - PAGE_SIZE)); }} onNext={() => { setSelected(null); setOffset((value) => value + PAGE_SIZE); }} /> : null}
      {detailBusy ? <ActivityIndicator color={colors.ink} style={styles.loader} /> : null}
      {selected ? <Detail document={selected} chunkOffset={chunkOffset} detailBusy={detailBusy} onPrevious={() => void inspect(selected, Math.max(0, chunkOffset - PAGE_SIZE))} onNext={() => void inspect(selected, chunkOffset + PAGE_SIZE)} /> : null}
    </View>
  );
}

function Pager({ offset, itemCount, onPrevious, onNext }: { offset: number; itemCount: number; onPrevious: () => void; onNext: () => void }) {
  return <View style={styles.pagination}><Pressable accessibilityRole="button" disabled={offset === 0} onPress={onPrevious} style={[styles.pageButton, offset === 0 && styles.pageButtonDisabled]}><Text style={styles.pageButtonText}>Previous</Text></Pressable><Text style={styles.pageLabel}>Page {Math.floor(offset / PAGE_SIZE) + 1}</Text><Pressable accessibilityRole="button" disabled={itemCount < PAGE_SIZE} onPress={onNext} style={[styles.pageButton, itemCount < PAGE_SIZE && styles.pageButtonDisabled]}><Text style={styles.pageButtonText}>Next</Text></Pressable></View>;
}

function Detail({ document, chunkOffset, detailBusy, onPrevious, onNext }: { document: IngestionDocumentDetail; chunkOffset: number; detailBusy: boolean; onPrevious: () => void; onNext: () => void }) {
  const fields: [string, string | number | null][] = [
    ['attachment ID', document.attachment_id], ['Drive file ID', document.drive_file_id],
    ['source revision', document.source_revision_id], ['MIME type', document.mime_type],
    ['source key', document.source_key], ['extractor', document.extractor_version],
    ['job status', document.job_status], ['job error', document.job_error_code],
    ['extraction status', document.extraction_status], ['extraction error', document.extraction_error_code],
    ['extracted characters', document.extracted_character_count], ['chunks', document.chunk_count],
    ['embeddings', document.embedding_count], ['created', formatTime(document.created_at)],
    ['claimed', formatTime(document.claimed_at)], ['completed', formatTime(document.completed_at)],
  ];
  return <View style={styles.detail}>
    <Text style={styles.detailTitle}>Index details</Text>
    {fields.map(([label, value]) => <View key={label} style={styles.field}><Text style={styles.fieldLabel}>{label}</Text><Text selectable style={styles.fieldValue}>{display(value)}</Text></View>)}
    <Text style={styles.detailTitle}>Chunks</Text>
    {document.chunks.length === 0 ? <Text style={styles.empty}>No chunks persisted for this revision.</Text> : null}
    {document.chunks.map((chunk) => <View key={chunk.id} style={styles.chunk}>
      <Text style={styles.chunkTitle}>#{chunk.ordinal} · {chunk.character_count} chars</Text>
      <Text selectable style={styles.meta}>ID: {chunk.id}</Text>
      <Text style={styles.meta}>section: {chunk.section_path.join(' › ') || '—'} · lines: {display(chunk.line_start)}–{display(chunk.line_end)} · pages: {display(chunk.page_start)}–{display(chunk.page_end)}</Text>
      <Text style={styles.preview}>{chunk.text_preview || 'No text'}</Text>
      <Text style={styles.meta}>{chunk.embedding ? `embedding: ${chunk.embedding.status}, ${display(chunk.embedding.vector_dimensions)} dimensions, ${chunk.embedding.model_name}@${chunk.embedding.model_revision}` : 'embedding: not persisted'}</Text>
      {chunk.embedding?.error_code ? <Text style={styles.error}>embedding error: {chunk.embedding.error_code}</Text> : null}
      {chunk.topic_clusters.length ? <Text style={styles.meta}>clusters: {chunk.topic_clusters.join(', ')}</Text> : null}
    </View>)}
    {!detailBusy && document.chunk_count > 0 ? <Pager offset={chunkOffset} itemCount={document.chunks.length} onPrevious={onPrevious} onNext={onNext} /> : null}
  </View>;
}

const styles = StyleSheet.create({
  card: { backgroundColor: colors.white, borderColor: colors.line, borderRadius: radius.lg, borderWidth: 1, marginTop: spacing.lg, padding: spacing.lg }, heading: { alignItems: 'center', flexDirection: 'row', justifyContent: 'space-between' }, kicker: { color: colors.coral, fontSize: 10, fontWeight: '800', letterSpacing: 1.2 }, title: { color: colors.ink, fontSize: 22, fontWeight: '800', marginTop: 3 }, hint: { color: colors.inkMuted, fontSize: 12, lineHeight: 18, marginTop: spacing.sm }, refresh: { backgroundColor: colors.ink, borderRadius: radius.pill, paddingHorizontal: 13, paddingVertical: 8 }, refreshText: { color: colors.white, fontSize: 12, fontWeight: '800' }, loader: { marginTop: spacing.lg }, error: { color: '#B42318', fontSize: 12, marginTop: 4 }, empty: { color: colors.inkMuted, fontSize: 12, marginTop: spacing.md }, document: { borderTopColor: colors.line, borderTopWidth: 1, marginTop: spacing.md, paddingTop: spacing.md }, documentSelected: { backgroundColor: '#FFF4ED', marginHorizontal: -6, paddingHorizontal: 6 }, status: { color: '#16794D', fontSize: 10, fontWeight: '900', letterSpacing: .8 }, documentTitle: { color: colors.ink, fontSize: 13, fontWeight: '800', marginTop: 3 }, meta: { color: colors.inkMuted, fontSize: 11, lineHeight: 16, marginTop: 2 }, detail: { borderTopColor: colors.ink, borderTopWidth: 1, marginTop: spacing.lg, paddingTop: spacing.md }, detailTitle: { color: colors.ink, fontSize: 16, fontWeight: '800', marginTop: spacing.sm }, field: { borderBottomColor: colors.line, borderBottomWidth: 1, paddingVertical: 6 }, fieldLabel: { color: colors.inkMuted, fontSize: 10, fontWeight: '800', textTransform: 'uppercase' }, fieldValue: { color: colors.ink, fontSize: 12, marginTop: 2 }, chunk: { borderTopColor: colors.line, borderTopWidth: 1, marginTop: spacing.md, paddingTop: spacing.md }, chunkTitle: { color: colors.ink, fontSize: 13, fontWeight: '800' }, preview: { color: colors.ink, fontSize: 12, lineHeight: 18, marginTop: spacing.sm }, pagination: { alignItems: 'center', flexDirection: 'row', justifyContent: 'space-between', marginTop: spacing.lg }, pageButton: { backgroundColor: colors.ink, borderRadius: radius.pill, paddingHorizontal: 12, paddingVertical: 8 }, pageButtonDisabled: { opacity: .4 }, pageButtonText: { color: colors.white, fontSize: 12, fontWeight: '800' }, pageLabel: { color: colors.inkMuted, fontSize: 12, fontWeight: '700' },
});
