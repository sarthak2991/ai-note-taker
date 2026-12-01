import * as DocumentPicker from 'expo-document-picker';
import { useCallback, useEffect, useState } from 'react';
import { ActivityIndicator, Alert, Linking, Modal, Platform, Pressable, ScrollView, StyleSheet, Text, TextInput, View } from 'react-native';

import {
  createFolder,
  decideApprovalGroup,
  editApprovalProposal,
  dismissInterruptedApproval,
  getLlamaParseCredentialStatus,
  getOperationMetrics,
  getNote,
  listAttachments,
  listApprovals,
  listFolders,
  listNotes,
  listNoteRevisions,
  reindexAttachment,
  reindexNote,
  retrieveUpdateCandidates,
  revertNoteRevision,
  setNoteTrashed,
  submitAssistantRequest,
  submitSelectedNoteUpdates,
  synchronizeNotes,
  uploadFile,
  getProviderCredentialStatus,
  updateNote,
  type Approval,
  type Attachment,
  type AssistantResult,
  type DriveFolder,
  type Note,
  type NoteRevision,
  type OperationMetrics,
  type UpdateCandidate,
} from '../api/client';
import { router } from 'expo-router';
import { colors, radius, spacing } from '../theme';
import { useNotifications } from '../notifications';
import { groupProposalApprovals, proposalGroupKey, pruneSelection } from './approval-actions';

type Props = {
  sessionToken: string;
};

type PendingNoteAction = {
  route: '/create' | '/update';
  prompt: string;
};

type AssistantRequestStatus =
  | { kind: 'idle' }
  | { kind: 'sending' }
  | { kind: 'complete'; message: string }
  | { kind: 'error'; message: string };

export function WorkspacePanel({ sessionToken }: Props) {
  const { notify, reportError } = useNotifications();
  const [notes, setNotes] = useState<Note[]>([]);
  const [attachments, setAttachments] = useState<Attachment[]>([]);
  const [folders, setFolders] = useState<DriveFolder[]>([]);
  const [selectedAttachmentIds, setSelectedAttachmentIds] = useState<string[]>([]);
  const [documentsPanelOpen, setDocumentsPanelOpen] = useState(false);
  const [documentsSelectionMode, setDocumentsSelectionMode] = useState(false);
  const [attachmentMenuOpen, setAttachmentMenuOpen] = useState(false);
  const [selected, setSelected] = useState<Note | null>(null);
  const [noteRevisions, setNoteRevisions] = useState<NoteRevision[]>([]);
  const [name, setName] = useState('');
  const [content, setContent] = useState('');
  const [assistantPrompt, setAssistantPrompt] = useState('');
  const [assistantResponseMode, setAssistantResponseMode] = useState<'notes' | 'general' | 'combined'>('notes');
  const [assistantResult, setAssistantResult] = useState<AssistantResult | null>(null);
  const [assistantRequestStatus, setAssistantRequestStatus] = useState<AssistantRequestStatus>({ kind: 'idle' });
  const [pendingNoteAction, setPendingNoteAction] = useState<PendingNoteAction | null>(null);
  const [actionNoteIds, setActionNoteIds] = useState<string[]>([]);
  const [actionSourceNoteIds, setActionSourceNoteIds] = useState<string[]>([]);
  const [actionSourceAttachmentIds, setActionSourceAttachmentIds] = useState<string[]>([]);
  const [updateCandidates, setUpdateCandidates] = useState<UpdateCandidate[]>([]);
  const [selectedCandidateChunkIds, setSelectedCandidateChunkIds] = useState<string[]>([]);
  const [actionDestination, setActionDestination] = useState<{ parentId?: string; knowledgeScope?: 'personal' | 'global' }>({ knowledgeScope: 'personal' });
  const [newFolderName, setNewFolderName] = useState('');
  const [approvals, setApprovals] = useState<Approval[]>([]);
  const [selectedApprovalIds, setSelectedApprovalIds] = useState<Record<string, string[]>>({});
  const [editingApproval, setEditingApproval] = useState<Approval | null>(null);
  const [editProposalContent, setEditProposalContent] = useState('');
  const [editProposalName, setEditProposalName] = useState('');
  const [savingProposalEdit, setSavingProposalEdit] = useState(false);
  const [selectedDraftApprovalId, setSelectedDraftApprovalId] = useState<string | null>(null);
  const [configuredProviders, setConfiguredProviders] = useState<Record<'groq' | 'gemini' | 'nvidia_nim' | 'openrouter', boolean>>({ groq: false, gemini: false, nvidia_nim: false, openrouter: false });
  const [hasLlamaParseCredential, setHasLlamaParseCredential] = useState(false);
  const [operationMetrics, setOperationMetrics] = useState<OperationMetrics | null>(null);
  const [busy, setBusy] = useState(true);
  const [message, setMessage] = useState<string | null>(null);

  const refresh = useCallback(async () => {
    await Promise.resolve();
    setBusy(true);
    try {
      await synchronizeNotes(sessionToken);
      const [nextNotes, nextAttachments, nextFolders, nextApprovals, providerStatuses, llamaParseCredential, metrics] = await Promise.all([
        listNotes(sessionToken),
        listAttachments(sessionToken),
        listFolders(sessionToken),
        listApprovals(sessionToken),
        Promise.all((['groq', 'gemini', 'nvidia_nim', 'openrouter'] as const).map(async (provider) => [provider, await getProviderCredentialStatus(sessionToken, provider)] as const)),
        getLlamaParseCredentialStatus(sessionToken),
        getOperationMetrics(sessionToken),
      ]);
      setNotes(nextNotes);
      setAttachments(nextAttachments);
      setFolders(nextFolders);
      setApprovals(nextApprovals);
      setSelectedApprovalIds((current) => pruneSelection(current, nextApprovals));
      setConfiguredProviders(Object.fromEntries(providerStatuses.map(([provider, status]) => [provider, status.configured])) as Record<'groq' | 'gemini' | 'nvidia_nim' | 'openrouter', boolean>);
      setHasLlamaParseCredential(llamaParseCredential.configured);
      setOperationMetrics(metrics);
      setMessage(null);
    } catch (error) {
      reportError(error, 'Load workspace');
    } finally {
      setBusy(false);
    }
  }, [reportError, sessionToken]);

  useEffect(() => {
    let active = true;
    void synchronizeNotes(sessionToken).then(() => Promise.all([
      listNotes(sessionToken),
      listAttachments(sessionToken),
      listFolders(sessionToken),
      listApprovals(sessionToken),
      Promise.all((['groq', 'gemini', 'nvidia_nim', 'openrouter'] as const).map(async (provider) => [provider, await getProviderCredentialStatus(sessionToken, provider)] as const)),
      getLlamaParseCredentialStatus(sessionToken),
      getOperationMetrics(sessionToken),
    ]))
      .then(([nextNotes, nextAttachments, nextFolders, nextApprovals, providerStatuses, llamaParseCredential, metrics]) => {
        if (!active) return;
        setNotes(nextNotes);
        setAttachments(nextAttachments);
        setFolders(nextFolders);
        setApprovals(nextApprovals);
        setSelectedApprovalIds((current) => pruneSelection(current, nextApprovals));
        setConfiguredProviders(Object.fromEntries(providerStatuses.map(([provider, status]) => [provider, status.configured])) as Record<'groq' | 'gemini' | 'nvidia_nim' | 'openrouter', boolean>);
        setHasLlamaParseCredential(llamaParseCredential.configured);
        setOperationMetrics(metrics);
        setMessage(null);
      })
      .catch((error: unknown) => {
        if (active) {
          reportError(error, 'Load workspace');
        }
      })
      .finally(() => {
        if (active) setBusy(false);
      });
    return () => {
      active = false;
    };
  }, [reportError, sessionToken]);

  const openNote = async (note: Note) => {
    setBusy(true);
    try {
      const loaded = await getNote(sessionToken, note.id);
      setSelected(loaded);
      setName(loaded.name);
      setContent(loaded.content ?? '');
      try {
        setNoteRevisions(await listNoteRevisions(sessionToken, note.id));
      } catch {
        // History is optional: Drive may not expose a prior readable revision.
        setNoteRevisions([]);
      }
    } catch (error) {
      reportError(error, 'Open note');
    } finally {
      setBusy(false);
    }
  };

  const saveNote = async () => {
    if (!selected) return;
    setBusy(true);
    try {
      const note = await updateNote(sessionToken, selected.id, { name, content });
      setSelected({ ...note, content });
      try {
        setNoteRevisions(await listNoteRevisions(sessionToken, selected.id));
      } catch {
        setNoteRevisions([]);
      }
      setMessage('Saved to Google Drive.');
      await refresh();
    } catch (error) {
      reportError(error, 'Save note');
      setBusy(false);
    }
  };

  const revertNote = async (revision: NoteRevision) => {
    if (!selected) return;
    setBusy(true);
    try {
      const note = await revertNoteRevision(sessionToken, selected.id, revision);
      const restored = await getNote(sessionToken, selected.id);
      setSelected(restored);
      setName(restored.name);
      setContent(restored.content ?? '');
      try {
        setNoteRevisions(await listNoteRevisions(sessionToken, selected.id));
      } catch {
        setNoteRevisions([]);
      }
      setMessage(`Restored Drive version ${note.revision_id ?? revision.id}.`);
      await refresh();
    } catch (error) {
      reportError(error, 'Restore Drive version');
      setBusy(false);
    }
  };

  const toggleTrash = async (note: Note) => {
    setBusy(true);
    try {
      await setNoteTrashed(sessionToken, note.id, !note.trashed);
      if (selected?.id === note.id) setSelected(null);
      await refresh();
    } catch (error) {
      reportError(error, 'Change trash state');
      setBusy(false);
    }
  };

  const sync = async () => {
    setBusy(true);
    try {
      const result = await synchronizeNotes(sessionToken);
      setMessage(
        `Sync found ${result.items_seen} items, added ${result.notes_added} notes, and refreshed ${result.notes_updated} changed notes.`,
      );
      await refresh();
    } catch (error) {
      reportError(error, 'Sync Google Drive');
      setBusy(false);
    }
  };

  const reindex = async (kind: 'note' | 'attachment', id: string) => {
    setBusy(true);
    try {
      if (kind === 'note') {
        await reindexNote(sessionToken, id);
      } else {
        await reindexAttachment(sessionToken, id);
      }
      setMessage(`${kind === 'note' ? 'Note' : 'Attachment'} re-indexed.`);
      await refresh();
    } catch (error) {
      reportError(error, 'Re-index file');
      setBusy(false);
    }
  };

  const addImage = async () => {
    setAttachmentMenuOpen(false);
    const result = await DocumentPicker.getDocumentAsync({ copyToCacheDirectory: true, type: 'image/*' });
    if (result.canceled) return;
    setBusy(true);
    try {
      const asset = result.assets[0];
      const response = await fetch(asset.uri);
      const uploaded = await uploadFile(sessionToken, {
        name: asset.name,
        mimeType: asset.mimeType ?? 'application/octet-stream',
        content: await response.arrayBuffer(),
        knowledgeScope: 'personal',
      });
      await sync();
      const latestAttachments = await listAttachments(sessionToken);
      const uploadedAttachment = latestAttachments.find((attachment) => attachment.drive_file_id === uploaded.drive_file_id);
      if (uploadedAttachment) {
        setSelectedAttachmentIds((ids) => ids.includes(uploadedAttachment.id) ? ids : [...ids, uploadedAttachment.id]);
      }
      setMessage(`${asset.name} added to the assistant.`);
    } catch (error) {
      reportError(error, 'Add image');
      setBusy(false);
    }
  };

  const askAssistant = async (
    route?: string,
    responseMode?: 'notes' | 'general' | 'combined',
    promptOverride?: string,
    noteIds?: string[],
    sourceNoteIds?: string[],
    sourceAttachmentIds?: string[],
    selectedChunkIds?: string[],
    destination?: { parentId?: string; knowledgeScope?: 'personal' | 'global' },
  ) => {
    const requestPrompt = promptOverride ?? assistantPrompt;
    if (!requestPrompt.trim() || assistantRequestStatus.kind === 'sending') return false;
    setAssistantRequestStatus({ kind: 'sending' });
    setMessage('Assistant request sent. Preparing your response…');
    setBusy(true);
    try {
      const result = await submitAssistantRequest(sessionToken, {
        prompt: requestPrompt.trim(),
        note_ids: noteIds ?? (selected ? [selected.id] : []),
        ...(sourceNoteIds ? { source_note_ids: sourceNoteIds } : {}),
        ...(selectedChunkIds ? { selected_chunk_ids: selectedChunkIds } : {}),
        attachment_ids: sourceAttachmentIds ?? selectedAttachmentIds,
        ...(destination?.parentId ? { parent_id: destination.parentId } : {}),
        ...(destination?.knowledgeScope ? { knowledge_scope: destination.knowledgeScope } : {}),
        grounding_scope: 'selected',
        ...(route ? { route } : {}),
        ...(responseMode ? { response_mode: responseMode } : {}),
        ...(selectedDraftApprovalId ? { draft_approval_id: selectedDraftApprovalId } : {}),
      });
      setAssistantResult(result);
      setMessage(
        result.kind === 'proposal'
          ? 'Review the assistant proposal before approving it.'
          : 'Assistant response completed.',
      );
      setAssistantRequestStatus({
        kind: 'complete',
        message: result.kind === 'proposal'
          ? 'API response received — review the proposal below.'
          : 'API response received — your answer is shown below.',
      });
      await refresh();
      return true;
    } catch (error) {
      reportError(error, 'Assistant request');
      setAssistantRequestStatus({ kind: 'idle' });
      setBusy(false);
      return false;
    }
  };

  const beginNoteAction = (route: PendingNoteAction['route'], promptOverride?: string) => {
    const requestPrompt = promptOverride ?? assistantPrompt;
    setActionNoteIds([]);
    setUpdateCandidates([]);
    setSelectedCandidateChunkIds([]);
    setActionSourceNoteIds([]);
    setActionSourceAttachmentIds(
      route === '/create'
        ? selectedAttachmentIds.filter(
          (id) => attachments.find((attachment) => attachment.id === id)?.extraction_status !== 'unsupported',
        )
        : selectedAttachmentIds.filter((id) => attachments.find((attachment) => attachment.id === id)?.mime_type.startsWith('image/')),
    );
    setActionDestination({ knowledgeScope: 'personal' });
    setPendingNoteAction({ route, prompt: requestPrompt.trim() });
    if (route === '/update' && requestPrompt.trim()) {
      void retrieveUpdateCandidates(sessionToken, requestPrompt.trim())
        .then((candidates) => {
          setUpdateCandidates(candidates);
          setSelectedCandidateChunkIds(candidates.map((candidate) => candidate.chunk_id));
          setActionNoteIds([...new Set(candidates.map((candidate) => candidate.note_id))].slice(0, 10));
        })
        .catch((error) => reportError(error, 'Load update targets'));
    }
  };

  const toggleActionNote = (noteId: string) => {
    setActionNoteIds((ids) => {
      if (ids.includes(noteId)) return ids.filter((id) => id !== noteId);
      if (sourceCount(actionSourceNoteIds, actionSourceAttachmentIds) >= 10) {
      notify({ severity: 'warning', action: 'Choose sources', title: 'Choose fewer sources', message: 'Select at most 10 sources for an action.' });
        return ids;
      }
      return [...ids, noteId];
    });
  };

  const toggleCandidateChunk = (candidate: UpdateCandidate) => {
    setSelectedCandidateChunkIds((ids) => ids.includes(candidate.chunk_id)
      ? ids.filter((id) => id !== candidate.chunk_id)
      : [...ids, candidate.chunk_id]);
  };

  const sourceCount = (sourceNoteIds: string[], sourceAttachmentIds: string[]) => (
    new Set([
      ...(pendingNoteAction?.route === '/update' ? actionNoteIds : []),
      ...sourceNoteIds,
    ]).size + sourceAttachmentIds.length
  );

  const queueSourceIndexing = async (
    source: Note | Attachment,
    kind: 'note' | 'attachment',
  ) => {
    if (source.extraction_status === 'indexed') return;
    if (source.extraction_status === 'unsupported') {
      notify({ severity: 'warning', action: 'Choose source', title: 'File type not supported', message: 'This file type can’t be indexed. Choose a supported file and try again.' });
      return;
    }
    if (['pending', 'extracting', 'chunking', 'embedding'].includes(source.extraction_status ?? '')) {
      setMessage(`${source.name} is still indexing. You can create a note when indexing finishes.`);
      return;
    }
    try {
      if (kind === 'note') {
        const indexedNote = await reindexNote(sessionToken, source.id);
        setNotes((values) => (
          values.map((value) => value.id === indexedNote.id ? indexedNote : value)
        ));
      } else {
        const indexedAttachment = await reindexAttachment(sessionToken, source.id);
        setAttachments((values) => (
          values.map((value) => value.id === indexedAttachment.id ? indexedAttachment : value)
        ));
      }
      setMessage(`${source.name} is being indexed. You can create a note when indexing finishes.`);
    } catch (error) {
      reportError(error, 'Queue file for indexing');
    }
  };

  const unindexedCreateSources = () => [
    ...notes
      .filter((note) => actionSourceNoteIds.includes(note.id) && note.extraction_status !== 'indexed')
      .map((source) => ({ source, kind: 'note' as const })),
    ...attachments
      .filter((attachment) => actionSourceAttachmentIds.includes(attachment.id) && attachment.extraction_status !== 'indexed')
      .map((source) => ({ source, kind: 'attachment' as const })),
  ];

  const toggleActionSourceNote = (noteId: string) => {
    setActionSourceNoteIds((ids) => {
      if (ids.includes(noteId)) return ids.filter((id) => id !== noteId);
      if (sourceCount([...ids, noteId], actionSourceAttachmentIds) > 10) {
        notify({ severity: 'warning', action: 'Choose sources', title: 'Choose fewer sources', message: 'Select at most 10 sources for an action.' });
        return ids;
      }
      return [...ids, noteId];
    });
    const note = notes.find((value) => value.id === noteId);
    if (note && !actionSourceNoteIds.includes(noteId)) {
      void queueSourceIndexing(note, 'note');
    }
  };

  const toggleActionSourceAttachment = (attachmentId: string) => {
    setActionSourceAttachmentIds((ids) => {
      if (ids.includes(attachmentId)) return ids.filter((id) => id !== attachmentId);
      if (sourceCount(actionSourceNoteIds, [...ids, attachmentId]) > 10) {
        notify({ severity: 'warning', action: 'Choose sources', title: 'Choose fewer sources', message: 'Select at most 10 sources for an action.' });
        return ids;
      }
      return [...ids, attachmentId];
    });
    const attachment = attachments.find((value) => value.id === attachmentId);
    if (attachment && !actionSourceAttachmentIds.includes(attachmentId) && pendingNoteAction?.route === '/create') {
      void queueSourceIndexing(attachment, 'attachment');
    }
  };

  const submitNoteAction = async () => {
    if (!pendingNoteAction) return;
    const unindexedSources = pendingNoteAction.route === '/create' ? unindexedCreateSources() : [];
    if (unindexedSources.length) {
      for (const { source, kind } of unindexedSources) {
        void queueSourceIndexing(source, kind);
      }
      setMessage(
        `${unindexedSources.map(({ source }) => source.name).join(', ')} must finish indexing before creating a note.`,
      );
      return;
    }
    if (pendingNoteAction.route === '/update' && actionNoteIds.length === 0) {
      notify({ severity: 'warning', action: 'Choose note', title: 'Choose a note', message: 'Select at least one note to update, then try again.' });
      return;
    }
    if (pendingNoteAction.route === '/update' && actionNoteIds.length > 1) {
      setBusy(true);
      try {
        const result = await submitSelectedNoteUpdates(sessionToken, {
          prompt: pendingNoteAction.prompt,
          note_ids: actionNoteIds,
          source_note_ids: actionSourceNoteIds,
          attachment_ids: actionSourceAttachmentIds,
          selected_chunk_ids: selectedCandidateChunkIds,
        });
        setMessage(`Review ${result.results.length} update proposals before approving them.`);
        setPendingNoteAction(null);
        await refresh();
      } catch (error) {
        reportError(error, 'Create update proposals');
        setBusy(false);
      }
      return;
    }
    const submitted = await askAssistant(
      pendingNoteAction.route,
      undefined,
      pendingNoteAction.prompt,
      actionNoteIds,
      actionSourceNoteIds,
      actionSourceAttachmentIds,
      pendingNoteAction.route === '/update' ? selectedCandidateChunkIds : undefined,
      pendingNoteAction.route === '/create' ? actionDestination : undefined,
    );
    if (submitted) setPendingNoteAction(null);
  };

  const createWorkspaceFolder = async () => {
    if (!newFolderName.trim()) return;
    setBusy(true);
    try {
      const folder = await createFolder(sessionToken, { name: newFolderName.trim() });
      setNewFolderName('');
      setActionDestination({ parentId: folder.drive_file_id });
      setMessage(`Folder ${folder.name} created and selected.`);
      await refresh();
    } catch (error) {
      reportError(error, 'Create folder');
      setBusy(false);
    }
  };

  const moveSelectedNote = async (folderId: string) => {
    if (!selected) return;
    setBusy(true);
    try {
      const note = await updateNote(sessionToken, selected.id, { parent_id: folderId });
      setSelected(note);
      setMessage(`Moved to ${folders.find((folder) => folder.drive_file_id === folderId)?.name ?? 'folder'}.`);
      await refresh();
    } catch (error) {
      reportError(error, 'Move note');
      setBusy(false);
    }
  };

  const addAnswerToNote = () => {
    if (!assistantResult?.answer) return;
    const enrichmentPrompt = `Incorporate this assistant answer into the selected note where it improves the document. `
      + `Preserve accurate existing content and return a complete proposed revision.\n\n`
      + `ANSWER TO INCORPORATE:\n${assistantResult.answer}`;
    setAssistantPrompt(enrichmentPrompt);
    beginNoteAction('/update', enrichmentPrompt);
  };

  const proposalValue = (approval: Approval): Record<string, unknown> => approval.edited_proposal ?? approval.proposal;

  const toggleApprovalSelection = (approval: Approval) => {
    const key = proposalGroupKey(approval);
    setSelectedApprovalIds((current) => {
      const selected = new Set(current[key] ?? []);
      if (selected.has(approval.id)) selected.delete(approval.id);
      else selected.add(approval.id);
      return { ...current, [key]: [...selected] };
    });
  };

  const openApprovalEdit = (approval: Approval) => {
    const proposal = proposalValue(approval);
    const patches = Array.isArray(proposal.patches) ? proposal.patches : [];
    const patch = patches[0] && typeof patches[0] === 'object' ? patches[0] as Record<string, unknown> : null;
    setEditingApproval(approval);
    setEditProposalContent(typeof proposal.content === 'string'
      ? proposal.content
      : typeof patch?.content === 'string' ? patch.content : '');
    setEditProposalName(typeof proposal.name === 'string' ? proposal.name : '');
  };

  const saveApprovalEdit = async () => {
    if (!editingApproval) return;
    setSavingProposalEdit(true);
    try {
      const values = editingApproval.operation === 'create_note'
        ? { content: editProposalContent, name: editProposalName }
        : { content: editProposalContent };
      await editApprovalProposal(sessionToken, editingApproval.id, values);
      setEditingApproval(null);
      setMessage('Proposal edit saved.');
      await refresh();
    } catch (error) {
      reportError(error, 'Save proposal edit');
    } finally {
      setSavingProposalEdit(false);
    }
  };

  const approveProposalGroup = (group: Approval[]) => {
    const key = proposalGroupKey(group[0]);
    const selected = selectedApprovalIds[key] ?? [];
    if (!selected.length) return;
    const unchecked = group.length - selected.length;
    const subject = group[0].operation === 'create_note'
      ? 'this new note'
      : group[0].operation === 'update_note' ? 'this note' : 'this change';
    Alert.alert(
      'Confirm proposal decision',
      `Approve ${selected.length} selected change${selected.length === 1 ? '' : 's'} for ${subject}? ${unchecked} unchecked change${unchecked === 1 ? '' : 's'} will be rejected.`,
      [
        { text: 'Cancel', style: 'cancel' },
        {
          text: 'Confirm',
          onPress: () => {
            void (async () => {
              setBusy(true);
              try {
                await decideApprovalGroup(sessionToken, group.map((approval) => approval.id), selected);
                setMessage(`Applied ${selected.length} proposal${selected.length === 1 ? '' : 's'}; rejected ${unchecked} unchecked.`);
                await refresh();
              } catch (error) {
                reportError(error, 'Apply proposal decision');
                setBusy(false);
              }
            })();
          },
        },
      ],
    );
  };

  const dismissInterrupted = async (approvalId: string) => {
    setBusy(true);
    try {
      await dismissInterruptedApproval(sessionToken, approvalId);
      setMessage('Interrupted proposal dismissed. Submit a new proposal if needed.');
      await refresh();
    } catch (error) {
      reportError(error, 'Dismiss proposal');
      setBusy(false);
    }
  };

  const openDocuments = (selectionMode: boolean) => {
    setDocumentsSelectionMode(selectionMode);
    setDocumentsPanelOpen(true);
  };

  return (
    <View style={styles.panel}>
      <View style={styles.headingRow}>
        <View>
          <Text style={styles.kicker}>YOUR LIBRARY</Text>
          <Text style={styles.heading}>Notes workspace</Text>
        </View>
        {busy ? <ActivityIndicator color={colors.ink} /> : null}
      </View>
      <View style={styles.toolbar}>
        <SmallButton label="Sync Drive" onPress={sync} secondary />
        <SmallButton label="Configure keys" onPress={() => router.push('/keys')} secondary />
      </View>
      {message ? <Text style={styles.message}>{message}</Text> : null}
      {operationMetrics ? (
        <Text style={styles.operationSummary}>
          Indexing: {operationMetrics.indexed_jobs}/{operationMetrics.total_jobs} complete
          {operationMetrics.retryable_failures
            ? ` · ${operationMetrics.retryable_failures} recoverable failure${operationMetrics.retryable_failures === 1 ? '' : 's'}`
            : ''}
        </Text>
      ) : null}

      <View style={styles.noteList}>
        {notes.length === 0 && !busy ? <Text style={styles.empty}>No notes yet.</Text> : null}
        {notes.map((note) => (
          <Pressable key={note.id} onPress={() => void openNote(note)} style={styles.noteRow}>
            <View style={styles.noteCopy}>
              <Text style={styles.noteName}>{note.name}</Text>
              <Text style={styles.noteMeta}>
                {note.trashed
                  ? 'In trash'
                  : `${note.knowledge_scope} · ${note.extraction_status ?? 'pending'}`}
              </Text>
            </View>
            {!note.trashed && note.extraction_status !== 'unsupported' ? (
              <Pressable onPress={() => void reindex('note', note.id)} style={styles.textButton}>
                <Text style={styles.textButtonLabel}>Re-index</Text>
              </Pressable>
            ) : null}
            <Pressable onPress={() => void toggleTrash(note)} style={styles.textButton}>
              <Text style={styles.textButtonLabel}>{note.trashed ? 'Restore' : 'Trash'}</Text>
            </Pressable>
          </Pressable>
        ))}
      </View>

      {selected ? (
        <View style={styles.editor}>
          <Text style={styles.subheading}>Edit note</Text>
          <TextInput
            accessibilityLabel="Note name"
            onChangeText={setName}
            placeholder="Note name"
            style={styles.input}
            value={name}
          />
          <TextInput
            accessibilityLabel="Note content"
            multiline
            onChangeText={setContent}
            placeholder="Start writing…"
            style={[styles.input, styles.bodyInput]}
            textAlignVertical="top"
            value={content}
          />
          <SmallButton label="Save to Drive" onPress={saveNote} />
          {folders.length ? (
            <View style={styles.toolbar}>
              {folders.filter((folder) => folder.drive_file_id !== selected.parent_ids[0]).map((folder) => (
                <SmallButton
                  key={folder.drive_file_id}
                  label={`Move to ${folder.name}`}
                  onPress={() => void moveSelectedNote(folder.drive_file_id)}
                  secondary
                />
              ))}
            </View>
          ) : null}
          {noteRevisions.length ? (
            <View style={styles.versionHistory}>
              <Text style={styles.helper}>Drive version history</Text>
              {noteRevisions.map((revision) => (
                <SmallButton
                  key={revision.id}
                  label={`Revert to ${revision.modified_at ? new Date(revision.modified_at).toLocaleString() : 'earlier version'}`}
                  onPress={() => void revertNote(revision)}
                  secondary
                />
              ))}
            </View>
          ) : null}
        </View>
      ) : null}

      <View style={styles.assistant}>
        <Text style={styles.subheading}>Assistant</Text>
        <Text style={styles.helper}>
          {selected
            ? `Grounding requests in ${selected.name}${selectedAttachmentIds.length ? ' and selected attachments.' : '.'}`
            : selectedAttachmentIds.length
              ? 'Grounding read-only requests in selected attachments.'
              : 'Select a note or attachment for grounded answers and summaries.'}
        </Text>
        <View style={styles.assistantComposer}>
          <TextInput
            accessibilityLabel="Assistant request"
            multiline
            onChangeText={setAssistantPrompt}
            onSubmitEditing={() => void askAssistant('answer_from_notes', assistantResponseMode)}
            onKeyPress={Platform.OS === 'web' ? (event) => {
              if (event.nativeEvent.key === 'Enter') {
                event.preventDefault();
                void askAssistant('answer_from_notes', assistantResponseMode);
              }
            } : undefined}
            placeholder="Ask about the selected note, then press Enter to send…"
            returnKeyType="send"
            submitBehavior="submit"
            style={[styles.input, styles.assistantInput]}
            textAlignVertical="top"
            value={assistantPrompt}
          />
          <Pressable
            accessibilityLabel="Add attachment"
            accessibilityRole="button"
            disabled={busy}
            onPress={() => setAttachmentMenuOpen(true)}
            style={[styles.composerButton, styles.addImageButton, busy && styles.buttonDisabled]}
          >
            <Text style={styles.addImageText}>+</Text>
          </Pressable>
          <Pressable
            accessibilityLabel="Send assistant request"
            accessibilityRole="button"
            disabled={busy || assistantRequestStatus.kind === 'sending'}
            onPress={() => void askAssistant('answer_from_notes', assistantResponseMode)}
            style={[styles.composerButton, styles.sendButton, (busy || assistantRequestStatus.kind === 'sending') && styles.buttonDisabled]}
          >
            <Text style={styles.sendButtonText}>↵</Text>
          </Pressable>
        </View>
        {assistantRequestStatus.kind !== 'idle' ? (
          <Text accessibilityLiveRegion="polite" accessibilityRole="status" style={styles.assistantStatus}>
            {assistantRequestStatus.kind === 'sending' ? 'Request sent to the API — the assistant is working…' : assistantRequestStatus.message}
          </Text>
        ) : null}
        <View style={styles.toolbar}>
          <SmallButton label="From notes" onPress={() => setAssistantResponseMode('notes')} secondary={assistantResponseMode !== 'notes'} />
          <SmallButton label="General" onPress={() => setAssistantResponseMode('general')} secondary={assistantResponseMode !== 'general'} />
          <SmallButton label="Combined" onPress={() => setAssistantResponseMode('combined')} secondary={assistantResponseMode !== 'combined'} />
          <SmallButton label="Documents" onPress={() => openDocuments(false)} secondary />
        </View>
        <Text style={styles.helper}>
          {hasLlamaParseCredential
            ? 'A personal LlamaParse key is active for your PDF extraction.'
            : 'Add your personal LlamaParse key to extract PDFs.'}
        </Text>
        {pendingNoteAction ? (
          <View style={styles.actionSelection}>
            {pendingNoteAction.route === '/update' ? (
              <>
                <Text style={styles.subheading}>Notes to update</Text>
                <Text style={styles.helper}>
                  Suggested notes are preselected. Select or deselect notes and matching sections before proposing.
                </Text>
                {updateCandidates.map((candidate) => (
                  <Pressable
                    accessibilityLabel={`Toggle suggested section ${candidate.name}`}
                    key={candidate.chunk_id}
                    onPress={() => toggleCandidateChunk(candidate)}
                    style={styles.noteRow}
                  >
                    <View style={styles.noteCopy}>
                      <Text style={styles.noteName}>{candidate.name} — {candidate.section_path.join(' > ') || 'Document'}</Text>
                      <Text style={styles.noteMeta}>{selectedCandidateChunkIds.includes(candidate.chunk_id) ? 'Selected evidence section' : 'Excluded evidence section'} · {candidate.excerpt}</Text>
                    </View>
                  </Pressable>
                ))}
                {notes.length ? notes.filter((note) => !note.trashed).map((note) => {
                  const selectedForAction = actionNoteIds.includes(note.id);
                  return (
                    <Pressable
                      accessibilityLabel={`Select ${note.name} to update`}
                      key={note.id}
                      onPress={() => toggleActionNote(note.id)}
                      style={styles.noteRow}
                    >
                      <View style={styles.noteCopy}>
                        <Text style={styles.noteName}>{note.name}</Text>
                        <Text style={styles.noteMeta}>{selectedForAction ? 'Selected for update' : 'Select to update'}</Text>
                      </View>
                    </Pressable>
                  );
                }) : <Text style={styles.empty}>No notes are available to update.</Text>}
              </>
            ) : null}
            <Text style={styles.subheading}>Sources</Text>
            <Text style={styles.helper}>
              {pendingNoteAction.route === '/update'
                ? 'Choose supporting indexed notes. Update targets are included automatically.'
                : 'Choose indexed supported attachments for the new-note proposal. Existing notes are not create sources.'}
            </Text>
            {pendingNoteAction.route === '/update' && notes.filter((note) => !note.trashed).map((note) => {
              const selectedAsSource = actionSourceNoteIds.includes(note.id);
              return (
                <Pressable
                  accessibilityLabel={`Use ${note.name} as a source`}
                  key={`source-note-${note.id}`}
                  onPress={() => toggleActionSourceNote(note.id)}
                  style={styles.noteRow}
                >
                  <View style={styles.noteCopy}>
                    <Text style={styles.noteName}>{note.name}</Text>
                    <Text style={styles.noteMeta}>{selectedAsSource ? 'Selected source' : 'Use as source'}</Text>
                  </View>
                </Pressable>
              );
            })}
            {pendingNoteAction.route === '/update' && attachments
              .filter((attachment) => !attachment.trashed && attachment.mime_type.startsWith('image/'))
              .map((attachment) => {
                const selectedAsImage = actionSourceAttachmentIds.includes(attachment.id);
                return (
                  <Pressable
                    accessibilityLabel={`Use ${attachment.name} as an image for update`}
                    key={`update-image-${attachment.id}`}
                    onPress={() => toggleActionSourceAttachment(attachment.id)}
                    style={styles.noteRow}
                  >
                    <View style={styles.noteCopy}>
                      <Text style={styles.noteName}>{attachment.name}</Text>
                      <Text style={styles.noteMeta}>{selectedAsImage ? 'Selected image (vision model)' : 'Use image for update'}</Text>
                    </View>
                  </Pressable>
                );
              })}
            {pendingNoteAction.route === '/create' && attachments
              .filter((attachment) => !attachment.trashed && attachment.extraction_status !== 'unsupported')
              .map((attachment) => {
              const selectedAsSource = actionSourceAttachmentIds.includes(attachment.id);
              return (
                <Pressable
                  accessibilityLabel={`Use ${attachment.name} as a source`}
                  key={`source-attachment-${attachment.id}`}
                  onPress={() => toggleActionSourceAttachment(attachment.id)}
                  style={styles.noteRow}
                >
                  <View style={styles.noteCopy}>
                    <Text style={styles.noteName}>{attachment.name}</Text>
                    <Text style={styles.noteMeta}>{selectedAsSource ? 'Selected file source' : 'Use file as source'}</Text>
                  </View>
                </Pressable>
              );
            })}
            {pendingNoteAction.route === '/update' && !notes.some((note) => !note.trashed) ? (
              <Text style={styles.empty}>No indexed notes are available as sources.</Text>
            ) : null}
            {pendingNoteAction.route === '/create' && !attachments.some((attachment) => !attachment.trashed && attachment.extraction_status !== 'unsupported') ? (
              <Text style={styles.empty}>No supported attachments are available as sources.</Text>
            ) : null}
            {pendingNoteAction.route === '/create' ? (
              <>
                <Text style={styles.subheading}>Destination</Text>
                <View style={styles.toolbar}>
                  <SmallButton
                    label="My Notes"
                    onPress={() => setActionDestination({ knowledgeScope: 'personal' })}
                    secondary={actionDestination.knowledgeScope !== 'personal' || Boolean(actionDestination.parentId)}
                  />
                  <SmallButton
                    label="Global Knowledge"
                    onPress={() => setActionDestination({ knowledgeScope: 'global' })}
                    secondary={actionDestination.knowledgeScope !== 'global'}
                  />
                </View>
                {folders.map((folder) => (
                  <SmallButton
                    key={`destination-${folder.drive_file_id}`}
                    label={`Folder: ${folder.name}`}
                    onPress={() => setActionDestination({ parentId: folder.drive_file_id })}
                    secondary={actionDestination.parentId !== folder.drive_file_id}
                  />
                ))}
                <TextInput
                  accessibilityLabel="New folder name"
                  onChangeText={setNewFolderName}
                  placeholder="New folder name"
                  style={styles.input}
                  value={newFolderName}
                />
                <SmallButton label="Create and select folder" onPress={() => void createWorkspaceFolder()} secondary />
              </>
            ) : null}
            <View style={styles.toolbar}>
              <SmallButton
                label={pendingNoteAction.route === '/update' ? 'Propose selected update' : 'Propose new note'}
                onPress={() => void submitNoteAction()}
              />
              <SmallButton label="Cancel" onPress={() => setPendingNoteAction(null)} secondary />
            </View>
          </View>
        ) : null}
        <Text style={styles.helper}>Configure encrypted AI provider keys from the Configure keys screen. The assistant selects the best available provider and falls back when needed.</Text>
        {approvals.filter((value) => value.status === 'pending' && value.operation === 'create_note').length ? (
          <View>
            <Text style={styles.helper}>Optional draft context</Text>
            {approvals.filter((value) => value.status === 'pending' && value.operation === 'create_note').map((approval) => (
              <SmallButton
                key={approval.id}
                label={selectedDraftApprovalId === approval.id ? 'Draft selected ✓' : String(approval.proposal.name ?? approval.proposal.preview ?? 'Use pending draft')}
                onPress={() => setSelectedDraftApprovalId((current) => current === approval.id ? null : approval.id)}
                secondary
              />
            ))}
          </View>
        ) : null}
        <Text style={styles.helper}>
          Configured providers: {Object.entries(configuredProviders).filter(([, configured]) => configured).map(([provider]) => provider).join(', ') || 'none'}.
        </Text>
        {assistantResult?.answer ? (
          <View style={styles.assistantResult}>
            <Text style={styles.helper}>
              {assistantResult.response_mode === 'notes' ? 'From your notes' : assistantResult.response_mode === 'general' ? 'General AI answer' : 'Combined notes and general AI answer'}
            </Text>
            <Text style={styles.resultText}>{assistantResult.answer}</Text>
            <SmallButton label="Add to note" onPress={addAnswerToNote} secondary />
            {assistantResult.citations.length ? (
              <View>
                <Text style={styles.helper}>Sources:</Text>
                {assistantResult.citations.map((value) => value.url ? (
                  <Pressable
                    accessibilityLabel={`Open unverified source ${value.name}`}
                    key={value.source_ref}
                    onPress={() => {
                      void Linking.openURL(value.url!).catch(() => {
                        setMessage('The external source could not be opened.');
                      });
                    }}
                  >
                    <Text style={styles.helper}>
                      {value.name} (unverified external source)
                    </Text>
                  </Pressable>
                ) : (
                  <Text key={value.source_ref} style={styles.helper}>{value.name}</Text>
                ))}
              </View>
            ) : null}
          </View>
        ) : null}
        {groupProposalApprovals(approvals).map((group) => {
          const key = proposalGroupKey(group[0]);
          return (
            <ProposalReviewGroup
              approvals={group}
              busy={busy}
              key={key}
              selectedIds={selectedApprovalIds[key] ?? []}
              onApprove={() => approveProposalGroup(group)}
              onEdit={openApprovalEdit}
              onToggle={toggleApprovalSelection}
              onSelectAll={() => setSelectedApprovalIds((current) => ({ ...current, [key]: group.map((approval) => approval.id) }))}
              onClear={() => setSelectedApprovalIds((current) => ({ ...current, [key]: [] }))}
            />
          );
        })}
        {approvals.filter((value) => value.status === 'recovery_required').map((approval) => (
          <View key={approval.id} style={styles.approvalCard}>
            <Text style={styles.subheading}>Interrupted AI change</Text>
            <Text style={styles.helper}>
              This change may have been interrupted. It will not be retried automatically to avoid a duplicate Drive action.
            </Text>
            <SmallButton label="Dismiss safely" onPress={() => void dismissInterrupted(approval.id)} secondary />
          </View>
        ))}
        {approvals.filter((value) => value.status === 'failed').map((approval) => (
          <View key={approval.id} style={styles.approvalCard}>
            <Text style={styles.subheading}>AI change could not be applied</Text>
            <Text style={styles.helper}>{approval.error_message ?? 'Submit a fresh proposal to try again.'}</Text>
          </View>
        ))}
        {editingApproval ? (
          <Modal animationType="slide" onRequestClose={() => setEditingApproval(null)} transparent visible>
            <View style={styles.editPanelBackdrop}>
              <View style={styles.editPanel}>
                <Text style={styles.subheading}>Edit proposal</Text>
                <Text style={styles.helper}>Only the generated proposal content can be edited. The target, citations, and destination stay fixed.</Text>
                {editingApproval.operation === 'create_note' ? (
                  <TextInput
                    accessibilityLabel="Proposed note name"
                    onChangeText={setEditProposalName}
                    placeholder="Note name"
                    style={styles.input}
                    value={editProposalName}
                  />
                ) : null}
                <TextInput
                  accessibilityLabel="Proposed content"
                  multiline
                  onChangeText={setEditProposalContent}
                  placeholder="Proposed content"
                  style={[styles.input, styles.proposalEditInput]}
                  textAlignVertical="top"
                  value={editProposalContent}
                />
                <View style={styles.toolbar}>
                  <SmallButton label="Cancel" onPress={() => setEditingApproval(null)} secondary />
                  <SmallButton label={savingProposalEdit ? 'Saving…' : 'Save edit'} disabled={savingProposalEdit} onPress={() => void saveApprovalEdit()} />
                </View>
              </View>
            </View>
          </Modal>
        ) : null}
        {attachmentMenuOpen ? (
          <Modal animationType="fade" onRequestClose={() => setAttachmentMenuOpen(false)} transparent visible>
            <View style={styles.attachmentMenuBackdrop}>
              <View style={styles.attachmentMenu}>
                <Text style={styles.subheading}>Add to assistant</Text>
                <SmallButton label="Upload image" onPress={() => void addImage()} secondary />
                <SmallButton label="Attach indexed document" onPress={() => { setAttachmentMenuOpen(false); openDocuments(true); }} secondary />
                <SmallButton label="Cancel" onPress={() => setAttachmentMenuOpen(false)} secondary />
              </View>
            </View>
          </Modal>
        ) : null}
        {documentsPanelOpen ? (
          <Modal
            animationType="slide"
            onRequestClose={() => setDocumentsPanelOpen(false)}
            transparent
            visible
          >
            <View style={styles.documentsBackdrop}>
              <View style={styles.documentsPanel}>
                <View style={styles.headingRow}>
                  <Text style={styles.subheading}>Documents</Text>
                  <Pressable accessibilityRole="button" onPress={() => setDocumentsPanelOpen(false)} style={styles.textButton}>
                    <Text style={styles.textButtonLabel}>Close</Text>
                  </Pressable>
                </View>
                <Text style={styles.helper}>
                  {documentsSelectionMode
                    ? 'Choose indexed documents to attach to your next assistant request.'
                    : 'Review documents and their current indexing status.'}
                </Text>
                <ScrollView contentContainerStyle={styles.documentsList}>
                  {attachments.length ? attachments.map((attachment) => {
                    const status = attachment.extraction_status ?? 'pending';
                    const indexed = status === 'indexed';
                    const selectedForAssistant = selectedAttachmentIds.includes(attachment.id);
                    return (
                      <View key={attachment.id} style={[styles.documentRow, !indexed && styles.disabledRow]}>
                        <View style={styles.noteCopy}>
                          <Text style={styles.noteName}>{attachment.name}</Text>
                          <Text style={styles.noteMeta}>{attachment.mime_type} · Indexing: {status}</Text>
                        </View>
                        {documentsSelectionMode && indexed ? (
                          <Pressable
                            accessibilityLabel={`${selectedForAssistant ? 'Remove' : 'Attach'} ${attachment.name}`}
                            accessibilityRole="button"
                            onPress={() => setSelectedAttachmentIds((ids) => ids.includes(attachment.id) ? ids.filter((id) => id !== attachment.id) : [...ids, attachment.id])}
                            style={styles.textButton}
                          >
                            <Text style={styles.textButtonLabel}>{selectedForAssistant ? 'Attached' : 'Attach'}</Text>
                          </Pressable>
                        ) : !indexed && status !== 'unsupported' ? (
                          <Pressable accessibilityRole="button" onPress={() => void reindex('attachment', attachment.id)} style={styles.textButton}>
                            <Text style={styles.textButtonLabel}>Re-index</Text>
                          </Pressable>
                        ) : null}
                      </View>
                    );
                  }) : <Text style={styles.empty}>No documents have been added yet.</Text>}
                </ScrollView>
              </View>
            </View>
          </Modal>
        ) : null}
      </View>

    </View>
  );
}

function ProposalReviewGroup({
  approvals,
  busy,
  selectedIds,
  onApprove,
  onClear,
  onEdit,
  onSelectAll,
  onToggle,
}: {
  approvals: Approval[];
  busy: boolean;
  selectedIds: string[];
  onApprove: () => void;
  onClear: () => void;
  onEdit: (approval: Approval) => void;
  onSelectAll: () => void;
  onToggle: (approval: Approval) => void;
}) {
  const first = approvals[0];
  const title = first.operation === 'create_note'
    ? 'Create note proposal'
    : first.operation === 'update_note'
      ? `Changes for ${textValue(recordValue((first.edited_proposal ?? first.proposal).before)?.name) ?? 'selected note'}`
      : `${first.operation.replaceAll('_', ' ')} proposal`;
  return (
    <View style={styles.approvalCard}>
      <Text style={styles.subheading}>{title}</Text>
      <Text style={styles.helper}>{selectedIds.length} of {approvals.length} selected. Unchecked proposals will be rejected after confirmation.</Text>
      <View style={styles.toolbar}>
        <SmallButton label="Select all" onPress={onSelectAll} secondary disabled={busy} />
        <SmallButton label="Clear" onPress={onClear} secondary disabled={busy} />
      </View>
      {approvals.map((approval) => (
        <ProposalSelectionRow
          approval={approval}
          checked={selectedIds.includes(approval.id)}
          key={approval.id}
          onEdit={() => onEdit(approval)}
          onToggle={() => onToggle(approval)}
        />
      ))}
      <SmallButton
        disabled={busy || selectedIds.length === 0}
        label={`Approve selected (${selectedIds.length})`}
        onPress={onApprove}
      />
    </View>
  );
}

function ProposalSelectionRow({
  approval,
  checked,
  onEdit,
  onToggle,
}: {
  approval: Approval;
  checked: boolean;
  onEdit: () => void;
  onToggle: () => void;
}) {
  const proposal = approval.edited_proposal ?? approval.proposal;
  const before = recordValue(proposal.before);
  const patches = Array.isArray(proposal.patches) ? proposal.patches : [];
  const patch = recordValue(patches[0]);
  const patchSection = textValue(patch?.section);
  const patchContent = textValue(patch?.content);
  const currentName = textValue(before?.name) ?? (approval.operation === 'create_note' ? 'New note' : 'Selected note');
  const currentContent = textValue(before?.content);
  const proposedName = textValue(proposal.name) ?? currentName;
  const proposedContent = textValue(proposal.content) ?? patchContent ?? 'No content change';
  const editable = approval.operation === 'create_note' || (
    approval.operation === 'update_note' && (patch?.operation === 'add' || patch?.operation === 'replace')
  );
  return (
    <View style={styles.proposalRow}>
      <Pressable
        accessibilityLabel={`Select proposal ${patchSection ?? proposedName}`}
        accessibilityRole="checkbox"
        accessibilityState={{ checked }}
        onPress={onToggle}
        style={styles.checkbox}
      >
        <Text style={styles.checkboxText}>{checked ? '☑' : '☐'}</Text>
      </Pressable>
      <View style={styles.proposalCopy}>
        <Text style={styles.noteName}>{patchSection ? `${currentName} · ${patchSection}` : proposedName}</Text>
        <Text style={styles.helper}>{textValue(proposal.preview) ?? 'Review this proposed change.'}</Text>
        <Text style={styles.comparisonBody}>{currentContent ? `Current: ${currentContent}` : 'Current: no content'} </Text>
        <Text style={styles.comparisonBody}>Proposed: {proposedContent}</Text>
      </View>
      {editable ? <SmallButton label="Edit" onPress={onEdit} secondary /> : null}
    </View>
  );
}

function recordValue(value: unknown): Record<string, unknown> | null {
  return value !== null && typeof value === 'object' && !Array.isArray(value)
    ? (value as Record<string, unknown>)
    : null;
}

function textValue(value: unknown): string | null {
  return typeof value === 'string' ? value : null;
}

function SmallButton({
  label,
  onPress,
  secondary = false,
  disabled = false,
}: {
  label: string;
  onPress: () => void;
  secondary?: boolean;
  disabled?: boolean;
}) {
  return (
    <Pressable
      accessibilityRole="button"
      disabled={disabled}
      onPress={onPress}
      style={[styles.smallButton, secondary && styles.secondaryButton, disabled && styles.buttonDisabled]}
    >
      <Text style={[styles.smallButtonLabel, secondary && styles.secondaryButtonLabel]}>{label}</Text>
    </Pressable>
  );
}

const styles = StyleSheet.create({
  panel: { gap: spacing.md },
  headingRow: { alignItems: 'center', flexDirection: 'row', justifyContent: 'space-between' },
  kicker: { color: colors.coral, fontSize: 10, fontWeight: '900', letterSpacing: 1.5 },
  heading: { color: colors.ink, fontSize: 28, fontWeight: '800', marginTop: spacing.xs },
  subheading: { color: colors.ink, fontSize: 18, fontWeight: '800' },
  toolbar: { flexDirection: 'row', flexWrap: 'wrap', gap: spacing.sm },
  approvalBulkActions: { gap: spacing.xs },
  smallButton: {
    backgroundColor: colors.ink,
    borderRadius: radius.md,
    paddingHorizontal: 16,
    paddingVertical: 11,
  },
  buttonDisabled: { opacity: 0.45 },
  secondaryButton: { backgroundColor: colors.white, borderColor: colors.line, borderWidth: 1 },
  smallButtonLabel: { color: colors.white, fontSize: 12, fontWeight: '800' },
  secondaryButtonLabel: { color: colors.ink },
  message: { color: colors.inkSoft, fontSize: 13 },
  operationSummary: { color: colors.inkSoft, fontSize: 12 },
  noteList: { gap: spacing.sm },
  noteRow: {
    alignItems: 'center',
    backgroundColor: colors.white,
    borderColor: colors.line,
    borderRadius: radius.md,
    borderWidth: 1,
    flexDirection: 'row',
    padding: spacing.md,
  },
  noteCopy: { flex: 1 },
  attachmentActions: { alignItems: 'center', flexDirection: 'row' },
  noteName: { color: colors.ink, fontSize: 16, fontWeight: '800' },
  noteMeta: { color: colors.inkSoft, fontSize: 11, marginTop: 3 },
  textButton: { padding: spacing.sm },
  textButtonLabel: { color: colors.coral, fontSize: 12, fontWeight: '800' },
  empty: { color: colors.inkSoft, fontSize: 14 },
  editor: {
    backgroundColor: colors.white,
    borderRadius: radius.lg,
    gap: spacing.sm,
    padding: spacing.md,
  },
  input: {
    backgroundColor: colors.paper,
    borderColor: colors.line,
    borderRadius: radius.md,
    borderWidth: 1,
    color: colors.ink,
    fontSize: 14,
    paddingHorizontal: 14,
    paddingVertical: 12,
  },
  bodyInput: { minHeight: 180 },
  versionHistory: { gap: spacing.sm },
  assistant: {
    borderTopColor: colors.line,
    borderTopWidth: 1,
    gap: spacing.sm,
    paddingTop: spacing.lg,
  },
  disabledRow: { opacity: 0.55 },
  assistantComposer: { position: 'relative' },
  assistantInput: { minHeight: 96, paddingBottom: 48, paddingLeft: 48, paddingRight: 48 },
  composerButton: { alignItems: 'center', borderRadius: radius.pill, bottom: 10, height: 34, justifyContent: 'center', position: 'absolute', width: 34 },
  addImageButton: { backgroundColor: colors.white, borderColor: colors.line, borderWidth: 1, left: 10 },
  sendButton: { backgroundColor: colors.ink, right: 10 },
  addImageText: { color: colors.ink, fontSize: 22, fontWeight: '500', lineHeight: 24 },
  sendButtonText: { color: colors.white, fontSize: 22, fontWeight: '500', lineHeight: 24 },
  assistantStatus: { color: colors.inkSoft, fontSize: 12 },
  assistantError: { color: colors.coral, fontWeight: '700' },
  attachmentMenuBackdrop: {
    alignItems: 'center',
    backgroundColor: 'rgba(17, 24, 39, 0.45)',
    flex: 1,
    justifyContent: 'center',
    padding: spacing.lg,
  },
  attachmentMenu: {
    backgroundColor: colors.paper,
    borderRadius: radius.lg,
    gap: spacing.sm,
    maxWidth: 360,
    padding: spacing.lg,
    width: '100%',
  },
  documentsBackdrop: {
    backgroundColor: 'rgba(17, 24, 39, 0.45)',
    flex: 1,
    justifyContent: 'flex-end',
  },
  documentsPanel: {
    backgroundColor: colors.paper,
    borderTopLeftRadius: radius.lg,
    borderTopRightRadius: radius.lg,
    gap: spacing.sm,
    maxHeight: '82%',
    padding: spacing.lg,
  },
  documentsList: { gap: spacing.sm, paddingBottom: spacing.lg },
  documentRow: {
    alignItems: 'center',
    backgroundColor: colors.white,
    borderColor: colors.line,
    borderRadius: radius.md,
    borderWidth: 1,
    flexDirection: 'row',
    padding: spacing.sm,
  },
  actionSelection: {
    backgroundColor: colors.white,
    borderColor: colors.line,
    borderRadius: radius.md,
    borderWidth: 1,
    gap: spacing.sm,
    padding: spacing.md,
  },
  assistantResult: {
    backgroundColor: colors.white,
    borderRadius: radius.md,
    gap: spacing.sm,
    padding: spacing.md,
  },
  approvalCard: {
    backgroundColor: colors.white,
    borderColor: colors.line,
    borderRadius: radius.md,
    borderWidth: 1,
    gap: spacing.sm,
    padding: spacing.md,
  },
  proposalRow: {
    alignItems: 'flex-start',
    borderColor: colors.line,
    borderRadius: radius.md,
    borderWidth: 1,
    flexDirection: 'row',
    gap: spacing.sm,
    padding: spacing.sm,
  },
  checkbox: { paddingTop: 2 },
  checkboxText: { color: colors.ink, fontSize: 22, lineHeight: 24 },
  proposalCopy: { flex: 1, gap: 3 },
  editPanelBackdrop: {
    alignItems: 'center',
    backgroundColor: 'rgba(17, 24, 39, 0.45)',
    flex: 1,
    justifyContent: 'center',
    padding: spacing.lg,
  },
  editPanel: {
    backgroundColor: colors.white,
    borderRadius: radius.lg,
    gap: spacing.sm,
    maxWidth: 720,
    padding: spacing.lg,
    width: '100%',
  },
  proposalEditInput: { minHeight: 220 },
  comparisonRow: { flexDirection: 'row', gap: spacing.sm },
  comparisonColumn: {
    backgroundColor: colors.paper,
    borderRadius: radius.md,
    flex: 1,
    gap: 4,
    padding: spacing.sm,
  },
  comparisonLabel: { color: colors.inkSoft, fontSize: 10, fontWeight: '800' },
  comparisonTitle: { color: colors.ink, fontSize: 13, fontWeight: '800' },
  comparisonBody: { color: colors.inkSoft, fontSize: 12, lineHeight: 17 },
  helper: { color: colors.inkSoft, fontSize: 12, lineHeight: 18 },
  resultText: { color: colors.ink, fontSize: 14, lineHeight: 21 },
});
