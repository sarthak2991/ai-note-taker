import * as DocumentPicker from 'expo-document-picker';
import { useCallback, useEffect, useRef, useState } from 'react';
import { ActivityIndicator, Alert, Linking, Modal, Platform, Pressable, ScrollView, StyleSheet, Text, TextInput, View } from 'react-native';

import {
  decideApprovalGroup,
  editApprovalProposal,
  dismissInterruptedApproval,
  getNote,
  listAttachments,
  listApprovals,
  listNotes,
  listNoteRevisions,
  reindexAttachment,
  reindexNote,
  retrieveUpdateCandidates,
  revertNoteRevision,
  submitAssistantRequest,
  synchronizeNotes,
  uploadFile,
  updateNote,
  type Approval,
  type Attachment,
  type AssistantResult,
  type Note,
  type NoteRevision,
} from '../api/client';
import { router } from 'expo-router';
import { colors, radius, spacing } from '../theme';
import { useNotifications } from '../notifications';
import { groupProposalApprovals, proposalGroupKey, pruneSelection } from './approval-actions';
import { assistantFlowLabels, workspaceLibraryLabels } from './workspace-library';
import { markdownText } from './markdown-text';
import { MarkdownText } from './MarkdownText';

type Props = {
  sessionToken: string;
};

type PendingNoteAction = {
  route: '/create' | '/update';
};

type AssistantRequestStatus = { kind: 'idle' } | { kind: 'sending' };

function createIdempotencyKey(): string {
  if (typeof crypto !== 'undefined' && typeof crypto.randomUUID === 'function') {
    return crypto.randomUUID();
  }
  return `assistant-${Date.now()}-${Math.random().toString(36).slice(2)}`;
}

export function WorkspacePanel({ sessionToken }: Props) {
  const { notify, reportError } = useNotifications();
  const notifySuccess = (action: string, title: string, successMessage: string) => {
    notify({ severity: 'success', action, title, message: successMessage });
  };
  const [notes, setNotes] = useState<Note[]>([]);
  const [attachments, setAttachments] = useState<Attachment[]>([]);
  const [selectedAttachmentIds, setSelectedAttachmentIds] = useState<string[]>([]);
  const [notesPanelOpen, setNotesPanelOpen] = useState(false);
  const [notesSelectionMode, setNotesSelectionMode] = useState(false);
  const [documentsPanelOpen, setDocumentsPanelOpen] = useState(false);
  const [documentsSelectionMode, setDocumentsSelectionMode] = useState(false);
  const [attachmentMenuOpen, setAttachmentMenuOpen] = useState(false);
  const [selected, setSelected] = useState<Note | null>(null);
  const [noteRevisions, setNoteRevisions] = useState<NoteRevision[]>([]);
  const [name, setName] = useState('');
  const [content, setContent] = useState('');
  const [assistantPrompt, setAssistantPrompt] = useState('');
  const [assistantResult, setAssistantResult] = useState<AssistantResult | null>(null);
  const [assistantRequestStatus, setAssistantRequestStatus] = useState<AssistantRequestStatus>({ kind: 'idle' });
  const [pendingNoteAction, setPendingNoteAction] = useState<PendingNoteAction | null>(null);
  const [approvals, setApprovals] = useState<Approval[]>([]);
  const [selectedApprovalIds, setSelectedApprovalIds] = useState<Record<string, string[]>>({});
  const [editingApproval, setEditingApproval] = useState<Approval | null>(null);
  const [editProposalContent, setEditProposalContent] = useState('');
  const [editProposalName, setEditProposalName] = useState('');
  const [savingProposalEdit, setSavingProposalEdit] = useState(false);
  const [selectedDraftApprovalId, setSelectedDraftApprovalId] = useState<string | null>(null);
  const [busy, setBusy] = useState(true);
  const [message, setMessage] = useState<string | null>(null);
  const assistantRequestInFlight = useRef(false);

  const refresh = useCallback(async () => {
    await Promise.resolve();
    setBusy(true);
    try {
      await synchronizeNotes(sessionToken);
      const [nextNotes, nextAttachments, nextApprovals] = await Promise.all([
        listNotes(sessionToken),
        listAttachments(sessionToken),
        listApprovals(sessionToken),
      ]);
      setNotes(nextNotes);
      setAttachments(nextAttachments);
      setApprovals(nextApprovals);
      setSelectedApprovalIds((current) => pruneSelection(current, nextApprovals));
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
      listApprovals(sessionToken),
    ]))
      .then(([nextNotes, nextAttachments, nextApprovals]) => {
        if (!active) return;
        setNotes(nextNotes);
        setAttachments(nextAttachments);
        setApprovals(nextApprovals);
        setSelectedApprovalIds((current) => pruneSelection(current, nextApprovals));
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
    setNotesPanelOpen(false);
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

  const selectNoteForAssistant = (note: Note) => {
    setNotesPanelOpen(false);
    setSelected(note);
    setName(note.name);
    setContent(note.content ?? '');
    setNoteRevisions([]);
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
      notifySuccess('Save note', 'Note saved', 'Saved to Google Drive.');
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
      notifySuccess(
        'Restore Drive version',
        'Note restored',
        `Restored Drive version ${note.revision_id ?? revision.id}.`,
      );
      await refresh();
    } catch (error) {
      reportError(error, 'Restore Drive version');
      setBusy(false);
    }
  };

  const sync = async () => {
    setBusy(true);
    try {
      const result = await synchronizeNotes(sessionToken);
      notifySuccess(
        'Sync Google Drive',
        'Drive synced',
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
      notifySuccess(
        'Re-index file',
        `${kind === 'note' ? 'Note' : 'Attachment'} queued`,
        `${kind === 'note' ? 'Note' : 'Attachment'} re-indexed.`,
      );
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
      notifySuccess('Add image', 'Image added', `${asset.name} added to the assistant.`);
    } catch (error) {
      reportError(error, 'Add image');
      setBusy(false);
    }
  };

  const askAssistant = async (
    route?: string,
    promptOverride?: string,
    noteIds?: string[],
    sourceNoteIds?: string[],
    sourceAttachmentIds?: string[],
    selectedChunkIds?: string[],
    destination?: { parentId?: string; knowledgeScope?: 'personal' | 'global' },
    addToNoteAnswer?: string,
  ) => {
    const requestPrompt = promptOverride ?? assistantPrompt;
    const answerToAdd = addToNoteAnswer?.trim();
    if ((!requestPrompt.trim() && !answerToAdd) || assistantRequestStatus.kind === 'sending' || assistantRequestInFlight.current) return false;
    // This changes synchronously, before React can render the disabled control.
    assistantRequestInFlight.current = true;
    setAssistantRequestStatus({ kind: 'sending' });
    notify({
      severity: 'success',
      action: 'Assistant request',
      title: 'Assistant request sent',
      message: 'Preparing your response…',
    });
    setBusy(true);
    try {
      const result = await submitAssistantRequest(sessionToken, {
        prompt: requestPrompt.trim(),
        ...(answerToAdd ? { add_to_note_answer: answerToAdd } : {}),
        note_ids: noteIds ?? (selected ? [selected.id] : []),
        ...(sourceNoteIds ? { source_note_ids: sourceNoteIds } : {}),
        ...(selectedChunkIds ? { selected_chunk_ids: selectedChunkIds } : {}),
        attachment_ids: sourceAttachmentIds ?? selectedAttachmentIds,
        ...(destination?.parentId ? { parent_id: destination.parentId } : {}),
        ...(destination?.knowledgeScope ? { knowledge_scope: destination.knowledgeScope } : {}),
        grounding_scope: 'selected',
        ...(route ? { route } : {}),
        ...(selectedDraftApprovalId ? { draft_approval_id: selectedDraftApprovalId } : {}),
      }, createIdempotencyKey());
      setAssistantResult(result);
      setAssistantPrompt('');
      notifySuccess(
        'Assistant request',
        result.kind === 'proposal' ? 'Proposal ready' : 'Assistant response ready',
        result.kind === 'proposal'
          ? 'Review the assistant proposal before approving it.'
          : 'Assistant response completed.',
      );
      setAssistantRequestStatus({ kind: 'idle' });
      await refresh();
      return true;
    } catch (error) {
      reportError(error, 'Assistant request');
      setAssistantRequestStatus({ kind: 'idle' });
      setBusy(false);
      return false;
    } finally {
      assistantRequestInFlight.current = false;
    }
  };

  const beginNoteAction = (route: PendingNoteAction['route']) => {
    setPendingNoteAction({ route });
  };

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

  const submitNoteAction = async () => {
    if (!pendingNoteAction) return;
    const requestPrompt = assistantPrompt.trim();
    if (!requestPrompt) return;
    const unindexedSources = pendingNoteAction.route === '/create'
      ? attachments
        .filter((attachment) => selectedAttachmentIds.includes(attachment.id) && attachment.extraction_status !== 'indexed')
        .map((source) => ({ source, kind: 'attachment' as const }))
      : [];
    if (unindexedSources.length) {
      for (const { source, kind } of unindexedSources) {
        void queueSourceIndexing(source, kind);
      }
      setMessage(
        `${unindexedSources.map(({ source }) => source.name).join(', ')} must finish indexing before creating a note.`,
      );
      return;
    }
    if (pendingNoteAction.route === '/update' && !selected) {
      notify({ severity: 'warning', action: 'Choose note', title: 'Choose a note', message: 'Select at least one note to update, then try again.' });
      return;
    }
    let selectedChunkIds: string[] | undefined;
    if (pendingNoteAction.route === '/update') {
      try {
        const candidates = await retrieveUpdateCandidates(sessionToken, requestPrompt);
        selectedChunkIds = candidates.map((candidate) => candidate.chunk_id);
      } catch (error) {
        reportError(error, 'Load update targets');
        return;
      }
    }
    const submitted = await askAssistant(
      pendingNoteAction.route,
      requestPrompt,
      selected ? [selected.id] : undefined,
      undefined,
      selectedAttachmentIds,
      selectedChunkIds,
    );
    if (submitted) setPendingNoteAction(null);
  };

  const sendAssistantRequest = () => {
    if (pendingNoteAction) {
      void submitNoteAction();
      return;
    }
    void askAssistant(
      undefined,
      assistantPrompt,
      selected ? [selected.id] : [],
      undefined,
      selectedAttachmentIds,
    );
  };

  const addAnswerToNote = () => {
    if (!assistantResult?.answer) return;
    if (!selected) {
      notify({ severity: 'warning', action: 'Choose note', title: 'Choose a note', message: 'Select a note before adding the answer.' });
      return;
    }
    setPendingNoteAction(null);
    void askAssistant(
      '/update',
      '',
      [selected.id],
      undefined,
      selectedAttachmentIds,
      undefined,
      undefined,
      assistantResult.answer,
    );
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
      notifySuccess('Save proposal edit', 'Proposal edit saved', 'Proposal edit saved.');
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
    const confirmationMessage = `Approve ${selected.length} selected change${selected.length === 1 ? '' : 's'} for ${subject}? ${unchecked} unchecked change${unchecked === 1 ? '' : 's'} will be rejected.`;
    const applyDecision = () => {
      void (async () => {
        setBusy(true);
        try {
          await decideApprovalGroup(sessionToken, group.map((approval) => approval.id), selected);
          notifySuccess(
            'Apply proposal decision',
            'Proposal decision applied',
            `Applied ${selected.length} proposal${selected.length === 1 ? '' : 's'}; rejected ${unchecked} unchecked.`,
          );
          await refresh();
        } catch (error) {
          reportError(error, 'Apply proposal decision');
          setBusy(false);
        }
      })();
    };
    // react-native-web currently provides a no-op Alert.alert implementation.
    if (Platform.OS === 'web') {
      if (typeof globalThis.confirm === 'function' && globalThis.confirm(confirmationMessage)) {
        applyDecision();
      }
      return;
    }
    Alert.alert(
      'Confirm proposal decision',
      confirmationMessage,
      [
        { text: 'Cancel', style: 'cancel' },
        {
          text: 'Confirm',
          onPress: applyDecision,
        },
      ],
    );
  };

  const dismissInterrupted = async (approvalId: string) => {
    setBusy(true);
    try {
      await dismissInterruptedApproval(sessionToken, approvalId);
      notifySuccess(
        'Dismiss proposal',
        'Proposal dismissed',
        'Interrupted proposal dismissed. Submit a new proposal if needed.',
      );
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

  const openNotes = (selectionMode = false) => {
    setAttachmentMenuOpen(false);
    setNotesSelectionMode(selectionMode);
    setNotesPanelOpen(true);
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
        <SmallButton label={workspaceLibraryLabels.showNotes} onPress={() => openNotes()} secondary />
        <SmallButton label={workspaceLibraryLabels.showDocuments} onPress={() => openDocuments(false)} secondary />
      </View>
      {message ? <Text style={styles.message}>{message}</Text> : null}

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
          <View style={styles.assistantInputShell}>
            {selectedAttachmentIds.length ? (
              <View accessibilityLabel="Attached documents" style={styles.attachmentChips}>
                {selectedAttachmentIds.map((attachmentId) => {
                  const attachment = attachments.find((value) => value.id === attachmentId);
                  if (!attachment) return null;
                  return (
                    <View key={attachment.id} style={styles.attachmentChip}>
                      <Text numberOfLines={1} style={styles.attachmentChipText}>{attachment.name}</Text>
                      <Pressable
                        accessibilityLabel={`Remove ${attachment.name}`}
                        accessibilityRole="button"
                        onPress={() => setSelectedAttachmentIds((ids) => ids.filter((id) => id !== attachment.id))}
                        style={styles.attachmentChipRemove}
                      >
                        <Text style={styles.attachmentChipRemoveText}>×</Text>
                      </Pressable>
                    </View>
                  );
                })}
              </View>
            ) : null}
            <TextInput
              accessibilityLabel="Assistant request"
              multiline
              onChangeText={setAssistantPrompt}
            onSubmitEditing={sendAssistantRequest}
              onKeyPress={Platform.OS === 'web' ? (event) => {
                if (event.nativeEvent.key === 'Enter') {
                  event.preventDefault();
                  sendAssistantRequest();
                }
              } : undefined}
              placeholder="Ask about the selected note, then press Enter to send…"
              returnKeyType="send"
              submitBehavior="submit"
              style={[styles.input, styles.assistantInput]}
              textAlignVertical="top"
              value={assistantPrompt}
            />
          </View>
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
            onPress={sendAssistantRequest}
            style={[styles.composerButton, styles.sendButton, (busy || assistantRequestStatus.kind === 'sending') && styles.buttonDisabled]}
          >
            <Text style={styles.sendButtonText}>↵</Text>
          </Pressable>
        </View>
        <View style={styles.toolbar}>
          <SmallButton label={assistantFlowLabels.qa} onPress={() => setPendingNoteAction(null)} secondary={pendingNoteAction !== null} />
          <SmallButton label={assistantFlowLabels.create} onPress={() => beginNoteAction('/create')} secondary={pendingNoteAction?.route !== '/create'} />
          <SmallButton label={assistantFlowLabels.update} onPress={() => beginNoteAction('/update')} secondary={pendingNoteAction?.route !== '/update'} />
        </View>
        {approvals.filter((value) => value.status === 'pending' && value.operation === 'create_note').length ? (
          <View>
            <Text style={styles.helper}>Optional draft context</Text>
            {approvals.filter((value) => value.status === 'pending' && value.operation === 'create_note').map((approval) => (
              <SmallButton
                key={approval.id}
                label={selectedDraftApprovalId === approval.id ? 'Draft selected ✓' : markdownText(String(approval.proposal.name ?? approval.proposal.preview ?? 'Use pending draft'))}
                onPress={() => setSelectedDraftApprovalId((current) => current === approval.id ? null : approval.id)}
                secondary
              />
            ))}
          </View>
        ) : null}
        {assistantResult?.answer ? (
          <View style={styles.assistantResult}>
            <Text style={styles.helper}>
              {assistantResult.kind === 'proposal' ? 'Assistant proposal' : 'Q&A answer'}
            </Text>
            <MarkdownText value={assistantResult.answer} style={styles.resultText} />
            {assistantResult.kind !== 'answer' ? <SmallButton label="Add to note" onPress={addAnswerToNote} secondary /> : null}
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
            <Pressable onPress={() => setAttachmentMenuOpen(false)} style={styles.attachmentMenuBackdrop}>
              <View onStartShouldSetResponder={() => true} style={styles.attachmentMenu}>
                <Text style={styles.subheading}>Add to assistant</Text>
                <SmallButton label="Upload image" onPress={() => void addImage()} secondary />
                <SmallButton label={workspaceLibraryLabels.chooseNote} onPress={() => openNotes(true)} secondary />
                <SmallButton label={workspaceLibraryLabels.attachIndexedDocument} onPress={() => { setAttachmentMenuOpen(false); openDocuments(true); }} secondary />
                <SmallButton label="Cancel" onPress={() => setAttachmentMenuOpen(false)} secondary />
              </View>
            </Pressable>
          </Modal>
        ) : null}
        {notesPanelOpen ? (
          <Modal
            animationType="slide"
            onRequestClose={() => setNotesPanelOpen(false)}
            transparent
            visible
          >
            <Pressable onPress={() => setNotesPanelOpen(false)} style={styles.documentsBackdrop}>
              <View onStartShouldSetResponder={() => true} style={styles.documentsPanel}>
                <View style={styles.headingRow}>
                  <Text style={styles.subheading}>Notes</Text>
                  <Pressable accessibilityRole="button" onPress={() => setNotesPanelOpen(false)} style={styles.textButton}>
                    <Text style={styles.textButtonLabel}>Close</Text>
                  </Pressable>
                </View>
                <Text style={styles.helper}>Choose a note to open it in the editor and use it as the assistant’s selected note.</Text>
                <ScrollView contentContainerStyle={styles.documentsList}>
                  {notes.length ? notes.map((note) => (
                    <View key={note.id} style={styles.documentRow}>
                      {notesSelectionMode ? (
                        <View style={styles.noteCopy}>
                          <Text style={styles.noteName}>{note.name}</Text>
                          <Text style={styles.noteMeta}>
                            {note.trashed
                              ? 'In trash'
                              : `${note.knowledge_scope} · ${note.extraction_status ?? 'pending'}`}
                          </Text>
                        </View>
                      ) : (
                        <View style={styles.noteCopy}>
                          <Text style={styles.noteName}>{note.name}</Text>
                          <Text style={styles.noteMeta}>
                            {note.trashed
                              ? 'In trash'
                              : `${note.knowledge_scope} · ${note.extraction_status ?? 'pending'}`}
                          </Text>
                        </View>
                      )}
                      {notesSelectionMode ? (
                        !note.trashed ? (
                          <Pressable
                            accessibilityLabel={`Select ${note.name}`}
                            accessibilityRole="button"
                            onPress={() => selectNoteForAssistant(note)}
                            style={styles.textButton}
                          >
                            <Text style={styles.textButtonLabel}>Select</Text>
                          </Pressable>
                        ) : null
                      ) : !note.trashed && note.extraction_status !== 'unsupported' ? (
                        <View style={styles.toolbar}>
                          <Pressable accessibilityLabel={`Open ${note.name}`} accessibilityRole="button" onPress={() => void openNote(note)} style={styles.textButton}>
                            <Text style={styles.textButtonLabel}>Open</Text>
                          </Pressable>
                          <Pressable accessibilityRole="button" onPress={() => void reindex('note', note.id)} style={styles.textButton}>
                            <Text style={styles.textButtonLabel}>Re-index</Text>
                          </Pressable>
                        </View>
                      ) : null}
                    </View>
                  )) : <Text style={styles.empty}>No notes yet.</Text>}
                </ScrollView>
              </View>
            </Pressable>
          </Modal>
        ) : null}
        {documentsPanelOpen ? (
          <Modal
            animationType="slide"
            onRequestClose={() => setDocumentsPanelOpen(false)}
            transparent
            visible
          >
            <Pressable onPress={() => setDocumentsPanelOpen(false)} style={styles.documentsBackdrop}>
              <View onStartShouldSetResponder={() => true} style={styles.documentsPanel}>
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
                            accessibilityLabel={`${selectedForAssistant ? 'Remove' : 'Select'} ${attachment.name}`}
                            accessibilityRole="button"
                            onPress={() => {
                              setSelectedAttachmentIds((ids) => ids.includes(attachment.id) ? ids.filter((id) => id !== attachment.id) : [...ids, attachment.id]);
                              setDocumentsPanelOpen(false);
                            }}
                            style={styles.textButton}
                          >
                            <Text style={styles.textButtonLabel}>{selectedForAssistant ? 'Selected' : 'Select'}</Text>
                          </Pressable>
                        ) : null}
                        {!documentsSelectionMode && status !== 'unsupported' ? (
                          <Pressable accessibilityRole="button" onPress={() => void reindex('attachment', attachment.id)} style={styles.textButton}>
                            <Text style={styles.textButtonLabel}>Re-index</Text>
                          </Pressable>
                        ) : null}
                      </View>
                    );
                  }) : <Text style={styles.empty}>No documents have been added yet.</Text>}
                </ScrollView>
              </View>
            </Pressable>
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
        <MarkdownText value={textValue(proposal.preview) ?? 'Review this proposed change.'} style={styles.helper} />
        <View style={styles.comparisonRow}><Text style={styles.comparisonBody}>Current: </Text>{currentContent ? <MarkdownText value={currentContent} style={styles.comparisonBody} /> : <Text style={styles.comparisonBody}>no content</Text>}</View>
        <View style={styles.comparisonRow}><Text style={styles.comparisonBody}>Proposed: </Text><MarkdownText value={proposedContent} style={styles.comparisonBody} /></View>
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
  assistantInputShell: { backgroundColor: colors.paper, borderColor: colors.line, borderRadius: radius.md, borderWidth: 1, minHeight: 96, paddingTop: spacing.xs },
  assistantInput: { backgroundColor: 'transparent', borderWidth: 0, minHeight: 68, paddingBottom: 48, paddingLeft: 48, paddingRight: 48, paddingTop: 8 },
  attachmentChips: { flexDirection: 'row', flexWrap: 'wrap', gap: spacing.xs, paddingHorizontal: 48 },
  attachmentChip: { alignItems: 'center', backgroundColor: colors.white, borderColor: colors.line, borderRadius: radius.pill, borderWidth: 1, flexDirection: 'row', maxWidth: '100%', paddingLeft: spacing.sm },
  attachmentChipText: { color: colors.ink, flexShrink: 1, fontSize: 11, fontWeight: '700', paddingVertical: 6 },
  attachmentChipRemove: { paddingHorizontal: 8, paddingVertical: 4 },
  attachmentChipRemoveText: { color: colors.inkMuted, fontSize: 18, lineHeight: 18 },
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
