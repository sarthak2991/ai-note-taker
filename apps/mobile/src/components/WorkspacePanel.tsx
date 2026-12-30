import * as DocumentPicker from 'expo-document-picker';
import { useCallback, useEffect, useRef, useState } from 'react';
import { ActivityIndicator, Alert, Linking, Modal, Platform, Pressable, ScrollView, StyleSheet, Text, TextInput, View } from 'react-native';

import {
  decideApprovalGroup,
  createNote,
  extractFilePreview,
  editApprovalProposal,
  getAttachmentViewer,
  getNote,
  dismissInterruptedApproval,
  listAttachments,
  listNoteConversations,
  listApprovals,
  retryInterruptedApproval,
  listNotes,
  reindexAttachment,
  reindexNote,
  submitSelectedNoteUpdatesStream,
  submitAssistantRequestStream,
  synchronizeNotes,
  uploadFile,
  type Approval,
  type Attachment,
  type AssistantProgressEvent,
  type AssistantResult,
  type AssistantCitation,
  type Note,
  type NoteConversation,
} from '../api/client';
import { router } from 'expo-router';
import { pageModalAnimation } from '../navigation/transitions';
import { useReducedMotion } from '../navigation/use-reduced-motion';
import { colors, radius, spacing } from '../theme';
import { useNotifications } from '../notifications';
import { PublicApiError } from '../notification-model';
import { groupProposalApprovals, proposalGroupKey, pruneSelection } from './approval-actions';
import { assistantProgressHistory } from './assistant-progress';
import {
  assistantFlowLabels,
  assistantSourceSelectionCount,
  MAX_ASSISTANT_SELECTED_SOURCES,
  workspaceLibraryLabels,
} from './workspace-library';
import { buildProposalPreview, markdownSectionHeadings, type SectionPatchOperation } from './proposal-preview';
import { proposalSummary } from '../proposal-markdown/proposal-presentation-core.js';
import { markdownText } from './markdown-text';
import { MarkdownText } from './MarkdownText';
import { ProposalMarkdown } from './ProposalMarkdown';
import { McpSetupCard } from './McpSetupCard';

type Props = {
  sessionToken: string;
  mcpUrl: string | null;
};

type PendingNoteAction = {
  route: '/create' | '/update';
};

type AssistantRequestStatus = { kind: 'idle' } | { kind: 'sending' };
type CitationViewer = {
  citation: AssistantCitation;
  status: 'loading' | 'ready' | 'pending' | 'unavailable' | 'unsupported' | 'failed';
  content: string | null;
  detail: string | null;
};
type NoteViewer = { note: Note; status: 'loading' | 'ready' | 'failed' };

function createIdempotencyKey(): string {
  if (typeof crypto !== 'undefined' && typeof crypto.randomUUID === 'function') {
    return crypto.randomUUID();
  }
  return `assistant-${Date.now()}-${Math.random().toString(36).slice(2)}`;
}

function resolveDraftMimeType(name: string, mimeType?: string | null): string {
  const normalizedMimeType = mimeType?.split(';', 1)[0].trim().toLowerCase();
  if (normalizedMimeType && normalizedMimeType !== 'application/octet-stream') return normalizedMimeType;
  const lowerName = name.toLowerCase();
  if (lowerName.endsWith('.md') || lowerName.endsWith('.markdown')) return 'text/markdown';
  if (lowerName.endsWith('.txt')) return 'text/plain';
  return normalizedMimeType || 'application/octet-stream';
}

function draftNoteTitle(filename: string): string {
  const basename = filename.replace(/\\/g, '/').split('/').pop()?.trim() ?? '';
  const stem = basename.replace(/\.(?:md|txt)$/i, '').trim();
  return stem || 'Untitled note';
}

export function WorkspacePanel({ sessionToken, mcpUrl }: Props) {
  const reducedMotion = useReducedMotion();
  const pageAnimation = pageModalAnimation(reducedMotion);
  const { notify, reportError } = useNotifications();
  const notifySuccess = (action: string, title: string, successMessage: string) => {
    notify({ severity: 'success', action, title, message: successMessage });
  };
  const [notes, setNotes] = useState<Note[]>([]);
  const [attachments, setAttachments] = useState<Attachment[]>([]);
  const [selectedNoteIds, setSelectedNoteIds] = useState<string[]>([]);
  const [selectedAttachmentIds, setSelectedAttachmentIds] = useState<string[]>([]);
  const [notesPanelOpen, setNotesPanelOpen] = useState(false);
  const [documentsPanelOpen, setDocumentsPanelOpen] = useState(false);
  const [documentsSelectionMode, setDocumentsSelectionMode] = useState(false);
  const [createNoteModalOpen, setCreateNoteModalOpen] = useState(false);
  const [draftTitle, setDraftTitle] = useState('');
  const [draftContent, setDraftContent] = useState('');
  const [draftExtractionBusy, setDraftExtractionBusy] = useState(false);
  const [draftSaveBusy, setDraftSaveBusy] = useState(false);
  const [draftError, setDraftError] = useState<string | null>(null);
  const [attachmentMenuOpen, setAttachmentMenuOpen] = useState(false);
  const [selected, setSelected] = useState<Note | null>(null);
  const [noteViewer, setNoteViewer] = useState<NoteViewer | null>(null);
  const [citationViewer, setCitationViewer] = useState<CitationViewer | null>(null);
  const [noteConversations, setNoteConversations] = useState<NoteConversation[]>([]);
  const [conversationsDrawerOpen, setConversationsDrawerOpen] = useState(false);
  const [expandedConversationId, setExpandedConversationId] = useState<string | null>(null);
  const [assistantPrompt, setAssistantPrompt] = useState('');
  const [assistantResult, setAssistantResult] = useState<AssistantResult | null>(null);
  const [assistantRequestStatus, setAssistantRequestStatus] = useState<AssistantRequestStatus>({ kind: 'idle' });
  const [assistantProgress, setAssistantProgress] = useState<AssistantProgressEvent[]>([]);
  const [pendingNoteAction, setPendingNoteAction] = useState<PendingNoteAction | null>(null);
  const [approvals, setApprovals] = useState<Approval[]>([]);
  const [selectedApprovalIds, setSelectedApprovalIds] = useState<Record<string, string[]>>({});
  const [editingApproval, setEditingApproval] = useState<Approval | null>(null);
  const [editProposalContent, setEditProposalContent] = useState('');
  const [editProposalName, setEditProposalName] = useState('');
  const [editProposalSection, setEditProposalSection] = useState('');
  const [savingProposalEdit, setSavingProposalEdit] = useState(false);
  const [selectedDraftApprovalId, setSelectedDraftApprovalId] = useState<string | null>(null);
  const [busy, setBusy] = useState(true);
  const [busyMessage, setBusyMessage] = useState('Loading workspace…');
  const [message, setMessage] = useState<string | null>(null);
  const assistantRequestInFlight = useRef(false);
  const citationViewerRequest = useRef(0);
  const noteViewerRequest = useRef(0);
  const draftExtractionRequest = useRef(0);
  const draftSaveInFlight = useRef(false);

  const closeCitationViewer = () => {
    citationViewerRequest.current += 1;
    setCitationViewer(null);
  };

  const openCitation = async (citation: AssistantCitation) => {
    const requestId = citationViewerRequest.current + 1;
    citationViewerRequest.current = requestId;
    setCitationViewer({ citation, status: 'loading', content: null, detail: null });
    try {
      const source = citation.note_id
        ? await getNote(sessionToken, citation.note_id)
        : citation.attachment_id
          ? await getAttachmentViewer(sessionToken, citation.attachment_id)
          : null;
      if (citationViewerRequest.current !== requestId) return;
      if (!source) {
        setCitationViewer({ citation, status: 'unavailable', content: null, detail: null });
        return;
      }
      const content = source.content;
      const extractionStatus = source.extraction_status?.toLowerCase() ?? null;
      if (content !== null) {
        setCitationViewer({ citation, status: 'ready', content, detail: null });
      } else if (extractionStatus === 'unsupported') {
        setCitationViewer({ citation, status: 'unsupported', content: null, detail: null });
      } else if (extractionStatus === 'pending' || extractionStatus === 'queued' || extractionStatus === 'extracting') {
        setCitationViewer({ citation, status: 'pending', content: null, detail: null });
      } else if (extractionStatus?.includes('failure') || extractionStatus === 'failed') {
        setCitationViewer({ citation, status: 'failed', content: null, detail: source.extraction_error_code });
      } else {
        setCitationViewer({ citation, status: 'unavailable', content: null, detail: source.extraction_error_code });
      }
    } catch {
      if (citationViewerRequest.current === requestId) {
        setCitationViewer({ citation, status: 'failed', content: null, detail: null });
      }
    }
  };

  const loadWorkspaceRecords = useCallback(async () => {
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
  }, [sessionToken]);

  const refresh = useCallback(async () => {
    setBusy(true);
    setBusyMessage('Refreshing workspace…');
    try {
      await loadWorkspaceRecords();
    } catch (error) {
      reportError(error, 'Load workspace');
    } finally {
      setBusy(false);
      setBusyMessage('');
    }
  }, [loadWorkspaceRecords, reportError]);

  const openCreateNote = () => {
    draftExtractionRequest.current += 1;
    setDraftTitle('');
    setDraftContent('');
    setDraftError(null);
    setCreateNoteModalOpen(true);
  };

  const closeCreateNote = () => {
    if (draftSaveInFlight.current) return;
    draftExtractionRequest.current += 1;
    setCreateNoteModalOpen(false);
    setDraftExtractionBusy(false);
    setDraftError(null);
  };

  const uploadDraftSource = async () => {
    const requestId = draftExtractionRequest.current + 1;
    draftExtractionRequest.current = requestId;
    setDraftError(null);
    let result: DocumentPicker.DocumentPickerResult;
    try {
      result = await DocumentPicker.getDocumentAsync({
        copyToCacheDirectory: true,
        type: ['text/markdown', 'text/plain', 'text/x-markdown'],
      });
    } catch (error) {
      if (draftExtractionRequest.current === requestId) {
        setDraftError(error instanceof Error ? error.message : 'The file could not be selected.');
      }
      return;
    }
    if (result.canceled || draftExtractionRequest.current !== requestId) return;
    const asset = result.assets[0];
    const name = asset.name.trim() || 'Untitled source';
    if (!/\.(?:md|txt)$/i.test(name)) {
      setDraftError('Only .md and .txt files are supported.');
      return;
    }
    const mimeType = resolveDraftMimeType(name, asset.mimeType);
    setDraftExtractionBusy(true);
    try {
      const response = await fetch(asset.uri);
      const extracted = await extractFilePreview(sessionToken, {
        name,
        mimeType,
        content: await response.arrayBuffer(),
      });
      if (draftExtractionRequest.current !== requestId) return;
      setDraftTitle(draftNoteTitle(extracted.name));
      setDraftContent(extracted.content);
    } catch (error) {
      if (draftExtractionRequest.current === requestId) {
        setDraftError(error instanceof Error ? error.message : 'The file could not be extracted.');
      }
    } finally {
      if (draftExtractionRequest.current === requestId) setDraftExtractionBusy(false);
    }
  };

  const saveDraftNote = async () => {
    const name = draftTitle.trim();
    if (!name || draftSaveInFlight.current || draftExtractionBusy) return;
    draftSaveInFlight.current = true;
    setDraftSaveBusy(true);
    setDraftError(null);
    try {
      await createNote(sessionToken, { name, content: draftContent });
      draftSaveInFlight.current = false;
      closeCreateNote();
      notifySuccess('Create note', 'Note created', `${name} was created.`);
      await refresh();
    } catch (error) {
      setDraftError(error instanceof Error ? error.message : 'The note could not be created.');
    } finally {
      draftSaveInFlight.current = false;
      setDraftSaveBusy(false);
    }
  };

  useEffect(() => {
    let active = true;
    void Promise.resolve()
      .then(() => loadWorkspaceRecords())
      .catch((error: unknown) => {
        if (active) {
          reportError(error, 'Load workspace');
        }
      })
      .finally(() => {
        if (active) {
          setBusy(false);
          setBusyMessage('');
        }
      });
    return () => {
      active = false;
    };
  }, [loadWorkspaceRecords, reportError]);

  const toggleNoteForAssistant = (note: Note) => {
    const isSelected = selectedNoteIds.includes(note.id);
    if (
      !isSelected
      && assistantSourceSelectionCount(selectedNoteIds, selectedAttachmentIds)
        >= MAX_ASSISTANT_SELECTED_SOURCES
    ) {
      return;
    }
    const nextIds = isSelected
      ? selectedNoteIds.filter((id) => id !== note.id)
      : [...selectedNoteIds, note.id];
    setSelectedNoteIds(nextIds);
    if (!isSelected) {
      setSelected(note);
    } else if (selected?.id === note.id) {
      const fallbackId = nextIds[nextIds.length - 1];
      setSelected(notes.find((value) => value.id === fallbackId) ?? null);
    }
  };

  const toggleAttachmentForAssistant = (attachmentId: string) => {
    const isSelected = selectedAttachmentIds.includes(attachmentId);
    if (
      !isSelected
      && assistantSourceSelectionCount(selectedNoteIds, selectedAttachmentIds)
        >= MAX_ASSISTANT_SELECTED_SOURCES
    ) {
      return;
    }
    setSelectedAttachmentIds((ids) => ids.includes(attachmentId)
      ? ids.filter((id) => id !== attachmentId)
      : [...ids, attachmentId]);
  };

  const assistantSourceCount = assistantSourceSelectionCount(
    selectedNoteIds,
    selectedAttachmentIds,
  );
  const assistantSourceLimitReached = assistantSourceCount >= MAX_ASSISTANT_SELECTED_SOURCES;

  const openNoteViewer = async (note: Note) => {
    const requestId = noteViewerRequest.current + 1;
    noteViewerRequest.current = requestId;
    setNotesPanelOpen(false);
    setNoteViewer({ note, status: 'loading' });
    setNoteConversations([]);
    setConversationsDrawerOpen(false);
    setExpandedConversationId(null);
    try {
      const [detail, conversations] = await Promise.all([
        getNote(sessionToken, note.id),
        listNoteConversations(sessionToken, note.id),
      ]);
      if (noteViewerRequest.current !== requestId) return;
      setNoteViewer({ note: detail, status: 'ready' });
      setNoteConversations(conversations);
    } catch {
      if (noteViewerRequest.current === requestId) {
        setNoteViewer({ note, status: 'failed' });
        setNoteConversations([]);
      }
    }
  };

  const closeNoteViewer = () => {
    noteViewerRequest.current += 1;
    setNoteViewer(null);
    setConversationsDrawerOpen(false);
    setExpandedConversationId(null);
  };

  const sync = async () => {
    setBusy(true);
    setBusyMessage('Syncing Google Drive…');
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
      setBusyMessage('');
    }
  };

  const reindex = async (kind: 'note' | 'attachment', id: string) => {
    setBusy(true);
    setBusyMessage(`Queueing ${kind} for indexing…`);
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
      setBusyMessage('');
    }
  };

  const addImage = async () => {
    setAttachmentMenuOpen(false);
    const result = await DocumentPicker.getDocumentAsync({ copyToCacheDirectory: true, type: 'image/*' });
    if (result.canceled) return;
    setBusy(true);
    setBusyMessage('Uploading attachment…');
    try {
      const asset = result.assets[0];
      const response = await fetch(asset.uri);
      const uploaded = await uploadFile(sessionToken, {
        name: asset.name,
        mimeType: asset.mimeType ?? 'application/octet-stream',
        content: await response.arrayBuffer(),
        knowledgeScope: 'personal',
      });
      const latestAttachments = await listAttachments(sessionToken);
      setAttachments(latestAttachments);
      const uploadedAttachment = latestAttachments.find((attachment) => attachment.drive_file_id === uploaded.drive_file_id);
      let attachedToAssistant = false;
      if (uploadedAttachment) {
        const sourceCount = assistantSourceSelectionCount(selectedNoteIds, selectedAttachmentIds);
        if (selectedAttachmentIds.includes(uploadedAttachment.id) || sourceCount < MAX_ASSISTANT_SELECTED_SOURCES) {
          setSelectedAttachmentIds((ids) => ids.includes(uploadedAttachment.id) ? ids : [...ids, uploadedAttachment.id]);
          attachedToAssistant = true;
        }
      }
      if (attachedToAssistant) {
        notifySuccess('Add image', 'Image added', `${asset.name} added to the assistant.`);
      } else {
        notify({ severity: 'warning', action: 'Add image', title: 'Image uploaded', message: `The assistant already has ${MAX_ASSISTANT_SELECTED_SOURCES} selected sources. Remove one before attaching ${asset.name}.` });
      }
      setBusy(false);
      setBusyMessage('');
    } catch (error) {
      reportError(error, 'Add image');
      setBusy(false);
      setBusyMessage('');
    }
  };

  const askAssistant = async (
    route?: string,
    promptOverride?: string,
    noteIds?: string[],
    sourceNoteIds?: string[],
    sourceAttachmentIds?: string[],
    selectedChunkIds?: string[],
    addToNoteAnswer?: string,
    batchUpdate = false,
  ) => {
    const requestPrompt = promptOverride ?? assistantPrompt;
    const answerToAdd = addToNoteAnswer?.trim();
    if ((!requestPrompt.trim() && !answerToAdd) || assistantRequestStatus.kind === 'sending' || assistantRequestInFlight.current) return false;
    // This changes synchronously, before React can render the disabled control.
    assistantRequestInFlight.current = true;
    setAssistantRequestStatus({ kind: 'sending' });
    setAssistantProgress([]);
    notify({
      severity: 'success',
      action: 'Assistant request',
      title: 'Assistant request sent',
      message: 'Preparing your response…',
    });
    setBusy(true);
    setBusyMessage('Sending assistant request…');
    try {
      const payload = {
        prompt: requestPrompt.trim(),
        ...(answerToAdd ? { add_to_note_answer: answerToAdd } : {}),
        note_ids: noteIds ?? selectedNoteIds,
        ...(sourceNoteIds ? { source_note_ids: sourceNoteIds } : {}),
        ...(selectedChunkIds ? { selected_chunk_ids: selectedChunkIds } : {}),
        attachment_ids: sourceAttachmentIds ?? selectedAttachmentIds,
        grounding_scope: 'selected' as const,
        ...(route ? { route } : {}),
        ...(selectedDraftApprovalId ? { draft_approval_id: selectedDraftApprovalId } : {}),
      };
      const results = batchUpdate
        ? (await submitSelectedNoteUpdatesStream(
          sessionToken,
          payload,
          (event) => setAssistantProgress((current) => [...current, event]),
        )).results
        : [await submitAssistantRequestStream(
          sessionToken,
          payload,
          createIdempotencyKey(),
          (event) => setAssistantProgress((current) => [...current, event]),
        )];
      const result = results[0];
      if (!result) throw new Error('No update proposals were returned.');
      setAssistantResult(result);
      setAssistantPrompt('');
      notifySuccess(
        'Assistant request',
        batchUpdate ? `${results.length} update proposal${results.length === 1 ? '' : 's'} ready`
          : result.kind === 'proposal' ? 'Proposal ready' : 'Assistant response ready',
        batchUpdate
          ? `Review all ${results.length} update proposals in Approvals.`
          : result.kind === 'proposal'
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
      setBusyMessage('');
      return false;
    } finally {
      setAssistantProgress([]);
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
    setBusy(true);
    setBusyMessage(`Queueing ${kind} for indexing…`);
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
    } finally {
      setBusy(false);
      setBusyMessage('');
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
    const submitted = await askAssistant(
      pendingNoteAction.route,
      requestPrompt,
      pendingNoteAction.route === '/update' ? selectedNoteIds : [],
      undefined,
      selectedAttachmentIds,
      undefined,
      undefined,
      pendingNoteAction.route === '/update',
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
      selectedNoteIds,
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
    setEditProposalContent(approval.operation === 'create_note'
      ? typeof proposal.content === 'string' ? proposal.content : ''
      : typeof patch?.content === 'string' ? patch.content
        : typeof proposal.content === 'string' ? proposal.content : '');
    setEditProposalName(typeof proposal.name === 'string' ? proposal.name : '');
    setEditProposalSection(typeof patch?.section === 'string' ? patch.section : '');
  };

  const saveApprovalEdit = async () => {
    if (!editingApproval) return;
    setSavingProposalEdit(true);
    setBusy(true);
    setBusyMessage('Saving proposal edit…');
    try {
      const proposal = proposalValue(editingApproval);
      const patches = Array.isArray(proposal.patches) ? proposal.patches : [];
      const patch = recordValue(patches[0]);
      const values = editingApproval.operation === 'create_note'
        ? { content: editProposalContent, name: editProposalName }
        : {
          content: editProposalContent,
          ...(patch?.operation === 'add' ? { section: editProposalSection } : {}),
        };
      await editApprovalProposal(sessionToken, editingApproval.id, values);
      setEditingApproval(null);
      notifySuccess('Save proposal edit', 'Proposal edit saved', 'Proposal edit saved.');
      await refresh();
    } catch (error) {
      reportError(error, 'Save proposal edit');
    } finally {
      setSavingProposalEdit(false);
      setBusy(false);
      setBusyMessage('');
    }
  };

  const approveProposalGroup = (group: Approval[], rejectAll = false) => {
    const key = proposalGroupKey(group[0]);
    const selected = rejectAll ? [] : selectedApprovalIds[key] ?? [];
    if (!rejectAll && !selected.length) return;
    const unchecked = group.length - selected.length;
    const subject = group[0].operation === 'create_note'
      ? 'this new note'
      : group[0].operation === 'update_note' ? 'this note' : 'this change';
    const confirmationMessage = rejectAll
      ? `Reject all ${group.length} pending changes for ${subject}? This cannot be undone.`
      : `Apply ${selected.length} selected change${selected.length === 1 ? '' : 's'} for ${subject}? ${unchecked} unchecked change${unchecked === 1 ? '' : 's'} will be rejected.`;
    const applyDecision = () => {
      void (async () => {
        setBusy(true);
        setBusyMessage(rejectAll ? 'Rejecting proposal group…' : 'Applying selected changes…');
        try {
          await decideApprovalGroup(sessionToken, group.map((approval) => approval.id), selected);
          notifySuccess(
            rejectAll ? 'Reject proposal group' : 'Apply selected changes',
            rejectAll ? 'Proposal group rejected' : 'Selected changes applied',
            rejectAll
              ? `Rejected all ${group.length} pending changes.`
              : `Applied ${selected.length} proposal${selected.length === 1 ? '' : 's'}; rejected ${unchecked} unchecked.`,
          );
          await refresh();
        } catch (error) {
          if (rejectAll && error instanceof PublicApiError && error.status === 409) {
            try {
              const currentApprovals = await listApprovals(sessionToken);
              setApprovals(currentApprovals);
              setSelectedApprovalIds((current) => pruneSelection(current, currentApprovals));
              setMessage('The proposal group changed. Review the refreshed proposals and confirm again.');
            } catch (refreshError) {
              reportError(refreshError, 'Refresh proposals');
              setMessage('Could not refresh proposals. Reload approvals before trying again.');
            }
          } else {
            reportError(error, 'Apply selected changes');
          }
          setBusy(false);
          setBusyMessage('');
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
      'Confirm changes',
      confirmationMessage,
      [
        { text: 'Cancel', style: 'cancel' },
        {
          text: 'Apply changes',
          onPress: applyDecision,
        },
      ],
    );
  };

  const dismissInterrupted = async (approvalId: string) => {
    setBusy(true);
    setBusyMessage('Dismissing interrupted proposal…');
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
      setBusyMessage('');
    }
  };

  const retryInterrupted = async (approvalId: string) => {
    setBusy(true);
    setBusyMessage('Reconciling Drive changes…');
    try {
      await retryInterruptedApproval(sessionToken, approvalId);
      notifySuccess(
        'Retry proposal',
        'Proposal retried',
        'Drive state was reconciled and the proposal was retried safely.',
      );
      await refresh();
    } catch (error) {
      reportError(error, 'Retry proposal');
      setBusy(false);
      setBusyMessage('');
    }
  };

  const openDocuments = (selectionMode: boolean) => {
    setDocumentsSelectionMode(selectionMode);
    setDocumentsPanelOpen(true);
  };

  const openNotes = () => {
    setAttachmentMenuOpen(false);
    setNotesPanelOpen(true);
  };

  const editingProposal = editingApproval ? proposalValue(editingApproval) : null;
  const editingPatch = editingProposal && Array.isArray(editingProposal.patches)
    ? recordValue(editingProposal.patches[0])
    : null;
  const editingSectionChoices = editingProposal
    ? markdownSectionHeadings(textValue(recordValue(editingProposal.before)?.content))
    : [];
  const editingAddSection = editingApproval?.operation === 'update_note' && editingPatch?.operation === 'add';
  return (
    <View style={styles.panel}>
      <View style={styles.headingRow}>
        <View>
          <Text style={styles.kicker}>YOUR LIBRARY</Text>
          <Text style={styles.heading}>Notes workspace</Text>
          {busy && busyMessage ? <Text accessibilityLiveRegion="polite" style={styles.helper}>{busyMessage}</Text> : null}
        </View>
        {busy ? <ActivityIndicator color={colors.ink} /> : null}
      </View>
      <View style={styles.toolbar}>
        <SmallButton label="Create manual note" onPress={openCreateNote} />
        <SmallButton label={busy && busyMessage === 'Syncing Google Drive…' ? 'Syncing Drive…' : 'Sync Drive'} onPress={sync} secondary disabled={busy} />
        <SmallButton label="Configure keys" onPress={() => router.push('/keys')} secondary disabled={busy} />
        <SmallButton label={workspaceLibraryLabels.showNotes} onPress={() => openNotes()} secondary />
        <SmallButton label={workspaceLibraryLabels.showDocuments} onPress={() => openDocuments(false)} secondary />
      </View>
      {message ? <Text style={styles.message}>{message}</Text> : null}

      {createNoteModalOpen ? (
        <Modal
          animationType={pageAnimation}
          onRequestClose={closeCreateNote}
          transparent
          visible
        >
          <View style={styles.documentsBackdrop}>
            <Pressable
              accessibilityLabel="Close create note modal"
              accessibilityRole="button"
              onPress={closeCreateNote}
              style={StyleSheet.absoluteFill}
            />
            <View accessibilityRole="dialog" style={styles.createNotePanel}>
              <View style={styles.headingRow}>
                <Text style={styles.subheading}>Create note</Text>
                <Pressable accessibilityRole="button" onPress={closeCreateNote} style={styles.textButton}>
                  <Text style={styles.textButtonLabel}>Close</Text>
                </Pressable>
              </View>
              <Text style={styles.helper}>Write a note or upload a supported file to extract its text into this draft. Only .md and .txt files are supported. Uploads are not saved to Drive or indexed.</Text>
              <ScrollView keyboardShouldPersistTaps="handled" contentContainerStyle={styles.createNoteFields}>
                <TextInput
                  accessibilityLabel="Note title"
                  editable={!draftExtractionBusy && !draftSaveBusy}
                  onChangeText={setDraftTitle}
                  placeholder="Note title"
                  style={styles.input}
                  value={draftTitle}
                />
                <TextInput
                  accessibilityLabel="Note content"
                  editable={!draftExtractionBusy && !draftSaveBusy}
                  multiline
                  onChangeText={setDraftContent}
                  placeholder="Paste or write note content"
                  style={[styles.input, styles.createNoteContent]}
                  textAlignVertical="top"
                  value={draftContent}
                />
                <View style={styles.toolbar}>
                  <SmallButton label="Upload supported file" onPress={() => void uploadDraftSource()} secondary disabled={draftExtractionBusy || draftSaveBusy} />
                  {draftExtractionBusy ? (
                    <View style={styles.citationState}>
                      <ActivityIndicator color={colors.coral} />
                      <Text accessibilityLiveRegion="polite" style={styles.helper}>Extracting file…</Text>
                    </View>
                  ) : null}
                </View>
                {draftError ? <Text accessibilityRole="alert" style={styles.citationStateText}>{draftError}</Text> : null}
                <View style={styles.toolbar}>
                  <SmallButton label="Cancel" onPress={closeCreateNote} secondary disabled={draftSaveBusy} />
                  <SmallButton label="Create note" onPress={() => void saveDraftNote()} disabled={!draftTitle.trim() || draftExtractionBusy || draftSaveBusy} />
                </View>
              </ScrollView>
            </View>
          </View>
        </Modal>
      ) : null}

      <View style={styles.assistant}>
        <Text style={styles.subheading}>Assistant</Text>
        <Text style={styles.helper}>
          {selectedNoteIds.length
            ? `Grounding requests in ${selectedNoteIds.map((id) => notes.find((note) => note.id === id)?.name).filter(Boolean).join(', ')}${selectedAttachmentIds.length ? ' and selected attachments.' : '.'}`
            : selectedAttachmentIds.length
              ? 'Grounding read-only requests in selected attachments.'
              : 'Select notes or attachments for grounded answers and summaries.'}
        </Text>
        <Text accessibilityLiveRegion="polite" style={styles.helper}>
          Selected sources: {assistantSourceCount} of {MAX_ASSISTANT_SELECTED_SOURCES}
        </Text>
        <View style={styles.assistantComposer}>
          <View style={styles.assistantInputShell}>
            {selectedNoteIds.length ? (
              <View accessibilityLabel="Selected notes" style={styles.attachmentChips}>
                {selectedNoteIds.map((noteId) => {
                  const note = notes.find((value) => value.id === noteId);
                  if (!note) return null;
                  return (
                    <View key={note.id} style={styles.attachmentChip}>
                      <Text numberOfLines={1} style={styles.attachmentChipText}>{note.name}</Text>
                      <Pressable
                        accessibilityLabel={`Remove ${note.name}`}
                        accessibilityRole="button"
                        onPress={() => toggleNoteForAssistant(note)}
                        style={styles.attachmentChipRemove}
                      >
                        <Text style={styles.attachmentChipRemoveText}>×</Text>
                      </Pressable>
                    </View>
                  );
                })}
              </View>
            ) : null}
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
              placeholder="Ask about selected sources, then press Enter to send…"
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
        {assistantRequestStatus.kind === 'sending' && assistantProgress.length ? (
          <View style={styles.assistantProgress}>
            {assistantProgressHistory(assistantProgress).map((message, index, messages) => {
              const current = index === messages.length - 1;
              return (
                <Text
                  key={`${index}-${message}`}
                  {...(current ? { accessibilityLiveRegion: 'polite' as const } : {})}
                  style={[styles.assistantStatus, !current && styles.assistantProgressComplete]}
                >
                  {current ? '•' : '✓'} {message}
                </Text>
              );
            })}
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
                ) : value.note_id || value.attachment_id ? (
                  <Pressable
                    accessibilityLabel={`Open source ${value.name}`}
                    accessibilityRole="button"
                    key={value.source_ref}
                    onPress={() => { void openCitation(value); }}
                  >
                    <Text style={styles.citationLink}>{value.name}</Text>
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
              onClear={() => approveProposalGroup(group, true)}
            />
          );
        })}
        {approvals.filter((value) => value.status === 'recovery_required').map((approval) => (
          <View key={approval.id} style={styles.approvalCard}>
            <Text style={styles.subheading}>Interrupted AI change</Text>
            <Text style={styles.helper}>
              This change may have been interrupted. It will not be retried automatically to avoid a duplicate Drive action.
            </Text>
            <SmallButton label="Reconcile and retry" onPress={() => void retryInterrupted(approval.id)} secondary />
            <SmallButton label="Dismiss safely" onPress={() => void dismissInterrupted(approval.id)} secondary />
          </View>
        ))}
        {approvals.filter((value) => value.status === 'failed').map((approval) => (
          <View key={approval.id} style={styles.approvalCard}>
            <Text style={styles.subheading}>AI change could not be applied</Text>
            <Text style={styles.helper}>{approval.error_message ?? 'Submit a fresh proposal to try again.'}</Text>
          </View>
        ))}
        <McpSetupCard mcpUrl={mcpUrl} />
        {editingApproval ? (
          <Modal animationType="slide" onRequestClose={() => setEditingApproval(null)} transparent visible>
            <View style={styles.editPanelBackdrop}>
              <View style={styles.editPanel}>
                <Text style={styles.subheading}>Edit proposal</Text>
                <Text style={styles.helper}>
                  {editingAddSection
                    ? 'Choose an existing section to append this content, or create a new section. The target note and citations stay fixed.'
                    : 'Only the generated proposal content can be edited. The target, citations, and destination stay fixed.'}
                </Text>
                {editingAddSection ? (
                  <View>
                    <Text style={styles.comparisonLabel}>Section heading · choose an existing section or enter a new one</Text>
                    {editingSectionChoices.length ? (
                      <View style={styles.sectionChoices} accessibilityLabel="Existing sections">
                        {editingSectionChoices.map((section) => (
                          <Pressable
                            accessibilityRole="button"
                            accessibilityState={{ selected: editProposalSection === section }}
                            key={section}
                            onPress={() => setEditProposalSection(section)}
                            style={[styles.sectionChoice, editProposalSection === section ? styles.sectionChoiceSelected : null]}
                          >
                            <Text style={[styles.sectionChoiceText, editProposalSection === section ? styles.sectionChoiceTextSelected : null]}>{section}</Text>
                          </Pressable>
                        ))}
                        <Pressable
                          accessibilityRole="button"
                          onPress={() => setEditProposalSection('')}
                          style={styles.sectionChoice}
                        >
                          <Text style={styles.sectionChoiceText}>Create new section</Text>
                        </Pressable>
                      </View>
                    ) : null}
                    <TextInput
                      accessibilityLabel="Section heading"
                      maxLength={500}
                      onChangeText={setEditProposalSection}
                      placeholder="Create a new section"
                      style={styles.input}
                      value={editProposalSection}
                    />
                  </View>
                ) : null}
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
                <SmallButton label="Upload image" onPress={() => void addImage()} secondary disabled={busy} />
                <SmallButton label={workspaceLibraryLabels.chooseNote} onPress={openNotes} secondary />
                <SmallButton label={workspaceLibraryLabels.attachIndexedDocument} onPress={() => { setAttachmentMenuOpen(false); openDocuments(true); }} secondary />
                <SmallButton label="Cancel" onPress={() => setAttachmentMenuOpen(false)} secondary />
              </View>
            </Pressable>
          </Modal>
        ) : null}
        {notesPanelOpen ? (
          <Modal
            animationType={pageAnimation}
            onRequestClose={() => setNotesPanelOpen(false)}
            transparent
            visible
          >
            <Pressable onPress={() => setNotesPanelOpen(false)} style={styles.documentsBackdrop}>
              <View
                onStartShouldSetResponder={() => true}
                onClick={(event) => event.stopPropagation()}
                onTouchEnd={(event) => event.stopPropagation()}
                style={styles.documentsPanel}
              >
                <View style={styles.headingRow}>
                  <Text style={styles.subheading}>Notes</Text>
                  <Pressable accessibilityRole="button" onPress={() => setNotesPanelOpen(false)} style={styles.textButton}>
                    <Text style={styles.textButtonLabel}>Close</Text>
                  </Pressable>
                </View>
                <Text accessibilityLiveRegion="polite" style={styles.helper}>
                  Select notes to ground assistant requests. The most recently selected note is the target for Add answer. {assistantSourceCount} of {MAX_ASSISTANT_SELECTED_SOURCES} selected.
                </Text>
                <ScrollView contentContainerStyle={styles.documentsList}>
                  {notes.length ? notes.map((note) => (
                    <View key={note.id} style={styles.documentRow}>
                      <Pressable onPress={() => void openNoteViewer(note)} style={styles.noteCopy}>
                        <Text style={styles.noteName}>{note.name}</Text>
                        <Text style={styles.noteMeta}>
                          {note.trashed
                            ? 'In trash'
                            : `${note.knowledge_scope} · ${note.extraction_status ?? 'pending'}`}
                        </Text>
                      </Pressable>
                      {!note.trashed ? (
                        <View style={styles.toolbar}>
                          <Pressable
                            accessibilityLabel={`${selectedNoteIds.includes(note.id) ? 'Remove' : 'Select'} ${note.name}`}
                            accessibilityRole="button"
                            disabled={!selectedNoteIds.includes(note.id) && assistantSourceLimitReached}
                            onPress={() => toggleNoteForAssistant(note)}
                            style={[styles.textButton, !selectedNoteIds.includes(note.id) && assistantSourceLimitReached && styles.buttonDisabled]}
                          >
                            <Text style={styles.textButtonLabel}>{selectedNoteIds.includes(note.id) ? 'Selected' : 'Select'}</Text>
                          </Pressable>
                          <Pressable accessibilityRole="button" disabled={busy} onPress={() => void reindex('note', note.id)} style={[styles.textButton, busy && styles.buttonDisabled]}>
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
        {noteViewer ? (
          <Modal animationType={pageAnimation} onRequestClose={closeNoteViewer} visible>
              <View style={styles.noteReaderBackdrop}>
                <View style={styles.noteReaderPanel}>
                <View style={[styles.headingRow, styles.noteReaderHeader]}>
                  <Text numberOfLines={1} style={[styles.subheading, styles.noteReaderTitle]}>{noteViewer.note.name}</Text>
                  {!conversationsDrawerOpen ? (
                    <SmallButton label="Open conversations" onPress={() => setConversationsDrawerOpen(true)} secondary />
                  ) : null}
                  <Pressable accessibilityRole="button" onPress={closeNoteViewer} style={styles.textButton}>
                    <Text style={styles.textButtonLabel}>Close</Text>
                  </Pressable>
                </View>
                <ScrollView contentContainerStyle={styles.noteReaderScrollContent} style={styles.noteReaderContent}>
                  {noteViewer.status === 'loading' ? (
                    <View style={styles.citationState}><ActivityIndicator color={colors.coral} /><Text style={styles.helper}>Loading note…</Text></View>
                  ) : noteViewer.status === 'failed' ? (
                    <View style={styles.citationState}>
                      <Text style={styles.citationStateText}>This note could not be loaded.</Text>
                      <SmallButton label="Retry" onPress={() => void openNoteViewer(noteViewer.note)} secondary />
                    </View>
                  ) : <>
                    <MarkdownText value={noteViewer.note.content ?? ''} style={styles.resultText} />
                  </>}
                </ScrollView>
              </View>
              {conversationsDrawerOpen ? (
                <View accessibilityLabel="Conversations" accessibilityRole="dialog" style={styles.conversationsDrawer}>
                  <View style={styles.headingRow}>
                    <Text style={styles.subheading}>Conversations</Text>
                    <Pressable accessibilityRole="button" onPress={() => setConversationsDrawerOpen(false)} style={styles.textButton}>
                      <Text style={styles.textButtonLabel}>Close conversations</Text>
                    </Pressable>
                  </View>
                  <ScrollView contentContainerStyle={styles.documentsList}>
                    {noteConversations.length ? noteConversations.map((conversation) => {
                      const expanded = expandedConversationId === conversation.id;
                      return (
                        <View key={conversation.id} style={styles.approvalCard}>
                          <Pressable accessibilityRole="button" accessibilityState={{ expanded }} onPress={() => setExpandedConversationId(expanded ? null : conversation.id)}>
                            <Text style={styles.noteName}>{conversation.title ?? 'Assistant conversation'}</Text>
                            <Text style={styles.helper}>{conversation.messages.length} messages · {expanded ? 'Close' : 'Open'} conversation</Text>
                          </Pressable>
                          {expanded ? conversation.messages.map((message) => (
                            <View key={message.id}>
                              <Text style={styles.helper}>{message.role}</Text>
                              <MarkdownText value={message.content} style={styles.resultText} />
                            </View>
                          )) : null}
                        </View>
                      );
                    }) : <Text style={styles.empty}>No approved assistant conversations are linked to this note.</Text>}
                  </ScrollView>
                </View>
              ) : null}
            </View>
          </Modal>
        ) : null}
        {citationViewer ? (
          <Modal animationType={pageAnimation} onRequestClose={closeCitationViewer} transparent visible>
            <Pressable onPress={closeCitationViewer} style={styles.documentsBackdrop}>
              <View accessibilityRole="dialog" onStartShouldSetResponder={() => true} style={styles.documentsPanel}>
                <View style={styles.headingRow}>
                  <Text style={styles.subheading}>{citationViewer.citation.name}</Text>
                  <Pressable accessibilityRole="button" onPress={closeCitationViewer} style={styles.textButton}>
                    <Text style={styles.textButtonLabel}>Close</Text>
                  </Pressable>
                </View>
                {citationViewer.status === 'loading' ? (
                  <View style={styles.citationState}><ActivityIndicator color={colors.coral} /><Text style={styles.helper}>Loading source…</Text></View>
                ) : citationViewer.status === 'ready' && citationViewer.content !== null ? (
                  <ScrollView style={styles.noteViewerContent}>
                    <MarkdownText value={citationViewer.content} style={styles.resultText} />
                  </ScrollView>
                ) : (
                  <Text style={styles.citationStateText}>
                    {citationViewer.status === 'pending' ? 'This document is still being prepared. Try again shortly.'
                      : citationViewer.status === 'unsupported' ? 'This document type cannot be displayed in the viewer.'
                        : citationViewer.status === 'failed' ? 'The document could not be loaded.'
                          : 'The document content is unavailable.'}
                    {citationViewer.detail ? ` (${citationViewer.detail})` : ''}
                  </Text>
                )}
              </View>
            </Pressable>
          </Modal>
        ) : null}
        {documentsPanelOpen ? (
          <Modal
            animationType={pageAnimation}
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
                    ? `Choose indexed documents to attach to your next assistant request. ${assistantSourceCount} of ${MAX_ASSISTANT_SELECTED_SOURCES} selected.`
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
                            disabled={!selectedForAssistant && assistantSourceLimitReached}
                            onPress={() => toggleAttachmentForAssistant(attachment.id)}
                            style={[styles.textButton, !selectedForAssistant && assistantSourceLimitReached && styles.buttonDisabled]}
                          >
                            <Text style={styles.textButtonLabel}>{selectedForAssistant ? 'Selected' : 'Select'}</Text>
                          </Pressable>
                        ) : null}
                        {!documentsSelectionMode && status !== 'unsupported' ? (
                          <Pressable accessibilityRole="button" disabled={busy} onPress={() => void reindex('attachment', attachment.id)} style={[styles.textButton, busy && styles.buttonDisabled]}>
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
      <Text style={styles.helper}>{selectedIds.length} of {approvals.length} selected. Unchecked changes will be rejected after confirmation.</Text>
      <View style={styles.toolbar}>
        <SmallButton label="Select all" onPress={onSelectAll} secondary disabled={busy} />
        <SmallButton label="Clear group" onPress={onClear} secondary disabled={busy} />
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
        label={`Apply selected changes (${selectedIds.length})`}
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
  const textAnchor = textValue(patch?.text_anchor);
  const patchOperation = patch?.operation;
  const sectionAction = patchOperation === 'add' || patchOperation === 'remove' || patchOperation === 'replace'
    ? patchOperation
    : null;
  const currentName = textValue(before?.name) ?? (approval.operation === 'create_note' ? 'New note' : 'Selected note');
  const proposedName = textValue(proposal.name) ?? currentName;
  const title = proposalSummary({ section: patchSection, name: proposedName, fallbackName: currentName });
  const sectionPreview = approval.operation === 'update_note'
    && patchSection
    && sectionAction
    ? buildProposalPreview({
      operation: sectionAction as SectionPatchOperation,
      section: patchSection,
      patchContent,
      currentContent: textValue(before?.content),
      textAnchor,
    })
    : null;
  const proposedContent = approval.operation === 'create_note'
    ? textValue(proposal.content) ?? 'No note content available.'
    : patchContent ?? (patch?.operation === 'remove'
      ? `Remove the “${patchSection ?? 'selected'}” section from ${currentName}.`
      : 'Patch details are unavailable.');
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
        <View style={styles.proposalHeadingRow}>
          <Text style={styles.noteName}>{title}</Text>
          {sectionPreview && sectionAction ? (
            <Text
              accessibilityLabel={`${sectionAction} section action`}
              testID="proposal-action-pill"
              style={[
                styles.actionPill,
                sectionAction === 'add'
                  ? styles.addActionPill
                  : sectionAction === 'remove'
                    ? styles.removeActionPill
                    : styles.replaceActionPill,
              ]}
            >
              {sectionAction}
            </Text>
          ) : null}
        </View>
        {approval.operation !== 'create_note' && textValue(proposal.preview) ? (
          <ProposalMarkdown value={textValue(proposal.preview) ?? ''} style={styles.helper} />
        ) : null}
        {sectionPreview ? (
          <View style={styles.sectionPreview}>
            <View style={[styles.proposalChange, styles.sectionProposalChange]}>
              <Text style={styles.comparisonLabel}>{textAnchor ? 'Current text' : sectionPreview.currentExcerpt ? 'Current note excerpt' : 'Current section'}</Text>
              {sectionPreview.currentSection
                ? <View testID="proposal-current-section"><ProposalMarkdown value={sectionPreview.currentSection} style={styles.comparisonBody} compactHeadingSpacing /></View>
                : sectionPreview.currentExcerpt
                  ? <View testID="proposal-current-section"><ProposalMarkdown value={sectionPreview.currentExcerpt} style={styles.comparisonBody} compactHeadingSpacing /></View>
                  : <Text style={styles.comparisonBody} testID="proposal-current-section">{sectionPreview.currentSummary}</Text>}
            </View>
            <View style={[styles.proposalChange, styles.sectionProposalChange]}>
              <Text style={[styles.comparisonLabel, styles.resultingSectionLabel]}>{textAnchor ? 'Resulting text' : sectionPreview.proposedReplacement ? 'Proposed replacement content' : 'Resulting section'}</Text>
              {sectionPreview.resultingSection
                ? <View testID="proposal-resulting-section"><ProposalMarkdown value={sectionPreview.resultingSection} style={styles.comparisonBody} compactHeadingSpacing /></View>
                : sectionPreview.proposedReplacement
                  ? <View testID="proposal-resulting-section"><ProposalMarkdown value={sectionPreview.proposedReplacement} style={styles.comparisonBody} compactHeadingSpacing /></View>
                  : <Text style={styles.comparisonBody} testID="proposal-resulting-section">{sectionPreview.resultingSummary}</Text>}
              {sectionPreview.proposedReplacement && sectionPreview.resultingSummary
                ? <Text style={styles.helper} testID="proposal-cannot-apply-warning">{sectionPreview.resultingSummary}</Text>
                : null}
            </View>
          </View>
        ) : (
          <View style={styles.proposalChange}>
            <Text style={styles.comparisonLabel}>{approval.operation === 'create_note' ? 'Proposed note' : 'Proposed change'}</Text>
            <ProposalMarkdown value={proposedContent} style={styles.comparisonBody} />
          </View>
        )}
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
  citationLink: { color: colors.coral, fontSize: 13, fontWeight: '700', paddingVertical: 3 },
  citationState: { alignItems: 'center', flexDirection: 'row', gap: spacing.sm, paddingVertical: spacing.md },
  citationStateText: { color: colors.inkSoft, fontSize: 13, paddingVertical: spacing.md },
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
  assistantProgress: { gap: 3, marginBottom: spacing.xs },
  assistantProgressComplete: { color: colors.muted },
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
  createNotePanel: {
    backgroundColor: colors.paper,
    borderTopLeftRadius: radius.lg,
    borderTopRightRadius: radius.lg,
    gap: spacing.sm,
    maxHeight: '90%',
    padding: spacing.lg,
  },
  createNoteFields: { gap: spacing.sm, paddingBottom: spacing.lg },
  createNoteContent: { minHeight: 220 },
  noteReaderBackdrop: { backgroundColor: colors.paper, flex: 1 },
  noteReaderPanel: { flex: 1, gap: spacing.sm, padding: spacing.lg },
  noteReaderHeader: { backgroundColor: colors.paper, elevation: 2, position: 'relative', zIndex: 2 },
  noteReaderContent: { flex: 1 },
  noteReaderScrollContent: { gap: spacing.md, paddingBottom: spacing.lg },
  noteReaderTitle: { flex: 1, minWidth: 0 },
  conversationsDrawer: {
    backgroundColor: colors.paper,
    borderLeftColor: colors.line,
    borderLeftWidth: 1,
    bottom: 0,
    elevation: 12,
    gap: spacing.md,
    maxWidth: 400,
    padding: spacing.lg,
    position: 'absolute',
    right: 0,
    top: 0,
    width: '88%',
    zIndex: 10,
  },
  noteViewerContent: { maxHeight: 220 },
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
  proposalHeadingRow: { alignItems: 'center', flexDirection: 'row', flexWrap: 'wrap', gap: spacing.xs },
  actionPill: { borderRadius: radius.pill, borderWidth: 1, fontSize: 10, fontWeight: '800', overflow: 'hidden', paddingHorizontal: 9, paddingVertical: 3, textTransform: 'uppercase' },
  addActionPill: { backgroundColor: '#E7F5E8', borderColor: '#98C99D', color: '#246B2D' },
  removeActionPill: { backgroundColor: '#FBE8E5', borderColor: '#E7A69A', color: '#9A3325' },
  replaceActionPill: { backgroundColor: '#FFF0D9', borderColor: '#E9BD78', color: '#8A5300' },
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
  sectionChoices: { flexDirection: 'row', flexWrap: 'wrap', gap: spacing.xs },
  sectionChoice: { backgroundColor: colors.paper, borderColor: colors.line, borderRadius: radius.pill, borderWidth: 1, paddingHorizontal: spacing.sm, paddingVertical: 5 },
  sectionChoiceSelected: { backgroundColor: colors.ink, borderColor: colors.ink },
  sectionChoiceText: { color: colors.inkSoft, fontSize: 12 },
  sectionChoiceTextSelected: { color: colors.white, fontWeight: '700' },
  proposalEditInput: { minHeight: 220 },
  proposalChange: {
    backgroundColor: colors.paper,
    borderRadius: radius.md,
    gap: 4,
    padding: spacing.sm,
  },
  sectionPreview: { gap: spacing.xs },
  sectionProposalChange: { gap: 2, paddingHorizontal: 8, paddingVertical: 6 },
  comparisonLabel: { color: colors.inkSoft, fontSize: 10, fontWeight: '800' },
  resultingSectionLabel: { marginBottom: 6 },
  comparisonTitle: { color: colors.ink, fontSize: 13, fontWeight: '800' },
  comparisonBody: { color: colors.inkSoft, fontSize: 12, lineHeight: 17 },
  helper: { color: colors.inkSoft, fontSize: 12, lineHeight: 18 },
  resultText: { color: colors.ink, fontSize: 14, lineHeight: 21 },
});
