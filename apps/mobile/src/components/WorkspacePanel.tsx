import * as DocumentPicker from 'expo-document-picker';
import { useCallback, useEffect, useState } from 'react';
import { ActivityIndicator, Alert, Linking, Modal, Platform, Pressable, StyleSheet, Text, TextInput, View } from 'react-native';

import {
  createRule,
  createFolder,
  createTag,
  createTopic,
  decideApprovalGroup,
  deleteRule,
  editApprovalProposal,
  dismissInterruptedApproval,
  deleteProviderCredential,
  deleteLlamaParseCredential,
  getLlamaParseCredentialStatus,
  getOperationMetrics,
  getWorkspaceAiSettings,
  getUserAiPreferences,
  getNote,
  importDriveFile,
  listAttachments,
  listApprovals,
  listFolders,
  listNotes,
  listNoteRevisions,
  listRules,
  listTags,
  listTopics,
  reindexAttachment,
  reindexNote,
  retrieveUpdateCandidates,
  revertNoteRevision,
  setNoteTrashed,
  submitAssistantRequest,
  submitSelectedNoteUpdates,
  synchronizeNotes,
  getProviderCredentialStatus,
  saveProviderCredential,
  saveLlamaParseCredential,
  updateNote,
  updateRule,
  updateWorkspaceAiSettings,
  updateUserAiPreferences,
  uploadFile,
  type Approval,
  type Attachment,
  type AssistantResult,
  type DriveFolder,
  type Note,
  type NoteRevision,
  type OperationMetrics,
  type Rule,
  type Tag,
  type Topic,
  type UpdateCandidate,
  type OcrTier,
  type UserAiPreferences,
} from '../api/client';
import { colors, radius, spacing } from '../theme';
import { groupProposalApprovals, proposalGroupKey, pruneSelection } from './approval-actions';

type Props = {
  sessionToken: string;
  pickDriveFiles: () => Promise<string[]>;
  drivePickerReady: boolean;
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

export function WorkspacePanel({ sessionToken, pickDriveFiles, drivePickerReady }: Props) {
  const [notes, setNotes] = useState<Note[]>([]);
  const [attachments, setAttachments] = useState<Attachment[]>([]);
  const [folders, setFolders] = useState<DriveFolder[]>([]);
  const [selectedAttachmentIds, setSelectedAttachmentIds] = useState<string[]>([]);
  const [topics, setTopics] = useState<Topic[]>([]);
  const [tags, setTags] = useState<Tag[]>([]);
  const [rules, setRules] = useState<Rule[]>([]);
  const [selected, setSelected] = useState<Note | null>(null);
  const [noteRevisions, setNoteRevisions] = useState<NoteRevision[]>([]);
  const [name, setName] = useState('');
  const [content, setContent] = useState('');
  const [newTopic, setNewTopic] = useState('');
  const [newTag, setNewTag] = useState('');
  const [newRule, setNewRule] = useState('');
  const [ruleScope, setRuleScope] = useState<Rule['scope_type']>('global');
  const [ruleScopeId, setRuleScopeId] = useState<string | null>(null);
  const [ruleOperation, setRuleOperation] = useState('*');
  const [editingRuleId, setEditingRuleId] = useState<string | null>(null);
  const [defaultCreateInstruction, setDefaultCreateInstruction] = useState('');
  const [aiPreferences, setAiPreferences] = useState<UserAiPreferences | null>(null);
  const [savingAiPreferences, setSavingAiPreferences] = useState(false);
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
  const [providerKeys, setProviderKeys] = useState<Record<'groq' | 'gemini' | 'nvidia_nim' | 'openrouter', string>>({ groq: '', gemini: '', nvidia_nim: '', openrouter: '' });
  const [configuredProviders, setConfiguredProviders] = useState<Record<'groq' | 'gemini' | 'nvidia_nim' | 'openrouter', boolean>>({ groq: false, gemini: false, nvidia_nim: false, openrouter: false });
  const [llamaParseApiKey, setLlamaParseApiKey] = useState('');
  const [hasLlamaParseCredential, setHasLlamaParseCredential] = useState(false);
  const [operationMetrics, setOperationMetrics] = useState<OperationMetrics | null>(null);
  const [showTrash, setShowTrash] = useState(false);
  const [busy, setBusy] = useState(true);
  const [message, setMessage] = useState<string | null>(null);

  const refresh = useCallback(async () => {
    await Promise.resolve();
    setBusy(true);
    try {
      await synchronizeNotes(sessionToken);
      const [nextNotes, nextAttachments, nextFolders, nextTopics, nextTags, nextRules, nextApprovals, providerStatuses, llamaParseCredential, metrics, aiSettings, nextAiPreferences] = await Promise.all([
        listNotes(sessionToken, showTrash),
        listAttachments(sessionToken, showTrash),
        listFolders(sessionToken),
        listTopics(sessionToken),
        listTags(sessionToken),
        listRules(sessionToken),
        listApprovals(sessionToken),
        Promise.all((['groq', 'gemini', 'nvidia_nim', 'openrouter'] as const).map(async (provider) => [provider, await getProviderCredentialStatus(sessionToken, provider)] as const)),
        getLlamaParseCredentialStatus(sessionToken),
        getOperationMetrics(sessionToken),
        getWorkspaceAiSettings(sessionToken),
        getUserAiPreferences(sessionToken),
      ]);
      setNotes(nextNotes);
      setAttachments(nextAttachments);
      setFolders(nextFolders);
      setTopics(nextTopics);
      setTags(nextTags);
      setRules(nextRules);
      setApprovals(nextApprovals);
      setSelectedApprovalIds((current) => pruneSelection(current, nextApprovals));
      setConfiguredProviders(Object.fromEntries(providerStatuses.map(([provider, status]) => [provider, status.configured])) as Record<'groq' | 'gemini' | 'nvidia_nim' | 'openrouter', boolean>);
      setHasLlamaParseCredential(llamaParseCredential.configured);
      setOperationMetrics(metrics);
      setDefaultCreateInstruction(aiSettings.default_create_instruction ?? '');
      setAiPreferences(nextAiPreferences);
      setMessage(null);
    } catch (error) {
      setMessage(error instanceof Error ? error.message : 'Workspace could not be loaded.');
    } finally {
      setBusy(false);
    }
  }, [sessionToken, showTrash]);

  useEffect(() => {
    let active = true;
    void synchronizeNotes(sessionToken).then(() => Promise.all([
      listNotes(sessionToken, showTrash),
      listAttachments(sessionToken, showTrash),
      listFolders(sessionToken),
      listTopics(sessionToken),
      listTags(sessionToken),
      listRules(sessionToken),
      listApprovals(sessionToken),
      Promise.all((['groq', 'gemini', 'nvidia_nim', 'openrouter'] as const).map(async (provider) => [provider, await getProviderCredentialStatus(sessionToken, provider)] as const)),
      getLlamaParseCredentialStatus(sessionToken),
      getOperationMetrics(sessionToken),
      getWorkspaceAiSettings(sessionToken),
      getUserAiPreferences(sessionToken),
    ]))
      .then(([nextNotes, nextAttachments, nextFolders, nextTopics, nextTags, nextRules, nextApprovals, providerStatuses, llamaParseCredential, metrics, aiSettings, nextAiPreferences]) => {
        if (!active) return;
        setNotes(nextNotes);
        setAttachments(nextAttachments);
        setFolders(nextFolders);
        setTopics(nextTopics);
        setTags(nextTags);
        setRules(nextRules);
        setApprovals(nextApprovals);
        setSelectedApprovalIds((current) => pruneSelection(current, nextApprovals));
        setConfiguredProviders(Object.fromEntries(providerStatuses.map(([provider, status]) => [provider, status.configured])) as Record<'groq' | 'gemini' | 'nvidia_nim' | 'openrouter', boolean>);
        setHasLlamaParseCredential(llamaParseCredential.configured);
        setOperationMetrics(metrics);
        setDefaultCreateInstruction(aiSettings.default_create_instruction ?? '');
        setAiPreferences(nextAiPreferences);
        setMessage(null);
      })
      .catch((error: unknown) => {
        if (active) {
          setMessage(error instanceof Error ? error.message : 'Workspace could not be loaded.');
        }
      })
      .finally(() => {
        if (active) setBusy(false);
      });
    return () => {
      active = false;
    };
  }, [sessionToken, showTrash]);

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
      setMessage(error instanceof Error ? error.message : 'Note could not be opened.');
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
      setMessage(error instanceof Error ? error.message : 'Note could not be saved.');
      setBusy(false);
    }
  };

  const saveDefaultCreateInstruction = async () => {
    setBusy(true);
    try {
      const settings = await updateWorkspaceAiSettings(sessionToken, {
        default_create_instruction: defaultCreateInstruction.trim() || null,
      });
      setDefaultCreateInstruction(settings.default_create_instruction ?? '');
      setMessage('Default create instruction saved.');
    } catch (error) {
      setMessage(error instanceof Error ? error.message : 'Default instruction could not be saved.');
    } finally {
      setBusy(false);
    }
  };

  const saveAiPreferences = async (next: UserAiPreferences['llm']['enabled_models'], tier: OcrTier) => {
    if (!aiPreferences) return;
    setSavingAiPreferences(true);
    try {
      const saved = await updateUserAiPreferences(sessionToken, {
        schema_version: aiPreferences.schema_version,
        llm: { enabled_models: next },
        ocr: { tier },
      });
      setAiPreferences(saved);
      setMessage('AI preferences saved.');
    } catch (error) {
      setMessage(error instanceof Error ? error.message : 'AI preferences could not be saved.');
    } finally {
      setSavingAiPreferences(false);
    }
  };

  const toggleAiModel = (provider: string, model: string) => {
    if (!aiPreferences || savingAiPreferences) return;
    const current = aiPreferences.llm.enabled_models[provider];
    const enabled = current === undefined || current.includes(model);
    const nextModels = { ...aiPreferences.llm.enabled_models };
    const providerModels = current ?? aiPreferences.available_models.filter((item) => item.provider === provider).map((item) => item.model);
    nextModels[provider] = enabled ? providerModels.filter((item) => item !== model) : [...providerModels, model];
    void saveAiPreferences(nextModels, aiPreferences.ocr.tier);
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
      setMessage(error instanceof Error ? error.message : 'Drive version could not be restored.');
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
      setMessage(error instanceof Error ? error.message : 'Trash state could not be changed.');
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
      setMessage(error instanceof Error ? error.message : 'Drive sync failed.');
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
      setMessage(error instanceof Error ? error.message : 'Re-indexing failed.');
      setBusy(false);
    }
  };

  const upload = async (
    knowledgeScope?: 'personal' | 'folder' | 'global',
    parentId?: string,
  ) => {
    const result = await DocumentPicker.getDocumentAsync({ copyToCacheDirectory: true });
    if (result.canceled) return;
    setBusy(true);
    try {
      const asset = result.assets[0];
      const response = await fetch(asset.uri);
      await uploadFile(sessionToken, {
        name: asset.name,
        mimeType: asset.mimeType ?? 'application/octet-stream',
        content: await response.arrayBuffer(),
        knowledgeScope,
        parentId,
      });
      setMessage(`${asset.name} uploaded to ${knowledgeScope ?? 'folder'} knowledge.`);
      await sync();
    } catch (error) {
      setMessage(error instanceof Error ? error.message : 'File upload failed.');
      setBusy(false);
    }
  };

  const importFromDrive = async (
    knowledgeScope?: 'personal' | 'folder' | 'global',
    parentId?: string,
  ) => {
    setBusy(true);
    try {
      const driveFileIds = await pickDriveFiles();
      if (!driveFileIds.length) return;
      await Promise.all(
        driveFileIds.map((driveFileId) =>
          importDriveFile(sessionToken, { driveFileId, knowledgeScope, parentId }),
        ),
      );
      setMessage(
        `${driveFileIds.length} Drive file${driveFileIds.length === 1 ? '' : 's'} queued for indexing.`,
      );
      await refresh();
    } catch (error) {
      setMessage(error instanceof Error ? error.message : 'Drive file import failed.');
    } finally {
      setBusy(false);
    }
  };

  const addOrganizationItem = async (kind: 'topic' | 'tag') => {
    const value = kind === 'topic' ? newTopic : newTag;
    if (!value.trim()) return;
    setBusy(true);
    try {
      if (kind === 'topic') {
        await createTopic(sessionToken, value);
        setNewTopic('');
      } else {
        await createTag(sessionToken, value);
        setNewTag('');
      }
      await refresh();
    } catch (error) {
      setMessage(error instanceof Error ? error.message : `${kind} could not be created.`);
      setBusy(false);
    }
  };

  const saveRule = async () => {
    if (!newRule.trim()) return;
    if (!editingRuleId && ruleScope !== 'global' && !ruleScopeId) {
      setMessage(`Select a ${ruleScope} before creating its rule.`);
      return;
    }
    setBusy(true);
    try {
      if (editingRuleId) {
        await updateRule(sessionToken, editingRuleId, { instruction: newRule.trim() });
      } else {
        await createRule(sessionToken, {
          scopeType: ruleScope,
          ...(ruleScope === 'global' ? {} : { scopeId: ruleScopeId ?? undefined }),
          operation: ruleOperation,
          instruction: newRule.trim(),
        });
      }
      setNewRule('');
      setRuleScope('global');
      setRuleScopeId(null);
      setRuleOperation('*');
      setEditingRuleId(null);
      await refresh();
    } catch (error) {
      setMessage(error instanceof Error ? error.message : 'Rule could not be saved.');
      setBusy(false);
    }
  };

  const editRule = (rule: Rule) => {
    setEditingRuleId(rule.id);
    setNewRule(rule.instruction);
    setRuleScope(rule.scope_type);
    setRuleScopeId(rule.scope_id);
    setRuleOperation(rule.operation);
  };

  const cancelRuleEdit = () => {
    setEditingRuleId(null);
    setNewRule('');
    setRuleScope('global');
    setRuleScopeId(null);
    setRuleOperation('*');
  };

  const setRuleEnabled = async (rule: Rule, enabled: boolean) => {
    setBusy(true);
    try {
      await updateRule(sessionToken, rule.id, { enabled });
      await refresh();
    } catch (error) {
      setMessage(error instanceof Error ? error.message : 'Rule could not be updated.');
      setBusy(false);
    }
  };

  const removeRule = async (rule: Rule) => {
    setBusy(true);
    try {
      await deleteRule(sessionToken, rule.id);
      if (editingRuleId === rule.id) cancelRuleEdit();
      await refresh();
    } catch (error) {
      setMessage(error instanceof Error ? error.message : 'Rule could not be deleted.');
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
      const errorMessage = error instanceof Error ? error.message : 'Assistant request failed.';
      setMessage(errorMessage);
      setAssistantRequestStatus({ kind: 'error', message: errorMessage });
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
        .catch((error) => setMessage(error instanceof Error ? error.message : 'Update target retrieval failed.'));
    }
  };

  const toggleActionNote = (noteId: string) => {
    setActionNoteIds((ids) => {
      if (ids.includes(noteId)) return ids.filter((id) => id !== noteId);
      if (sourceCount(actionSourceNoteIds, actionSourceAttachmentIds) >= 10) {
        setMessage('Select at most 10 sources for an action.');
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
      setMessage(`${source.name} cannot be used because its file type is not supported for indexing.`);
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
      setMessage(error instanceof Error ? error.message : `${source.name} could not be queued for indexing.`);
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
        setMessage('Select at most 10 sources for an action.');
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
        setMessage('Select at most 10 sources for an action.');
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
      setMessage('Select at least one note to update.');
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
        setMessage(error instanceof Error ? error.message : 'Update proposals could not be created.');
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
      setMessage(error instanceof Error ? error.message : 'Folder could not be created.');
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
      setMessage(error instanceof Error ? error.message : 'Note could not be moved.');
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
      setMessage(error instanceof Error ? error.message : 'Proposal edit could not be saved.');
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
                setMessage(error instanceof Error ? error.message : 'Proposal decision failed.');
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
      setMessage(error instanceof Error ? error.message : 'Interrupted proposal could not be dismissed.');
      setBusy(false);
    }
  };

  const saveProviderKey = (provider: 'groq' | 'gemini' | 'nvidia_nim' | 'openrouter') => {
    const apiKey = providerKeys[provider].trim();
    if (!apiKey) return;
    Alert.alert('Encrypt and save key?', `Your ${provider} key will be encrypted before storage and cannot be displayed again.`, [
      { text: 'Cancel', style: 'cancel' },
      { text: 'Save encrypted key', onPress: () => void (async () => {
        setBusy(true);
        try {
          await saveProviderCredential(sessionToken, provider, apiKey);
          setProviderKeys((current) => ({ ...current, [provider]: '' }));
          setConfiguredProviders((current) => ({ ...current, [provider]: true }));
          setMessage(`${provider} key saved as encrypted credential.`);
        } catch (error) {
          setMessage(error instanceof Error ? error.message : `${provider} key could not be saved.`);
        } finally { setBusy(false); }
      })() },
    ]);
  };

  const removeProviderKey = async (provider: 'groq' | 'gemini' | 'nvidia_nim' | 'openrouter') => {
    setBusy(true);
    try {
      await deleteProviderCredential(sessionToken, provider);
      setConfiguredProviders((current) => ({ ...current, [provider]: false }));
      setMessage(`${provider} key removed.`);
    } catch (error) {
      setMessage(error instanceof Error ? error.message : `${provider} key could not be removed.`);
    } finally {
      setBusy(false);
    }
  };

  const savePersonalLlamaParseKey = async () => {
    if (!llamaParseApiKey.trim()) return;
    setBusy(true);
    try {
      await saveLlamaParseCredential(sessionToken, llamaParseApiKey);
      setLlamaParseApiKey('');
      setHasLlamaParseCredential(true);
      setMessage('Personal LlamaParse key saved securely.');
    } catch (error) {
      setMessage(error instanceof Error ? error.message : 'LlamaParse key could not be saved.');
    } finally {
      setBusy(false);
    }
  };

  const removePersonalLlamaParseKey = async () => {
    setBusy(true);
    try {
      await deleteLlamaParseCredential(sessionToken);
      setHasLlamaParseCredential(false);
      setMessage('Personal LlamaParse key removed.');
    } catch (error) {
      setMessage(error instanceof Error ? error.message : 'LlamaParse key could not be removed.');
    } finally {
      setBusy(false);
    }
  };

  return (
    <View style={styles.panel}>
      <View style={styles.headingRow}>
        <View>
          <Text style={styles.kicker}>YOUR LIBRARY</Text>
          <Text style={styles.heading}>Notes and organization</Text>
        </View>
        {busy ? <ActivityIndicator color={colors.ink} /> : null}
      </View>
      <View style={styles.toolbar}>
        <SmallButton label="Upload private file" onPress={() => void upload('personal')} secondary />
        <SmallButton
          label="Import from Drive"
          onPress={() => void importFromDrive('personal')}
          disabled={!drivePickerReady}
          secondary
        />
        <SmallButton label="Upload global file" onPress={() => void upload('global')} secondary />
        <SmallButton label="Sync Drive" onPress={sync} secondary />
        <SmallButton
          label={showTrash ? 'Hide trash' : 'Show trash'}
          onPress={() => setShowTrash((value) => !value)}
          secondary
        />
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

      {attachments.length ? (
        <View style={styles.noteList}>
          <Text style={styles.subheading}>Attachments for assistant</Text>
          {attachments.map((attachment) => {
            const selectedForAssistant = selectedAttachmentIds.includes(attachment.id);
            return (
              <Pressable
                key={attachment.id}
                accessibilityLabel={`Select ${attachment.name} for assistant`}
                onPress={() =>
                  setSelectedAttachmentIds((ids) =>
                    ids.includes(attachment.id)
                      ? ids.filter((id) => id !== attachment.id)
                      : [...ids, attachment.id],
                  )
                }
                style={styles.noteRow}
              >
                <View style={styles.noteCopy}>
                  <Text style={styles.noteName}>{attachment.name}</Text>
                  <Text style={styles.noteMeta}>
                    {attachment.knowledge_scope} · {attachment.mime_type} · {attachment.extraction_status ?? 'pending'}
                  </Text>
                </View>
                <View style={styles.attachmentActions}>
                  {attachment.extraction_status !== 'unsupported' ? (
                    <Pressable
                      onPress={() => void reindex('attachment', attachment.id)}
                      style={styles.textButton}
                    >
                      <Text style={styles.textButtonLabel}>Re-index</Text>
                    </Pressable>
                  ) : null}
                  <Text style={styles.textButtonLabel}>{selectedForAssistant ? 'Selected' : 'Select'}</Text>
                </View>
              </Pressable>
            );
          })}
        </View>
      ) : null}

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
        {assistantRequestStatus.kind === 'error' ? (
          <Text accessibilityRole="alert" style={[styles.assistantStatus, styles.assistantError]}>
            API request failed: {assistantRequestStatus.message}
          </Text>
        ) : (
          <Text accessibilityLiveRegion="polite" accessibilityRole="status" style={styles.assistantStatus}>
            {assistantRequestStatus.kind === 'sending'
              ? 'Request sent to the API — the assistant is working…'
              : assistantRequestStatus.kind === 'complete'
                ? assistantRequestStatus.message
                : 'Press Enter to send your question.'}
          </Text>
        )}
        <View style={styles.toolbar}>
          <SmallButton label="From notes" onPress={() => setAssistantResponseMode('notes')} secondary={assistantResponseMode !== 'notes'} />
          <SmallButton label="General" onPress={() => setAssistantResponseMode('general')} secondary={assistantResponseMode !== 'general'} />
          <SmallButton label="Combined" onPress={() => setAssistantResponseMode('combined')} secondary={assistantResponseMode !== 'combined'} />
        </View>
        <Text style={styles.helper}>
          {hasLlamaParseCredential
            ? 'A personal LlamaParse key is active for your PDF extraction.'
            : 'Add your personal LlamaParse key to extract PDFs.'}
        </Text>
        <TextInput
          accessibilityLabel="Personal LlamaParse API key"
          autoCapitalize="none"
          autoCorrect={false}
          onChangeText={setLlamaParseApiKey}
          placeholder="Personal LlamaParse API key"
          secureTextEntry
          style={styles.input}
          value={llamaParseApiKey}
        />
        <View style={styles.toolbar}>
          <SmallButton label="Save LlamaParse key" onPress={() => void savePersonalLlamaParseKey()} secondary />
          {hasLlamaParseCredential ? (
            <SmallButton label="Remove key" onPress={() => void removePersonalLlamaParseKey()} secondary />
          ) : null}
        </View>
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
        <Text style={styles.helper}>Add one or more encrypted AI provider keys. The assistant selects the best available provider and falls back when needed.</Text>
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
        {(['groq', 'gemini', 'nvidia_nim', 'openrouter'] as const).map((provider) => (
          <View key={provider}>
            <Text style={styles.helper}>{provider}: {configuredProviders[provider] ? 'encrypted credential configured' : 'no credential configured'}</Text>
            <TextInput
              accessibilityLabel={`${provider} API key`}
              autoCapitalize="none"
              autoCorrect={false}
              onChangeText={(value) => setProviderKeys((current) => ({ ...current, [provider]: value }))}
              placeholder={`${provider} API key`}
              secureTextEntry
              style={styles.input}
              value={providerKeys[provider]}
            />
            <View style={styles.toolbar}>
              <SmallButton label={`Save ${provider} key`} onPress={() => saveProviderKey(provider)} secondary />
              {configuredProviders[provider] ? <SmallButton label="Remove key" onPress={() => void removeProviderKey(provider)} secondary /> : null}
            </View>
          </View>
        ))}
        {aiPreferences ? (
          <View style={styles.aiPreferences}>
            <Text style={styles.subheading}>AI preferences</Text>
            <Text style={styles.helper}>Enable only models with a configured personal credential. The server still enforces capability and quota rules.</Text>
            {aiPreferences.available_models.map((item) => {
              const providerSelection = aiPreferences.llm.enabled_models[item.provider];
              const enabled = providerSelection === undefined || providerSelection.includes(item.model);
              return (
                <Pressable
                  accessibilityLabel={`${enabled ? 'Disable' : 'Enable'} ${item.provider} ${item.model}`}
                  disabled={savingAiPreferences || !item.configured}
                  key={`${item.provider}:${item.model}`}
                  onPress={() => toggleAiModel(item.provider, item.model)}
                  style={[styles.noteRow, !item.configured ? styles.disabledRow : null]}
                >
                  <View style={styles.noteCopy}>
                    <Text style={styles.noteName}>{item.provider}: {item.model}</Text>
                    <Text style={styles.noteMeta}>{!item.configured ? 'Credential required' : enabled ? 'Enabled for assistant calls' : 'Disabled by you'}</Text>
                  </View>
                  <Text style={styles.noteMeta}>{enabled ? 'ON' : 'OFF'}</Text>
                </Pressable>
              );
            })}
            <Text style={styles.helper}>OCR tier (default: Fast). Higher tiers use more LlamaParse credits per page.</Text>
            <View style={styles.toolbar}>
              {([
                ['fast', 'Fast · 1 credit/page'],
                ['cost_effective', 'Cost-effective · 3 credits/page'],
                ['agentic', 'Agentic · 10 credits/page'],
                ['agentic_plus', 'Agentic Plus · 25 credits/page'],
              ] as const).map(([tier, label]) => (
                <SmallButton
                  key={tier}
                  label={label}
                  onPress={() => void saveAiPreferences(aiPreferences.llm.enabled_models, tier)}
                  secondary={aiPreferences.ocr.tier !== tier || !hasLlamaParseCredential}
                  disabled={!hasLlamaParseCredential || savingAiPreferences}
                />
              ))}
            </View>
          </View>
        ) : null}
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
      </View>

      <View style={styles.organization}>
        <Text style={styles.subheading}>Organization</Text>
        <Text style={styles.subheading}>AI Settings</Text>
        <Text style={styles.helper}>
          Used only for Create without an instruction. A typed instruction always takes priority.
        </Text>
        <TextInput
          accessibilityLabel="Default Create Instruction"
          multiline
          onChangeText={setDefaultCreateInstruction}
          placeholder="Create a concise project brief from selected sources..."
          style={[styles.input, styles.assistantInput]}
          textAlignVertical="top"
          value={defaultCreateInstruction}
        />
        <View style={styles.toolbar}>
          <SmallButton label="Project brief" onPress={() => setDefaultCreateInstruction('Create a concise project brief with goals, decisions, milestones, risks, and next steps.')} secondary />
          <SmallButton label="Meeting notes" onPress={() => setDefaultCreateInstruction('Create meeting notes with decisions, owners, deadlines, and unresolved questions.')} secondary />
          <SmallButton label="Save default" onPress={() => void saveDefaultCreateInstruction()} secondary />
        </View>
        <View style={styles.toolbar}>
          <TextInput
            accessibilityLabel="New workspace folder name"
            onChangeText={setNewFolderName}
            placeholder="New folder name"
            style={styles.input}
            value={newFolderName}
          />
          <SmallButton label="Create folder" onPress={() => void createWorkspaceFolder()} secondary />
        </View>
        {folders.length ? (
          <View style={styles.noteList}>
            <Text style={styles.helper}>Folder actions</Text>
            {folders.map((folder) => (
              <View key={folder.drive_file_id} style={styles.noteRow}>
                <Text style={styles.noteName}>{folder.name}</Text>
                <View style={styles.attachmentActions}>
                  <Pressable
                    onPress={() => void upload(undefined, folder.drive_file_id)}
                    style={styles.textButton}
                  >
                    <Text style={styles.textButtonLabel}>Upload</Text>
                  </Pressable>
                  <Pressable
                    disabled={!drivePickerReady}
                    onPress={() => void importFromDrive(undefined, folder.drive_file_id)}
                    style={[styles.textButton, !drivePickerReady && styles.buttonDisabled]}
                  >
                    <Text style={styles.textButtonLabel}>Import Drive</Text>
                  </Pressable>
                </View>
              </View>
            ))}
          </View>
        ) : null}
        <Composer
          label="Topic"
          value={newTopic}
          onChange={setNewTopic}
          onAdd={() => void addOrganizationItem('topic')}
        />
        <Text style={styles.chips}>{topics.map((value) => value.name).join('  ·  ') || 'No topics'}</Text>
        <Composer
          label="Tag"
          value={newTag}
          onChange={setNewTag}
          onAdd={() => void addOrganizationItem('tag')}
        />
        <Text style={styles.chips}>{tags.map((value) => `#${value.name}`).join('  ') || 'No tags'}</Text>
        <RuleEditor
          editing={editingRuleId !== null}
          folders={folders}
          notes={notes}
          onCancel={cancelRuleEdit}
          onDelete={(rule) => void removeRule(rule)}
          onEdit={editRule}
          onSave={() => void saveRule()}
          onSetEnabled={(rule, enabled) => void setRuleEnabled(rule, enabled)}
          onSetInstruction={setNewRule}
          onSetOperation={setRuleOperation}
          onSetScope={(scope) => {
            setRuleScope(scope);
            setRuleScopeId(null);
          }}
          onSetScopeId={setRuleScopeId}
          operation={ruleOperation}
          rules={rules}
          scope={ruleScope}
          scopeId={ruleScopeId}
          instruction={newRule}
        />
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
      disabled={disabled}
      onPress={onPress}
      style={[styles.smallButton, secondary && styles.secondaryButton, disabled && styles.buttonDisabled]}
    >
      <Text style={[styles.smallButtonLabel, secondary && styles.secondaryButtonLabel]}>{label}</Text>
    </Pressable>
  );
}

function RuleEditor({
  editing,
  folders,
  notes,
  onCancel,
  onDelete,
  onEdit,
  onSave,
  onSetEnabled,
  onSetInstruction,
  onSetOperation,
  onSetScope,
  onSetScopeId,
  operation,
  rules,
  scope,
  scopeId,
  instruction,
}: {
  editing: boolean;
  folders: DriveFolder[];
  notes: Note[];
  onCancel: () => void;
  onDelete: (rule: Rule) => void;
  onEdit: (rule: Rule) => void;
  onSave: () => void;
  onSetEnabled: (rule: Rule, enabled: boolean) => void;
  onSetInstruction: (value: string) => void;
  onSetOperation: (value: string) => void;
  onSetScope: (value: Rule['scope_type']) => void;
  onSetScopeId: (value: string | null) => void;
  operation: string;
  rules: Rule[];
  scope: Rule['scope_type'];
  scopeId: string | null;
  instruction: string;
}) {
  const targets = scope === 'folder'
    ? folders.map((folder) => ({ id: folder.drive_file_id, name: folder.name }))
    : notes.map((note) => ({ id: note.id, name: note.name }));
  const targetLabel = scope === 'folder' ? 'folder' : 'note';

  return (
    <View style={styles.ruleEditor}>
      <Text style={styles.subheading}>{editing ? 'Edit rule' : 'Add rule'}</Text>
      <Text style={styles.helper}>
        Rules guide AI-created and AI-updated notes. The scope and operation cannot be changed after creation.
      </Text>
      {!editing ? (
        <>
          <Text style={styles.ruleLabel}>Scope</Text>
          <View style={styles.choiceRow}>
            {(['global', 'folder', 'note'] as const).map((value) => (
              <Pressable
                accessibilityRole="button"
                key={value}
                onPress={() => onSetScope(value)}
                style={[styles.choice, scope === value && styles.choiceSelected]}
              >
                <Text style={[styles.choiceLabel, scope === value && styles.choiceLabelSelected]}>
                  {value}
                </Text>
              </Pressable>
            ))}
          </View>
          {scope !== 'global' ? (
            <>
              <Text style={styles.ruleLabel}>Applies to</Text>
              {targets.length ? (
                <View style={styles.choiceRow}>
                  {targets.map((target) => (
                      <Pressable
                        accessibilityRole="button"
                        key={target.id}
                        onPress={() => onSetScopeId(target.id)}
                        style={[styles.choice, scopeId === target.id && styles.choiceSelected]}
                      >
                        <Text style={[styles.choiceLabel, scopeId === target.id && styles.choiceLabelSelected]}>
                          {target.name}
                        </Text>
                      </Pressable>
                  ))}
                </View>
              ) : (
                <Text style={styles.helper}>Create a {targetLabel} first, then return to add its rule.</Text>
              )}
            </>
          ) : null}
          <Text style={styles.ruleLabel}>Operation</Text>
          <View style={styles.choiceRow}>
            {['*', 'create_note', 'update_note'].map((value) => (
              <Pressable
                accessibilityRole="button"
                key={value}
                onPress={() => onSetOperation(value)}
                style={[styles.choice, operation === value && styles.choiceSelected]}
              >
                <Text style={[styles.choiceLabel, operation === value && styles.choiceLabelSelected]}>
                  {value === '*' ? 'All AI actions' : value.replace('_', ' ')}
                </Text>
              </Pressable>
            ))}
          </View>
        </>
      ) : null}
      <TextInput
        accessibilityLabel="Rule instruction"
        multiline
        onChangeText={onSetInstruction}
        placeholder="Describe the instruction the AI must follow"
        style={[styles.input, styles.ruleInstruction]}
        value={instruction}
      />
      <View style={styles.toolbar}>
        <SmallButton label={editing ? 'Save rule' : 'Add rule'} onPress={onSave} secondary />
        {editing ? <SmallButton label="Cancel" onPress={onCancel} secondary /> : null}
      </View>
      <Text style={styles.ruleLabel}>Saved rules</Text>
      {rules.length ? rules.map((rule) => (
        <View key={rule.id} style={styles.ruleRow}>
          <Text style={styles.resultText}>{rule.instruction}</Text>
          <Text style={styles.ruleMeta}>
            {rule.scope_type} · {rule.operation} · {rule.enabled ? 'enabled' : 'disabled'}
          </Text>
          <View style={styles.toolbar}>
            <SmallButton label="Edit" onPress={() => onEdit(rule)} secondary />
            <SmallButton
              label={rule.enabled ? 'Disable' : 'Enable'}
              onPress={() => onSetEnabled(rule, !rule.enabled)}
              secondary
            />
            <SmallButton label="Delete" onPress={() => onDelete(rule)} secondary />
          </View>
        </View>
      )) : <Text style={styles.helper}>No rules configured.</Text>}
    </View>
  );
}

function Composer({
  label,
  value,
  onChange,
  onAdd,
}: {
  label: string;
  value: string;
  onChange: (value: string) => void;
  onAdd: () => void;
}) {
  return (
    <View style={styles.composer}>
      <TextInput
        accessibilityLabel={`New ${label}`}
        onChangeText={onChange}
        placeholder={`New ${label.toLowerCase()}`}
        style={[styles.input, styles.composerInput]}
        value={value}
      />
      <SmallButton label={`Add ${label}`} onPress={onAdd} secondary />
    </View>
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
  aiPreferences: {
    backgroundColor: colors.paper,
    borderRadius: radius.md,
    gap: spacing.sm,
    padding: spacing.md,
  },
  disabledRow: { opacity: 0.55 },
  assistantInput: { minHeight: 96 },
  assistantStatus: { color: colors.inkSoft, fontSize: 12 },
  assistantError: { color: colors.coral, fontWeight: '700' },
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
  organization: {
    borderTopColor: colors.line,
    borderTopWidth: 1,
    gap: spacing.sm,
    paddingTop: spacing.lg,
  },
  ruleEditor: {
    backgroundColor: colors.white,
    borderColor: colors.line,
    borderRadius: radius.md,
    borderWidth: 1,
    gap: spacing.sm,
    padding: spacing.md,
  },
  ruleLabel: { color: colors.ink, fontSize: 12, fontWeight: '800' },
  ruleInstruction: { minHeight: 90, textAlignVertical: 'top' },
  choiceRow: { flexDirection: 'row', flexWrap: 'wrap', gap: spacing.xs },
  choice: {
    backgroundColor: colors.paper,
    borderColor: colors.line,
    borderRadius: radius.md,
    borderWidth: 1,
    paddingHorizontal: 10,
    paddingVertical: 8,
  },
  choiceSelected: { backgroundColor: colors.ink, borderColor: colors.ink },
  choiceLabel: { color: colors.ink, fontSize: 12, fontWeight: '800' },
  choiceLabelSelected: { color: colors.white },
  ruleRow: { borderTopColor: colors.line, borderTopWidth: 1, gap: spacing.xs, paddingTop: spacing.sm },
  ruleMeta: { color: colors.inkSoft, fontSize: 11 },
  composer: { alignItems: 'center', flexDirection: 'row', gap: spacing.sm },
  composerInput: { flex: 1 },
  chips: { color: colors.inkSoft, fontSize: 13, lineHeight: 20 },
});
