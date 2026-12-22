export const workspaceLibraryLabels = {
  showNotes: 'Show notes',
  showDocuments: 'Show documents',
  chooseNote: 'Choose note',
  attachIndexedDocument: 'Attach indexed document',
} as const;

export const assistantFlowLabels = {
  qa: 'Q&A',
  create: 'Create',
  update: 'Update',
} as const;

export const MAX_ASSISTANT_SELECTED_SOURCES = 10;

export function assistantSourceSelectionCount(
  noteIds: readonly string[],
  attachmentIds: readonly string[],
): number {
  return noteIds.length + attachmentIds.length;
}
