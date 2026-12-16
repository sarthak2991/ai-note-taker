import { describe, expect, it } from 'vitest';

import {
  assistantFlowLabels,
  assistantSourceSelectionCount,
  MAX_ASSISTANT_SELECTED_SOURCES,
  workspaceLibraryLabels,
} from '../src/components/workspace-library';
import {
  assistantProgressHistory,
  assistantProgressMessage,
} from '../src/components/assistant-progress';

describe('workspace library controls', () => {
  it('keeps notes in their own panel and separates them from indexed documents', () => {
    expect(workspaceLibraryLabels.showNotes).toBe('Show notes');
    expect(workspaceLibraryLabels.showDocuments).toBe('Show documents');
    expect(workspaceLibraryLabels.chooseNote).toBe('Choose note');
    expect(workspaceLibraryLabels.attachIndexedDocument).toBe('Attach indexed document');
    expect(workspaceLibraryLabels.chooseNote).not.toBe(workspaceLibraryLabels.attachIndexedDocument);
  });
});

describe('assistant flow controls', () => {
  it('exposes only the default Q&A and command flows', () => {
    expect(Object.values(assistantFlowLabels)).toEqual(['Q&A', 'Create', 'Update']);
    expect(Object.values(assistantFlowLabels)).not.toContain('From notes');
    expect(Object.values(assistantFlowLabels)).not.toContain('General');
    expect(Object.values(assistantFlowLabels)).not.toContain('Combined');
  });

  it('counts selected notes and documents against one shared source limit', () => {
    expect(MAX_ASSISTANT_SELECTED_SOURCES).toBe(10);
    expect(assistantSourceSelectionCount(['note-1', 'note-2'], ['document-1'])).toBe(3);
    expect(
      assistantSourceSelectionCount(
        Array.from({ length: 9 }, (_, index) => `note-${index}`),
        ['document-1'],
      ),
    ).toBe(MAX_ASSISTANT_SELECTED_SOURCES);
  });

  it('shows the approved assistant stage and completed proposal count', () => {
    expect(assistantProgressMessage({ stage: 'Drafting changes', completed: 2, total: 4 })).toBe(
      'Drafting changes (2 of 4 proposals)',
    );
    expect(assistantProgressMessage({ stage: 'Finding relevant sources' })).toBe(
      'Finding relevant sources',
    );
    expect(assistantProgressHistory([
      { stage: 'Finding relevant sources' },
      { stage: 'Generating answer' },
      { stage: 'Saving response' },
    ])).toEqual(['Finding relevant sources', 'Generating answer', 'Saving response']);
  });
});
