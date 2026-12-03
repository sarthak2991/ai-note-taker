import { describe, expect, it } from 'vitest';

import { assistantFlowLabels, workspaceLibraryLabels } from '../src/components/workspace-library';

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
});
