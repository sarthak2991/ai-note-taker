import { describe, expect, it } from 'vitest';

import { groupApprovalsByNote, groupProposalApprovals, pendingNoteApprovals, pruneSelection, runWithConcurrency } from '../src/components/approval-actions';
import type { Approval } from '../src/api/client';

const approval = (overrides: Partial<Approval>): Approval => ({
  id: 'approval-1',
  status: 'pending',
  operation: 'update_note',
  target_type: 'note',
  target_id: 'note-1',
  expected_drive_revision_id: 'revision-1',
  proposal: {},
  created_at: '2026-11-20T00:00:00Z',
  decided_at: null,
  error_code: null,
  error_message: null,
  ...overrides,
});

it('groups same-note changes and caps concurrent note work', async () => {
  const groups = groupApprovalsByNote([
    approval({ id: 'one-a', target_id: 'one' }),
    approval({ id: 'one-b', target_id: 'one' }),
    approval({ id: 'two', target_id: 'two' }),
  ]);
  let active = 0;
  let maxActive = 0;
  await runWithConcurrency(groups, 1, async () => {
    active += 1;
    maxActive = Math.max(maxActive, active);
    await Promise.resolve();
    active -= 1;
  });

  expect(groups.map((group) => group.length)).toEqual([2, 1]);
  expect(maxActive).toBe(1);
});

describe('pendingNoteApprovals', () => {
  it('includes only pending changes to existing notes', () => {
    const result = pendingNoteApprovals([
      approval({ id: 'pending-note' }),
      approval({ id: 'executed-note', status: 'executed' }),
      approval({ id: 'pending-create', target_type: 'workspace', operation: 'create_note' }),
    ]);

    expect(result.map((value) => value.id)).toEqual(['pending-note']);
  });
});

it('groups create proposals separately and prunes stale selections', () => {
  const values = [
    approval({ id: 'update', target_id: 'note-1' }),
    approval({ id: 'create', operation: 'create_note', target_type: 'workspace', target_id: 'workspace-1' }),
  ];
  expect(groupProposalApprovals(values).map((group) => group.map((item) => item.id))).toEqual([
    ['update'], ['create'],
  ]);
  expect(pruneSelection({ 'note:note-1': ['update', 'gone'] }, values)).toEqual({
    'note:note-1': ['update'],
  });
});

it('keeps every pending supported operation reviewable in its own safe group', () => {
  const values = [
    approval({ id: 'update', operation: 'update_note', target_id: 'note-1' }),
    approval({ id: 'trash', operation: 'trash_note', target_id: 'note-2' }),
    approval({ id: 'topic', operation: 'create_topic', target_type: 'workspace', target_id: 'workspace-1' }),
  ];
  expect(groupProposalApprovals(values).map((group) => group.map((item) => item.id))).toEqual([
    ['update'], ['trash'], ['topic'],
  ]);
});
