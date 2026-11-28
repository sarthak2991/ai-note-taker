import type { Approval } from '../api/client';

/** Return pending proposals that change an existing note. */
export function pendingNoteApprovals(approvals: Approval[]): Approval[] {
  return approvals.filter((approval) => (
    approval.status === 'pending' && approval.target_type === 'note'
  ));
}

export function pendingProposalApprovals(approvals: Approval[]): Approval[] {
  // Every operation accepted by the approval service needs a safe review path.
  // Update proposals share a note group; every other operation is an isolated group.
  return approvals.filter((approval) => approval.status === 'pending');
}

export function proposalGroupKey(approval: Approval): string {
  return approval.operation === 'update_note'
    ? `note:${approval.target_id}`
    : `${approval.operation}:${approval.id}`;
}

export function groupProposalApprovals(approvals: Approval[]): Approval[][] {
  return Object.values(pendingProposalApprovals(approvals).reduce<Record<string, Approval[]>>(
    (groups, approval) => ({
      ...groups,
      [proposalGroupKey(approval)]: [...(groups[proposalGroupKey(approval)] ?? []), approval],
    }),
    {},
  ));
}

export function pruneSelection(selection: Record<string, string[]>, approvals: Approval[]): Record<string, string[]> {
  const pending = new Set(pendingProposalApprovals(approvals).map((approval) => approval.id));
  return Object.fromEntries(Object.entries(selection).map(([key, ids]) => [
    key,
    ids.filter((id) => pending.has(id)),
  ]));
}

export function groupApprovalsByNote(approvals: Approval[]): Approval[][] {
  return Object.values(pendingNoteApprovals(approvals).reduce<Record<string, Approval[]>>(
    (groups, approval) => ({
      ...groups,
      [approval.target_id]: [...(groups[approval.target_id] ?? []), approval],
    }),
    {},
  ));
}

export async function runWithConcurrency<T>(
  values: T[],
  limit: number,
  work: (value: T) => Promise<void>,
): Promise<void> {
  let next = 0;
  const worker = async () => {
    while (next < values.length) {
      const value = values[next++];
      await work(value);
    }
  };
  await Promise.all(Array.from({ length: Math.min(limit, values.length) }, worker));
}
