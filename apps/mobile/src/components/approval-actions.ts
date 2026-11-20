import type { Approval } from '../api/client';

/** Return pending proposals that change an existing note. */
export function pendingNoteApprovals(approvals: Approval[]): Approval[] {
  return approvals.filter((approval) => (
    approval.status === 'pending' && approval.target_type === 'note'
  ));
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
