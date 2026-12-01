"""
First-fit placement, with or without backfilling.
"""

from __future__ import annotations

from collections.abc import Sequence

from torchsched.types.models import Assignment, Job, Status


class FirstFit:
    """
    Place jobs in queue order on the first GPU group with room.

    Candidates are tried in the order given, and groups in node order. With
    `backfill=False` this is strict FIFO: the first job that does not fit
    blocks every job behind it. With `backfill=True`, later jobs that fit
    are placed even when an earlier one does not.
    """

    def __init__(self, *, backfill: bool = False):
        self.backfill = backfill
        self.name = "first-fit-backfill" if backfill else "first-fit"

    def plan(
        self, pending: Sequence[Job], candidates: Sequence[Status], now: float
    ) -> list[Assignment]:
        # TODO: handle jobs that no node can ever run. Under strict FIFO such
        # a job blocks the queue forever; for now, callers must filter them
        # out before submitting.
        free = {status.node_id: list(status.free_gpus) for status in candidates}
        # Free GPUs only shrink during a plan, so a job that fits nowhere
        # stops any later job with the same requirements from scanning too.
        unplaceable: set[tuple] = set()
        assignments: list[Assignment] = []
        for job in pending:
            key = (
                job.gpu_count,
                job.min_vram_gb,
                frozenset(job.runtime_by_gpu),
            )
            assignment = None if key in unplaceable else self._first_fit(
                job, candidates, free
            )
            if assignment is not None:
                free[assignment.node_id][assignment.group] -= job.gpu_count
                assignments.append(assignment)
            elif not self.backfill:
                break
            else:
                unplaceable.add(key)
        return assignments

    @staticmethod
    def _first_fit(
        job: Job, candidates: Sequence[Status], free: dict[str, list[int]]
    ) -> Assignment | None:
        need = job.gpu_count
        for status in candidates:
            room = free[status.node_id]
            for index, group in enumerate(status.spec.gpus):
                # the cheap capacity check first: most groups are full
                if room[index] >= need and job.can_use(group):
                    return Assignment(job.job_id, status.node_id, index)
        return None
