"""Sia-inspired joint placement for TORCH's fixed-size simulated jobs."""

from __future__ import annotations

import math
from collections.abc import Sequence

from torchsched.placement.first_fit import FirstFit
from torchsched.types.models import Assignment, Job, Status


class SiaPlacement:
    """Optimize normalized inverse-runtime utility over the current view.

    This policy only places waiting jobs. It does not resize or preempt
    running jobs, and does not model training goodput or batch size.
    """

    name = "sia"
    node_limit = 10_000

    def plan(
        self, pending: Sequence[Job], candidates: Sequence[Status], now: float
    ) -> list[Assignment]:
        # Lazy imports keep the other policies usable without loading the solver.
        import numpy as np
        from scipy.optimize import Bounds, LinearConstraint, milp
        from scipy.sparse import coo_array

        options: list[tuple[int, int, int]] = []
        scores: list[float] = []
        group_rows: dict[tuple[int, int], int] = {}
        for candidate_index, status in enumerate(candidates):
            for group_index in range(len(status.spec.gpus)):
                group_rows[candidate_index, group_index] = len(group_rows)
        for job_index, job in enumerate(pending):
            reference = max(job.runtime_by_gpu.values())
            for candidate_index, status in enumerate(candidates):
                for group_index in status.fitting_groups(job):
                    group = status.spec.gpus[group_index]
                    utility = job.gpu_count * (reference / job.runtime_by_gpu[group.gpu_type])
                    if not math.isfinite(utility) or utility <= 0:
                        return FirstFit(backfill=True).plan(pending, candidates, now)
                    options.append((job_index, candidate_index, group_index))
                    scores.append(2.0 - 1.0 / math.sqrt(utility))
        if not options:
            return []

        rows, columns, values = [], [], []
        for column, (job_index, candidate_index, group_index) in enumerate(options):
            rows.extend(
                (job_index, len(pending) + group_rows[candidate_index, group_index])
            )
            columns.extend((column, column))
            values.extend((1.0, float(pending[job_index].gpu_count)))
        capacities = [1.0] * len(pending)
        capacities.extend(
            float(status.free_gpus[group_index])
            for status in candidates
            for group_index in range(len(status.spec.gpus))
        )
        matrix = coo_array(
            (
                np.asarray(values),
                (np.asarray(rows, dtype=np.int32), np.asarray(columns, dtype=np.int32)),
            ),
            shape=(len(capacities), len(options)),
        ).tocsc()
        try:
            result = milp(
                c=-np.asarray(scores),
                integrality=np.ones(len(options), dtype=np.int32),
                bounds=Bounds(0, 1),
                constraints=LinearConstraint(matrix, 0, np.asarray(capacities)),
                options={"node_limit": self.node_limit},
            )
            if result.status not in (0, 1) or result.x is None:
                raise ValueError("solver returned no feasible solution")
            solution = np.asarray(result.x)
            if (
                solution.shape != (len(options),)
                or not np.all(np.isfinite(solution))
                or np.any(solution < -1e-6)
                or np.any(solution > 1 + 1e-6)
                or np.any(np.abs(solution - np.rint(solution)) > 1e-6)
            ):
                raise ValueError("solver returned nonbinary values")
            selected = np.rint(solution).astype(int)
            if np.any(matrix @ selected > np.asarray(capacities) + 1e-6):
                raise ValueError("solver returned an infeasible assignment")
        except (ValueError, RuntimeError):
            return FirstFit(backfill=True).plan(pending, candidates, now)

        return [
            Assignment(pending[j].job_id, candidates[c].node_id, g)
            for chosen, (j, c, g) in zip(selected, options)
            if chosen
        ]
