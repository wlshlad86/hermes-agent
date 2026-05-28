"""Experimental autonomy subsystem for Hermes Agent.

This package contains additive scaffolding for bounded autonomy experiments:
typed task graphs, evidence capture, and a controller loop. It is intentionally
small at first so benchmark-driven development can grow it safely.
"""

from agent.autonomy.controller import AutonomyController, AutonomyRunResult
from agent.autonomy.evidence import EvidenceRecord, EvidenceStore
from agent.autonomy.task_graph import NodeStatus, TaskGraph, TaskNode

__all__ = [
    "AutonomyController",
    "AutonomyRunResult",
    "EvidenceRecord",
    "EvidenceStore",
    "NodeStatus",
    "TaskGraph",
    "TaskNode",
]
