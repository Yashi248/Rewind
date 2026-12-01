"""Rewind: post-incident forensics for AI agents.

Given a recorded agent session that ended in a harmful action, Rewind replays
the session with inputs removed, names the input(s) that caused the action
with a controlled false-accusation rate, follows the cause back across
sessions, measures the blast radius and drafts a containment plan.
"""

from .trace import Action, HarmSpec, Input, Trace
from .attribution import RewindConfig, investigate

__all__ = ["Action", "HarmSpec", "Input", "Trace", "RewindConfig", "investigate"]
__version__ = "0.1.0"
