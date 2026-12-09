"""Closed-loop simulation of an auto-close policy with audits and label delays."""

from .audit import AuditDesign, neyman_allocation
from .capacity import CapacityTracker
from .delays import DelayModel
from .methods import METHODS, MethodSpec, get_method
from .runner import SimSettings, simulate
from .stream import add_common_random_numbers, org_bootstrap, validate_stream, volume_groups

__all__ = [
    "METHODS",
    "AuditDesign",
    "CapacityTracker",
    "DelayModel",
    "MethodSpec",
    "SimSettings",
    "add_common_random_numbers",
    "get_method",
    "neyman_allocation",
    "org_bootstrap",
    "simulate",
    "validate_stream",
    "volume_groups",
]
