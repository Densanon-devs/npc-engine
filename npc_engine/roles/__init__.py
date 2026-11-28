"""Roles first, model where necessary: answer what an NPC's role, profile and the story grammar
already settle, and hand the rest to the model. See docs/ROLES_FIRST.md."""
from npc_engine.roles.responder import Deferral, NPCState, Reply, RoleResponder

__all__ = ["RoleResponder", "NPCState", "Reply", "Deferral"]
