"""Hybrid Pro + MCCFR GTO Poker Bot AI package."""

from .coach import analyze_completed_hand, get_live_coach_advice
from .hybrid_bot import BotDecision, decide_action
from .mccfr import BlueprintLookup, MCCFRTrainer
from .opponent_model import OpponentModel
from .profiles import BOT_PROFILES, SIX_MAX_PRESETS, get_profile

__all__ = [
    "BotDecision",
    "decide_action",
    "BlueprintLookup",
    "MCCFRTrainer",
    "OpponentModel",
    "BOT_PROFILES",
    "SIX_MAX_PRESETS",
    "get_profile",
    "get_live_coach_advice",
    "analyze_completed_hand",
]
