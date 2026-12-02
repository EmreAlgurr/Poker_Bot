"""Bot personality profiles and 6-Max table presets."""

from __future__ import annotations

from dataclasses import dataclass
from typing import Any, Dict, List


@dataclass(frozen=True)
class BotProfile:
    key: str
    name_tr: str
    subtitle_tr: str
    description_tr: str
    color: str
    badge: str
    mccfr_weight: float
    vpip_shift: float
    aggression_mult: float
    bluff_freq: float
    call_station_bias: float
    exploit_strength: float

    def to_dict(self) -> Dict[str, Any]:
        return {
            "key": self.key,
            "name_tr": self.name_tr,
            "subtitle_tr": self.subtitle_tr,
            "description_tr": self.description_tr,
            "color": self.color,
            "badge": self.badge,
        }


BOT_PROFILES: Dict[str, BotProfile] = {
    "gto_pro": BotProfile(
        key="gto_pro",
        name_tr="GTO Pro",
        subtitle_tr="MCCFR + Hibrit",
        description_tr="Eğitilmiş MCCFR+ GTO blueprint'ini Monte Carlo range equity ve rakip adaptasyonu ile birleştirir.",
        color="emerald",
        badge="GTO+",
        mccfr_weight=0.58,
        vpip_shift=0.0,
        aggression_mult=1.05,
        bluff_freq=1.0,
        call_station_bias=0.0,
        exploit_strength=0.85,
    ),
    "tag": BotProfile(
        key="tag",
        name_tr="TAG Köpekbalığı",
        subtitle_tr="Sıkı & Agresif",
        description_tr="Seçici ellerle girer, güçlü ellerle agresif value alır, gereksiz blöf yapmaz.",
        color="sky",
        badge="TAG",
        mccfr_weight=0.30,
        vpip_shift=-0.09,
        aggression_mult=1.08,
        bluff_freq=0.68,
        call_station_bias=-0.04,
        exploit_strength=0.55,
    ),
    "lag": BotProfile(
        key="lag",
        name_tr="LAG Avcı",
        subtitle_tr="Geniş & Çok Agresif",
        description_tr="Geniş aralıklarla 3-bet ve yarı-blöf yapar, yüksek baskı ve overbet uygular.",
        color="rose",
        badge="LAG",
        mccfr_weight=0.22,
        vpip_shift=0.12,
        aggression_mult=1.35,
        bluff_freq=1.45,
        call_station_bias=0.02,
        exploit_strength=0.65,
    ),
    "calling_station": BotProfile(
        key="calling_station",
        name_tr="Calling Station",
        subtitle_tr="Pasif & İnatçı",
        description_tr="Çoğu eli ve çekilişi görür, nadir fold eder ama nadiren büyük blöf veya raise yapar.",
        color="amber",
        badge="CS",
        mccfr_weight=0.10,
        vpip_shift=0.16,
        aggression_mult=0.55,
        bluff_freq=0.30,
        call_station_bias=0.16,
        exploit_strength=0.15,
    ),
}

SIX_MAX_PRESETS: Dict[str, Dict[str, Any]] = {
    "mixed": {
        "key": "mixed",
        "name_tr": "Karma Masa",
        "description_tr": "2 GTO Pro, 1 TAG, 1 LAG ve 1 Calling Station ile gerçekçi masa dengesi.",
        "seats": [
            {"name": "Atlas (GTO)", "profile": "gto_pro"},
            {"name": "Kuzey (TAG)", "profile": "tag"},
            {"name": "Viper (LAG)", "profile": "lag"},
            {"name": "Kaya (CS)", "profile": "calling_station"},
            {"name": "Orion (GTO)", "profile": "gto_pro"},
        ],
    },
    "all_gto": {
        "key": "all_gto",
        "name_tr": "Full GTO Pro",
        "description_tr": "5 adet MCCFR + Hibrit GTO Pro botuna karşı en zorlu masa.",
        "seats": [
            {"name": "GTO Alpha", "profile": "gto_pro"},
            {"name": "GTO Beta", "profile": "gto_pro"},
            {"name": "GTO Gamma", "profile": "gto_pro"},
            {"name": "GTO Delta", "profile": "gto_pro"},
            {"name": "GTO Omega", "profile": "gto_pro"},
        ],
    },
    "action_table": {
        "key": "action_table",
        "name_tr": "Aksiyon Masası",
        "description_tr": "Bol 3-bet, büyük potlar ve agresif LAG/Station karışımı.",
        "seats": [
            {"name": "Blaze (LAG)", "profile": "lag"},
            {"name": "Midas (CS)", "profile": "calling_station"},
            {"name": "Rex (LAG)", "profile": "lag"},
            {"name": "Vega (GTO)", "profile": "gto_pro"},
            {"name": "Luna (TAG)", "profile": "tag"},
        ],
    },
}


def get_profile(key: str) -> BotProfile:
    return BOT_PROFILES.get(key, BOT_PROFILES["gto_pro"])
