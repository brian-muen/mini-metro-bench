"""Agent-play record schema identifiers and which fields each schema carries."""

from __future__ import annotations

PLAYTHROUGH_RECORD_SCHEMA_V1 = "mini-metro-agent-play-v1"
PLAYTHROUGH_RECORD_SCHEMA_V2 = "mini-metro-agent-play-v2"
PLAYTHROUGH_RECORD_SCHEMA_V3 = "mini-metro-agent-play-v3"
PLAYTHROUGH_RECORD_SCHEMA_V4 = "mini-metro-agent-play-v4"
PLAYTHROUGH_RECORD_SCHEMA_V5 = "mini-metro-agent-play-v5"
# v6 records the game-over rule; v1-v5 records were all played under the legacy
# overdue-passenger rule and replay under it.
PLAYTHROUGH_RECORD_SCHEMA_V6 = "mini-metro-agent-play-v6"
# v7 records the map definition, whose version fixes the station-shape draws.
PLAYTHROUGH_RECORD_SCHEMA_V7 = "mini-metro-agent-play-v7"
# v8 also records the line geometry; v1-v7 records were all played on straight
# lines and replay on them.
PLAYTHROUGH_RECORD_SCHEMA_V8 = "mini-metro-agent-play-v8"
# v9 is the lossless expert record (``expert_record.ExpertRecord``): a rules preset, the
# seed and every ``env.step`` call, weekly-offer games included. It is deliberately NOT
# in the sets below: those describe the v1-v8 ``PlaythroughRecord`` layout and keep
# refusing weekly-offer games; ``run_agent_playthrough`` still writes v8.
PLAYTHROUGH_RECORD_SCHEMA_V9 = "mini-metro-agent-play-v9"
LEGACY_PLAYTHROUGH_RECORD_SCHEMA = PLAYTHROUGH_RECORD_SCHEMA_V1
PLAYTHROUGH_RECORD_SCHEMA = PLAYTHROUGH_RECORD_SCHEMA_V8
_SUPPORTED_RECORD_SCHEMAS = {
    PLAYTHROUGH_RECORD_SCHEMA_V1,
    PLAYTHROUGH_RECORD_SCHEMA_V2,
    PLAYTHROUGH_RECORD_SCHEMA_V3,
    PLAYTHROUGH_RECORD_SCHEMA_V4,
    PLAYTHROUGH_RECORD_SCHEMA_V5,
    PLAYTHROUGH_RECORD_SCHEMA_V6,
    PLAYTHROUGH_RECORD_SCHEMA_V7,
    PLAYTHROUGH_RECORD_SCHEMA_V8,
}
_FLEET_RECORD_SCHEMAS = {
    PLAYTHROUGH_RECORD_SCHEMA_V4,
    PLAYTHROUGH_RECORD_SCHEMA_V5,
    PLAYTHROUGH_RECORD_SCHEMA_V6,
    PLAYTHROUGH_RECORD_SCHEMA_V7,
    PLAYTHROUGH_RECORD_SCHEMA_V8,
}
_CARRIAGE_RECORD_SCHEMAS = {
    PLAYTHROUGH_RECORD_SCHEMA_V5,
    PLAYTHROUGH_RECORD_SCHEMA_V6,
    PLAYTHROUGH_RECORD_SCHEMA_V7,
    PLAYTHROUGH_RECORD_SCHEMA_V8,
}
_GAME_OVER_RULE_RECORD_SCHEMAS = {
    PLAYTHROUGH_RECORD_SCHEMA_V6,
    PLAYTHROUGH_RECORD_SCHEMA_V7,
    PLAYTHROUGH_RECORD_SCHEMA_V8,
}
_MAP_RECORD_SCHEMAS = {
    PLAYTHROUGH_RECORD_SCHEMA_V7,
    PLAYTHROUGH_RECORD_SCHEMA_V8,
}
_LINE_GEOMETRY_RECORD_SCHEMAS = {PLAYTHROUGH_RECORD_SCHEMA_V8}
