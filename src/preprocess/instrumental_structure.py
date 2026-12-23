"""CPU-only Suno-inspired Auto-Adapt Song Structure Blueprint for Instrumental Mode (0 MB VRAM).

Derives dynamic section progressions (`[Intro]`, `[Verse]`, `[Pre-Chorus]`, `[Chorus]`,
`[Breakdown]`, `[Bridge]`, `[Build-Up]`, `[Final Chorus]`, `[Outro]`) from genre cues in
`prompt_tags` and target `duration_seconds`, calibrated against Suno AI v4.5-all reference
arrangements across Pop Punk / Rock, Neo-Soul / Lo-Fi Groove, Acoustic Post-Rock, and
Symphonic Ballad archetypes.

Always anchors with `[Instrumental]` and emits bracketed structural markers only (zero vocal
lyric words) so ACE-Step 1.5's 5Hz LM and DiT plan cohesive musical arcs without hallucinating
singing.
"""

from __future__ import annotations

import re
from dataclasses import dataclass
from typing import List, Tuple

CANONICAL_INSTRUMENTAL_TAG = "[Instrumental]"

_SECTION_TAG_RE = re.compile(r"\[[^\]]+\]")

# Ordered priority matching (more specific compound genres before broad "rock")
_POST_ROCK_PROGRESSIVE_KEYWORDS: Tuple[str, ...] = (
    "post-rock",
    "post rock",
    "fingerpicking",
    "acoustic",
    "shoegaze",
    "ambient",
    "progressive",
    "trance",
    "acid trance",
    "drum and bass",
    "d&b",
    "dnb",
    "liquid dnb",
    "synthwave",
    "electronic",
    "edm",
    "house",
    "techno",
    "idm",
)

_SYMPHONIC_BALLAD_KEYWORDS: Tuple[str, ...] = (
    "symphonic",
    "orchestral",
    "cinematic",
    "ballad",
    "soundtrack",
    "film score",
    "score",
    "violin",
    "cello",
    "solo piano",
    "piano",
    "classical",
    "epic",
)

_NEO_SOUL_GROOVE_KEYWORDS: Tuple[str, ...] = (
    "neo-soul",
    "neo soul",
    "lo-fi",
    "lofi",
    "r&b",
    "rnb",
    "chill",
    "funk",
    "jazz",
    "fusion",
    "groove",
    "soul",
    "hip-hop",
    "hip hop",
    "hiphop",
    "boom bap",
    "bossa",
)

_PUNK_POP_ROCK_KEYWORDS: Tuple[str, ...] = (
    "pop punk",
    "pop-punk",
    "punk rock",
    "skate punk",
    "punk",
    "pop rock",
    "pop-rock",
    "emo",
    "alt rock",
    "alternative rock",
    "hard rock",
    "j-rock",
    "jrock",
    "garage rock",
    "indie rock",
    "metal",
    "djent",
    "rock",
)


@dataclass(frozen=True)
class InstrumentalStructurePlan:
    """Resolved CPU-only structural blueprint for Instrumental Mode."""

    archetype: str
    sections: Tuple[str, ...]
    formatted_lyrics: str
    source: str  # "auto_adapt" | "user_tags"


def _extract_user_section_tags(user_lyrics: str) -> List[str]:
    """Extract explicit bracketed `[Section]` markers if the user supplied them manually."""
    if not user_lyrics or not user_lyrics.strip():
        return []
    found = [m.group(0).strip() for m in _SECTION_TAG_RE.finditer(user_lyrics)]
    # Ignore if the user only wrote `[Instrumental]` (let auto-adapt generate full arc)
    non_canonical = [t for t in found if t.lower() != CANONICAL_INSTRUMENTAL_TAG.lower()]
    return non_canonical


def _detect_archetype(prompt_tags: str, duration_seconds: float) -> str:
    low = (prompt_tags or "").lower()
    if any(kw in low for kw in _SYMPHONIC_BALLAD_KEYWORDS) and not (
        "punk" in low or "metal" in low or "djent" in low
    ):
        return "symphonic_ballad"
    if any(kw in low for kw in _POST_ROCK_PROGRESSIVE_KEYWORDS) and not (
        "pop punk" in low or "pop-punk" in low or "punk rock" in low
    ):
        return "post_rock_progressive"
    if any(kw in low for kw in _PUNK_POP_ROCK_KEYWORDS):
        return "punk_pop_rock"
    if any(kw in low for kw in _NEO_SOUL_GROOVE_KEYWORDS):
        return "neo_soul_groove"
    # Duration-based fallback when no genre keyword matched
    if duration_seconds <= 95.0:
        return "neo_soul_groove"
    if duration_seconds >= 210.0:
        return "symphonic_ballad"
    return "general_balanced"


def _select_sections(archetype: str, duration_seconds: float) -> List[str]:
    dur = max(10.0, float(duration_seconds))

    if archetype == "punk_pop_rock":
        if dur <= 95.0:
            return [
                "[Intro]",
                "[Opening Riff]",
                "[Verse]",
                "[Pre-Chorus]",
                "[Chorus]",
                "[Outro]",
            ]
        if dur <= 145.0:
            return [
                "[Intro]",
                "[Opening Riff]",
                "[Verse 1]",
                "[Pre-Chorus]",
                "[Chorus 1]",
                "[Verse 2]",
                "[Chorus 2]",
                "[Bridge]",
                "[Final Chorus]",
                "[Outro]",
            ]
        if dur <= 215.0:
            # Calibrated directly to Suno v4.5-all Pop Punk / Punk Rock (~2:40-3:00) reference
            return [
                "[Intro]",
                "[Opening Riff]",
                "[Verse 1]",
                "[Pre-Chorus 1]",
                "[Chorus 1]",
                "[Post-Chorus]",
                "[Verse 2]",
                "[Pre-Chorus 2]",
                "[Chorus 2]",
                "[Bridge]",
                "[Build-Up]",
                "[Final Chorus]",
                "[Outro]",
            ]
        return [
            "[Intro]",
            "[Opening Riff]",
            "[Verse 1]",
            "[Pre-Chorus 1]",
            "[Chorus 1]",
            "[Post-Chorus]",
            "[Verse 2]",
            "[Pre-Chorus 2]",
            "[Chorus 2]",
            "[Bridge]",
            "[Guitar Solo]",
            "[Build-Up]",
            "[Final Chorus]",
            "[Outro]",
        ]

    if archetype == "neo_soul_groove":
        if dur <= 105.0:
            # Calibrated to Suno v4.5-all Neo-Soul / Lo-Fi Groove (~1:18) reference
            return [
                "[Intro]",
                "[Main Groove]",
                "[Verse]",
                "[Pre-Chorus]",
                "[Chorus]",
                "[Outro]",
            ]
        if dur <= 190.0:
            return [
                "[Intro]",
                "[Main Groove]",
                "[Verse 1]",
                "[Pre-Chorus]",
                "[Chorus 1]",
                "[Breakdown]",
                "[Verse 2]",
                "[Chorus 2]",
                "[Outro]",
            ]
        return [
            "[Intro]",
            "[Main Groove]",
            "[Verse 1]",
            "[Pre-Chorus]",
            "[Chorus 1]",
            "[Breakdown]",
            "[Solo]",
            "[Verse 2]",
            "[Chorus 2]",
            "[Final Chorus]",
            "[Outro]",
        ]

    if archetype == "post_rock_progressive":
        if dur <= 105.0:
            return [
                "[Intro]",
                "[Verse]",
                "[Build-Up]",
                "[Chorus]",
                "[Outro]",
            ]
        if dur <= 200.0:
            # Calibrated to Suno v4.5-all Acoustic Fingerpicking Post-Rock (~2:54) reference
            return [
                "[Intro]",
                "[Verse]",
                "[Pre-Chorus]",
                "[Chorus]",
                "[Bridge]",
                "[Outro]",
            ]
        return [
            "[Intro]",
            "[Verse 1]",
            "[Pre-Chorus]",
            "[Chorus 1]",
            "[Breakdown]",
            "[Build-Up]",
            "[Chorus 2]",
            "[Bridge]",
            "[Final Chorus]",
            "[Outro]",
        ]

    if archetype == "symphonic_ballad":
        if dur <= 110.0:
            return [
                "[Intro]",
                "[Theme]",
                "[Build-Up]",
                "[Chorus]",
                "[Outro]",
            ]
        if dur <= 200.0:
            return [
                "[Intro]",
                "[Theme]",
                "[Verse]",
                "[Pre-Chorus]",
                "[Chorus]",
                "[Breakdown]",
                "[Build-Up]",
                "[Final Chorus]",
                "[Outro]",
            ]
        # Calibrated to Suno v4.5-all Symphonic Piano/Violin Ballad (~4:21) reference
        return [
            "[Intro]",
            "[Theme]",
            "[Verse 1]",
            "[Pre-Chorus]",
            "[Chorus 1]",
            "[Breakdown]",
            "[Verse 2]",
            "[Chorus 2]",
            "[Bridge]",
            "[Build-Up]",
            "[Final Chorus]",
            "[Outro]",
        ]

    # General balanced fallback
    if dur <= 95.0:
        return ["[Intro]", "[Verse]", "[Pre-Chorus]", "[Chorus]", "[Outro]"]
    if dur <= 165.0:
        return [
            "[Intro]",
            "[Verse 1]",
            "[Pre-Chorus]",
            "[Chorus 1]",
            "[Verse 2]",
            "[Chorus 2]",
            "[Outro]",
        ]
    return [
        "[Intro]",
        "[Verse 1]",
        "[Pre-Chorus]",
        "[Chorus 1]",
        "[Breakdown]",
        "[Verse 2]",
        "[Bridge]",
        "[Build-Up]",
        "[Final Chorus]",
        "[Outro]",
    ]


def build_instrumental_structure(
    prompt_tags: str,
    duration_seconds: float,
    user_lyrics: str = "",
) -> InstrumentalStructurePlan:
    """Build a Suno-inspired instrumental structure blueprint (0 MB VRAM).

    If `user_lyrics` already contains explicit bracketed section tags (e.g. `[Intro]`, `[Verse]`),
    those tags are preserved (stripped of any non-bracketed vocal text) and prefixed with
    `[Instrumental]`. Otherwise, an archetype and duration-scaled arc are selected automatically.
    """
    user_tags = _extract_user_section_tags(user_lyrics)
    if user_tags:
        lines = [CANONICAL_INSTRUMENTAL_TAG] + user_tags
        return InstrumentalStructurePlan(
            archetype="user_custom",
            sections=tuple(user_tags),
            formatted_lyrics="\n".join(lines),
            source="user_tags",
        )

    archetype = _detect_archetype(prompt_tags, duration_seconds)
    sections = _select_sections(archetype, duration_seconds)
    lines = [CANONICAL_INSTRUMENTAL_TAG] + sections
    return InstrumentalStructurePlan(
        archetype=archetype,
        sections=tuple(sections),
        formatted_lyrics="\n".join(lines),
        source="auto_adapt",
    )
