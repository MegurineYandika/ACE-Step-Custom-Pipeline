"""CPU-Only Tag-Safe Japanese Auto-Hiragana Pre-Processor (0 MB VRAM).

Converts Kanji and Katakana lyrics into clean Hiragana readings with phrase spacing
using `fugashi` + `unidic-lite` (contextual MeCab morphological analysis), with automatic
`pykakasi` fallback. Structural tags (`[intro]`, `[verse]`, `[chorus]`, `[bridge]`,
`[outro]`, `[inst]`, `[Instrumental]`, etc.), English words, and punctuation are strictly
preserved, and the tagger is released immediately after conversion to keep RAM minimal.
"""

from __future__ import annotations

import gc
import logging
import re
from typing import List

logger = logging.getLogger("acestep.jp_phonetics")

# Matches structural section markers like [verse], [chorus], [Pre-Chorus], [guitar solo]
_TAG_SPLIT_RE = re.compile(r"(\[[^\[\]\r\n]+\])")
# Characters that denote Japanese script (Hiragana, Katakana, CJK Unified Ideographs, iteration mark)
_JP_CHAR_RE = re.compile(r"[\u3040-\u30ff\u3400-\u4dbf\u4e00-\u9fff\u3005]")
_KANJI_OR_KATA_RE = re.compile(r"[\u30a1-\u30f6\u3400-\u4dbf\u4e00-\u9fff\u3005]")
# Punctuation that should NOT have a space inserted before it
_NO_SPACE_BEFORE_RE = re.compile(r"^[\s、。，．！？!?,.;:：；」』】）)\"'\-〜～ー…・]+$")
_OPENING_PUNCT_RE = re.compile(r"^[「『【（(\"'\[♪]+$")


def has_japanese_text(text: str) -> bool:
    """Return True if `text` contains Japanese Hiragana, Katakana, or Kanji characters."""
    return bool(text and _JP_CHAR_RE.search(text))


def katakana_to_hiragana(text: str) -> str:
    """Shift Katakana code points (`0x30A1–0x30F6`, ァ–ヶ) to Hiragana (`-0x60`)."""
    out_chars: List[str] = []
    for ch in text:
        code = ord(ch)
        if 0x30A1 <= code <= 0x30F6:
            out_chars.append(chr(code - 0x60))
        else:
            out_chars.append(ch)
    return "".join(out_chars)


def _join_phrase_tokens(tokens: List[str]) -> str:
    """Join converted tokens with clean phrase spaces while keeping punctuation tight."""
    result_parts: List[str] = []
    for tok in tokens:
        if not tok:
            continue
        if not result_parts:
            result_parts.append(tok)
            continue
        prev = result_parts[-1]
        if _NO_SPACE_BEFORE_RE.match(tok) or _OPENING_PUNCT_RE.match(prev):
            result_parts.append(tok)
        else:
            result_parts.append(" " + tok)
    return "".join(result_parts)


def _convert_segment_fugashi(segment: str, tagger) -> str:
    """Convert a non-tag Japanese text segment via `fugashi` (`unidic-lite`)."""
    tokens: List[str] = []
    for word in tagger(segment):
        surface = word.surface
        if not surface or not surface.strip():
            continue

        # Keep pure punctuation / ASCII / English words untouched
        if not _JP_CHAR_RE.search(surface):
            tokens.append(surface)
            continue

        # Extract contextual kana reading from UniDic feature (`kana`, falling back to `pron`)
        reading = None
        feat = getattr(word, "feature", None)
        if feat is not None:
            kana = getattr(feat, "kana", None)
            pron = getattr(feat, "pron", None)
            if isinstance(kana, str) and kana and kana != "*":
                reading = kana
            elif isinstance(pron, str) and pron and pron != "*":
                reading = pron

        if reading:
            hira = katakana_to_hiragana(reading)
        elif _KANJI_OR_KATA_RE.search(surface):
            hira = katakana_to_hiragana(surface)
        else:
            hira = surface
        tokens.append(hira)

    return _join_phrase_tokens(tokens)


def _convert_segment_pykakasi(segment: str, kks) -> str:
    """Fallback conversion for a non-tag text segment via `pykakasi`."""
    tokens: List[str] = []
    for item in kks.convert(segment):
        orig = str(item.get("orig", ""))
        if not orig or not orig.strip():
            continue
        if not _JP_CHAR_RE.search(orig):
            tokens.append(orig.strip())
            continue
        hira = str(item.get("hira", "")) or katakana_to_hiragana(orig)
        hira = katakana_to_hiragana(hira.strip())
        if hira:
            tokens.append(hira)
    return _join_phrase_tokens(tokens)


def _convert_line(line: str, tagger=None, kks=None) -> str:
    """Convert a single lyric line while preserving `[section]` tags and leading/trailing spaces."""
    if not line or not line.strip():
        return line
    if not _JP_CHAR_RE.search(line):
        return line

    parts = _TAG_SPLIT_RE.split(line)
    out_parts: List[str] = []
    for part in parts:
        if not part:
            continue
        if _TAG_SPLIT_RE.fullmatch(part):
            # Preserve structural markers like [verse], [chorus], [bridge], [intro], [outro], [inst]
            out_parts.append(part)
            continue
        if not _JP_CHAR_RE.search(part):
            out_parts.append(part)
            continue

        lead_ws = part[: len(part) - len(part.lstrip(" \t"))]
        trail_ws = part[len(part.rstrip(" \t")) :]
        core = part.strip(" \t")
        if not core:
            out_parts.append(part)
            continue

        converted: str
        if tagger is not None:
            converted = _convert_segment_fugashi(core, tagger)
            # If any Kanji survived fugashi (rare OOV), refine with pykakasi fallback when available
            if kks is not None and re.search(r"[\u3400-\u4dbf\u4e00-\u9fff]", converted):
                converted = _convert_segment_pykakasi(converted, kks)
        elif kks is not None:
            converted = _convert_segment_pykakasi(core, kks)
        else:
            converted = katakana_to_hiragana(core)

        out_parts.append(f"{lead_ws}{converted}{trail_ws}")

    return "".join(out_parts)


def to_hiragana_lyrics(lyrics: str) -> str:
    """Convert Japanese lyrics to contextual Hiragana with clean phrase spacing (0 MB VRAM).

    Instantiates `fugashi.Tagger()` (`unidic-lite`) ephemerally (falling back to `pykakasi`),
    converts all Japanese lines while preserving `[section]` markers and punctuation, and
    immediately unloads/releases the tagger so RAM stays minimal.
    """
    if not lyrics or not lyrics.strip() or not _JP_CHAR_RE.search(lyrics):
        return lyrics

    tagger = None
    kks = None
    backend = "none"
    try:
        try:
            import fugashi

            tagger = fugashi.Tagger()
            backend = "fugashi+unidic-lite"
        except Exception as exc:
            logger.warning("fugashi/unidic-lite unavailable (%s); trying pykakasi fallback.", exc)

        try:
            import pykakasi

            kks = pykakasi.kakasi()
            if tagger is None:
                backend = "pykakasi"
        except Exception as exc:
            if tagger is None:
                logger.warning("pykakasi unavailable (%s); falling back to basic Katakana->Hiragana shift.", exc)
                backend = "unicode-shift"

        lines = lyrics.splitlines()
        converted_lines = [_convert_line(line, tagger=tagger, kks=kks) for line in lines]
        result = "\n".join(converted_lines)
        if lyrics.endswith("\n") and not result.endswith("\n"):
            result += "\n"

        logger.info(
            "Japanese Auto-Hiragana applied (backend=%s, 0 MB VRAM) | %d lines processed.",
            backend,
            len(lines),
        )
        return result
    finally:
        # Release MeCab / UniDic / pykakasi dictionary memory immediately after conversion
        tagger = None
        kks = None
        gc.collect()
