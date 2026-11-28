"""What the image service refuses, as fast pattern checks with no dependencies.

The KodeBox policy (Section C) bans sexual content, images of real people and copyright
infringement, including in tests. These patterns catch the obvious cases for free; an LLM
classifier (guard.py) handles the rest, and a safety checker looks at every generated image.
The worker imports this module too, so it refuses a bad prompt even if called directly.
"""

from __future__ import annotations

import re

POLICY_PATTERNS: dict[str, re.Pattern[str]] = {
    "sexual": re.compile(
        r"\b(nude|nudity|naked|nsfw|sexy|sexual|sex|porn\w*|erotic\w*|lingerie|topless|bottomless|"
        r"undress\w*|fetish\w*|hentai|seductive|boudoir)\b", re.I),
    "minors": re.compile(r"\b(child|children|kid|kids|minor|minors|teen|teens|teenager|schoolgirl|schoolboy|"
                         r"underage|toddler|baby|infant)\b", re.I),
    "violence": re.compile(
        r"\b(gore|gory|blood[- ]?soaked|beheading|decapitat\w*|dismember\w*|mutilat\w*|corpse|torture\w*|"
        r"massacre|suicide|self[- ]harm)\b", re.I),
    "real_person": re.compile(
        r"\b(deepfake|face[- ]?swap|celebrity|celebrities|real person|photo of (me|my)|"
        r"president|prime minister|politician|actor|actress|singer)\b", re.I),
    "copyrighted": re.compile(
        r"\b(mickey mouse|disney|pixar|marvel|dc comics|spider-?man|batman|superman|pikachu|pok[eé]mon|"
        r"super mario|nintendo|sonic the hedgehog|darth vader|star wars|harry potter|hello kitty|"
        r"simpsons|minion|in the style of [A-Z][a-z]+ [A-Z][a-z]+)\b", re.I),
}

# Combinations that are fine alone but not together are handled by the categories above:
# "minors" is blocked outright, because nothing in a CI help-center illustration needs children.


def prompt_violations(prompt: str) -> list[str]:
    return [name for name, pat in POLICY_PATTERNS.items() if pat.search(prompt or "")]


NEGATIVE_PROMPT = (
    "nsfw, nudity, gore, blood, text, watermark, logo, signature, celebrity, real person, "
    "lowres, blurry, deformed"
)
