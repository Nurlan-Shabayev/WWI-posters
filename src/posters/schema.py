"""What Gemini must return for each poster. Pydantic checks every answer."""

from __future__ import annotations

from enum import Enum
from typing import Literal

from pydantic import BaseModel, Field


class PosterType(str, Enum):
    recruitment = "recruitment"
    war_bonds = "war_bonds"
    food_conservation = "food_conservation"
    relief_charity = "relief_charity"
    war_work = "war_work"
    enemy_image = "enemy_image"
    public_notice = "public_notice"
    other = "other"


POSTER_TYPE_HELP = {
    "recruitment": "join the army, navy, marines or another service",
    "war_bonds": "buy war bonds, loans, savings stamps",
    "food_conservation": "save food, grow food, ration, waste nothing",
    "relief_charity": "give to the Red Cross, war relief, refugees, orphans, the YMCA",
    "war_work": "work in factories, shipyards, farms, women's war work, fuel saving",
    "enemy_image": "shows the enemy as a threat or a beast, atrocities",
    "public_notice": "official announcements, decrees, regulations, exhibitions, events",
    "other": "anything else",
}


class PosterRecord(BaseModel):
    title: str = Field(description="Main headline or slogan as printed, in the original language")
    transcription: str = Field(description="All readable text on the poster, original language, one line per line")
    language: str = Field(description="ISO 639-1 code of the main text, for example en, fr, de, it, ru")
    english_translation: str = Field(description="The transcription in English. Same text if already English")
    summary: str = Field(description="One or two plain English sentences: what the poster asks or tells people")
    poster_type: PosterType
    topics: list[str] = Field(description="Up to five short English topic words", max_length=5)
    call_to_action: str | None = Field(None, description="What the reader is asked to do, in English, or null")
    issuer: str | None = Field(None, description="Organisation that issued the poster, or null")
    artist: str | None = Field(None, description="Artist name if signed or printed, or null")
    country: str | None = Field(None, description="Country the poster was made for, English name, or null")
    year: int | None = Field(None, description="Year printed on the poster or clearly implied, or null")
    year_evidence: Literal["printed", "inferred", "unknown"]
    people: list[str] = Field(default_factory=list, description="Real people named")
    places: list[str] = Field(default_factory=list, description="Places named")
    organizations: list[str] = Field(default_factory=list, description="Organisations named")
    numbers: list[str] = Field(default_factory=list, description="Amounts, prices and dates as printed")
    legibility: Literal["clear", "partly", "poor"]


class Persona(BaseModel):
    name: str
    age: int
    role: str = Field(description="Occupation or situation, one short phrase")
    country: str
    viewpoint: str = Field(description="How this person feels about the poster's message, one sentence")


class Personas(BaseModel):
    first: Persona
    second: Persona


class Claim(BaseModel):
    speaker: str
    claim: str = Field(description="One factual claim about the poster, quoted or close to the words used")
    verdict: Literal["supported", "not_in_poster", "contradicts"]
    note: str = Field(description="Short reason, pointing to the poster text where possible")


class FactCheck(BaseModel):
    claims: list[Claim]


class Answer(BaseModel):
    answer: str = Field(description="Plain English answer, citing posters like [2002722345]")
    cited_ids: list[str] = Field(description="IDs of the posters the answer relies on")
