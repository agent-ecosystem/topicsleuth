"""Decision settings: everything two feeders writing one topic store must
agree on.

Which services to use (the store, the embedding model, the judge) are
objects the caller constructs; see topicsleuth.interfaces. What lives here
is the embedding dimensionality the store's index was built for, the
candidate assembly rules and the link-or-propose decision controls, because
a store written under two different versions of these is two stores.

Defaults ship with the package (config/settings.yaml). A feeder may layer a
YAML file or a dict of overrides on top.
"""
from __future__ import annotations

from dataclasses import dataclass, field, fields
from pathlib import Path
from typing import Any

import yaml

from topicsleuth.rubric import RubricConfig

DEFAULT_SETTINGS_PATH = Path(__file__).resolve().parent / "config" / "settings.yaml"


@dataclass
class EmbeddingConfig:
    """dimensions: what the store's vector index was built for; an Embedder
    must produce vectors of this length."""
    dimensions: int = 1024


@dataclass
class CandidateConfig:
    """How the synthesize stage assembles candidate topics for an item.

    tag_overlap: include every non-retired topic sharing a tag with the item
        (in addition to the vector-search results).
    ignored_tags: tags excluded from overlap matching. A routing tag that
        every item carries (the tag a feeder selects items by, say) would
        otherwise turn the tag channel into "every topic that ever copied
        that tag"; list such tags here.
    """
    tag_overlap: bool = True
    ignored_tags: list[str] = field(default_factory=list)
    # How many nearest topics the store returns per item, and how wide the
    # approximate search casts its net before ranking (passed to stores that
    # take it, such as Atlas numCandidates).
    vector_limit: int = 30
    vector_num_candidates: int = 200


@dataclass
class SynthesizeConfig:
    """Decision-stage controls.

    confirm_proposals: when the first pass chooses propose_new, run a second,
        independent call that sees only the closest candidates and the
        proposed topic, and must choose between confirming the new topic,
        linking the item as an extension of a candidate, or skipping. A
        wrong link is a slightly noisy observation; a wrong proposal is a
        permanent singleton topic, so proposals have to clear two draws.
    confirm_candidates: how many top vector candidates the confirmation
        call sees (plus any the first pass classified).
    """
    confirm_proposals: bool = True
    confirm_candidates: int = 5
    # "judge": a second call to the Judge reviews the proposal (default).
    # "decision": score each shown candidate with the DecisionModel's
    #        "belongs under this topic" question; demote the proposal to an
    #        extends-link when the best candidate clears confirm_link_threshold.
    #        Falls back to confirming the proposal (never to the judge path)
    #        if no decision model was supplied or a call fails.
    confirm_backend: str = "judge"
    confirm_link_threshold: float = 0.7
    # A link decision may name several topics. The first link always
    # stands; a second or later link whose derived strength is below this
    # floor is dropped before recording, noted in the trace. 0 keeps every
    # link the judge made.
    secondary_link_floor: float = 0.0
    # A link decision the judge scored itself whose strongest link is
    # below this floor is recorded as a skip, the link kept in the trace:
    # judges file an item that bears on no tracked question (a point
    # release, a passing mention) under the nearest topic at the lowest
    # strength rather than skip it. 0.5 turns the lowest band, all three
    # fit questions answered no, into a skip. It applies to the decision
    # that stood, the second judge's when one was asked; a link the gate
    # or the reviewer assigned is exempt. 0 files every link.
    link_floor: float = 0.0


@dataclass
class JudgeConfig:
    """Which model judges, at what effort, and the output-token caps per
    call the library makes to it.

    model, effort: the judge every writer to this store runs, and the one
        the CLI's curation commands (merge, split, reprocess, tune) run
        when ``TOPICSLEUTH_JUDGE_MODEL`` / ``TOPICSLEUTH_JUDGE_EFFORT`` are
        not set. These shape every decision, so they live here, in the
        file the feeder and the CLI both read, rather than in a feeder's
        own settings where the CLI cannot see them. None means the
        library's default model and the model's default effort.
    second_model, second_effort: a stronger judge for the
        calls a cheaper ``model`` gets wrong. Named, it decides afresh any
        item the first judge linked with every strength at or below
        ``second_at_or_below``, and it reviews every proposal.
        Measured on one store: a cheap first judge reproduces a strong
        one's links but parks would-be new topics on weak links and
        declines its own rare proposals; the weak links are a fifth of
        the items. None means one judge does everything.
    second_at_or_below: the strength at or below which a link is
        weak enough to ask again. 0.5 is the two lowest bands of the fit
        questions.

    The caps cost nothing until a reply reaches one, and a reply that does
    is cut off and refused (``JudgeTruncated``), so the defaults are
    generous. Raise one when a call reports truncation. Two feeders need
    not agree on the caps: they shape no decision.

    first_pass_max_tokens: the link-or-propose decision. The reply
        classifies every shown candidate, each with its own question, so it
        grows with ``candidates.vector_limit``.
    confirm_max_tokens: the reviewer's verdict on a proposal.
    merge_max_tokens: the merged title and summary.
    split_propose_max_tokens: the proposed sub-topics.
    split_reassign_max_tokens: one batch of observation reassignments.
    """
    model: str | None = None
    effort: str | None = None
    second_model: str | None = None
    second_effort: str | None = None
    second_at_or_below: float = 0.5
    first_pass_max_tokens: int = 8192
    confirm_max_tokens: int = 2048
    merge_max_tokens: int = 4096
    split_propose_max_tokens: int = 4096
    split_reassign_max_tokens: int = 8192


# Observation fields record writes itself. A carry field may not shadow one.
OBSERVATION_FIELDS = frozenset({
    "_id", "item_id", "item_url", "item_title", "topic_id", "date", "strength",
    "connection_type", "fit_questions", "decision_links", "reasoning_trace",
    "source_name", "source_type", "tags", "entities_mentioned", "minor",
    "backfill", "run_id", "recorded_at", "relocated_at", "moved_from", "removed_from",
})


@dataclass
class RecordConfig:
    """Write-stage controls.

    minor_floor_after: once a topic holds this many observations, a new
        observation whose strength is below minor_floor_strength is still
        filed but marked ``minor``, so a well-evidenced topic does not
        drift on tangential links.
    carry_fields: item fields copied verbatim onto each observation the
        item produces, when the item has them, so a topic's mix over time
        is computable without joining back to items. ``tags`` is not
        listed because the library acts on it and always copies it. The
        copy is a snapshot at record time; refreshing it after the item
        changes is the feeder's job.
    """
    minor_floor_after: int = 20
    minor_floor_strength: float = 0.7
    carry_fields: list[str] = field(default_factory=lambda: ["evidence", "lanes"])

    def __post_init__(self):
        if not isinstance(self.carry_fields, list) or not all(isinstance(f, str) for f in self.carry_fields):
            raise ValueError("record.carry_fields must be a list of field names")
        reserved = set(self.carry_fields) & OBSERVATION_FIELDS
        if reserved:
            raise ValueError(
                f"record.carry_fields cannot name fields the library writes itself: {sorted(reserved)}"
            )



@dataclass
class Settings:
    # What the store follows, as a noun phrase the prompts are rendered
    # with: "the coding agent ecosystem", "climate policy", "my industry".
    domain: str = "the field this store follows"
    # The prose in the prompts that describes that field: what kinds of
    # source arrive, what a right-sized question looks like there, the
    # counter-examples. See RubricConfig in topicsleuth.rubric.
    rubric: RubricConfig = field(default_factory=RubricConfig)
    embedding: EmbeddingConfig = field(default_factory=EmbeddingConfig)
    candidates: CandidateConfig = field(default_factory=CandidateConfig)
    synthesize: SynthesizeConfig = field(default_factory=SynthesizeConfig)
    judge: JudgeConfig = field(default_factory=JudgeConfig)
    record: RecordConfig = field(default_factory=RecordConfig)


def _deep_merge(base: dict[str, Any], over: dict[str, Any]) -> dict[str, Any]:
    out = dict(base)
    for key, value in over.items():
        if isinstance(value, dict) and isinstance(out.get(key), dict):
            out[key] = _deep_merge(out[key], value)
        else:
            out[key] = value
    return out


def _rubric_from_raw(raw: dict[str, Any]) -> RubricConfig:
    known = {f.name for f in fields(RubricConfig)}
    unknown = set(raw) - known
    if unknown:
        raise ValueError(f"unknown rubric settings: {sorted(unknown)}; known: {sorted(known)}")
    for key in ("evidence_kinds", "question_examples", "counter_examples"):
        if key in raw and not isinstance(raw[key], list):
            raise ValueError(f"rubric.{key} must be a list")
    for ex in raw.get("question_examples", []):
        if not isinstance(ex, dict) or set(ex) != {"question", "subject"}:
            raise ValueError(
                "each rubric.question_examples entry needs exactly the keys "
                f"'question' and 'subject', got {ex!r}"
            )
    return RubricConfig(**raw)


def _section(cls, raw: dict[str, Any], name: str):
    """Build a settings section, naming any key the section does not have.
    A misspelled or misplaced key must not fall back to a default silently:
    two feeders would then run on different rules while believing they
    share one file."""
    values = raw.get(name) or {}
    if not isinstance(values, dict):
        raise ValueError(f"settings section {name!r} must be a mapping")
    known = {f.name for f in fields(cls)}
    unknown = set(values) - known
    if unknown:
        raise ValueError(f"unknown settings under {name!r}: {sorted(unknown)}; known: {sorted(known)}")
    return cls(**values)


def _from_raw(raw: dict[str, Any]) -> Settings:
    known = {f.name for f in fields(Settings)}
    unknown = set(raw) - known
    if unknown:
        raise ValueError(
            f"unknown top-level settings: {sorted(unknown)}; known: {sorted(known)}. "
            "A feeder's own settings belong in its own file; the file given to "
            "topicsleuth holds only the store's decision settings."
        )
    return Settings(
        domain=raw.get("domain", Settings.domain),
        rubric=_rubric_from_raw(raw.get("rubric") or {}),
        embedding=_section(EmbeddingConfig, raw, "embedding"),
        candidates=_section(CandidateConfig, raw, "candidates"),
        synthesize=_section(SynthesizeConfig, raw, "synthesize"),
        judge=_section(JudgeConfig, raw, "judge"),
        record=_section(RecordConfig, raw, "record"),
    )


def load_settings(
    path: Path | str | None = None,
    overrides: dict[str, Any] | None = None,
) -> Settings:
    """Packaged defaults, then the YAML at ``path`` (if given), then
    ``overrides``, each layered over the last, nested keys merged."""
    with open(DEFAULT_SETTINGS_PATH) as f:
        raw = yaml.safe_load(f) or {}
    if path is not None:
        with open(path) as f:
            raw = _deep_merge(raw, yaml.safe_load(f) or {})
    if overrides:
        raw = _deep_merge(raw, overrides)
    return _from_raw(raw)


@dataclass
class SeedTopic:
    title: str
    summary: str
    tags: list[str] = field(default_factory=list)
    suggested_directions: list[str] = field(default_factory=list)


def load_seed_topics(path: Path | str) -> list[SeedTopic]:
    """Read a ``topics:`` list from YAML, the shape ``topicsleuth seed`` takes."""
    with open(path) as f:
        raw = yaml.safe_load(f) or {}

    topics = []
    for t in raw.get("topics", []):
        topics.append(SeedTopic(
            title=t["title"],
            summary=t["summary"],
            tags=t.get("tags", []),
            suggested_directions=t.get("suggested_directions", []),
        ))
    return topics
