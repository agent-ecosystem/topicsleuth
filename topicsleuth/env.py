"""Build the default backends from environment variables, for the CLI and
for feeders that are happy with the defaults.

    MONGODB_URI             connection string (required for the store)
    TOPICSLEUTH_DATABASE    database name (default: topicsleuth)
    TOPICSLEUTH_VECTOR_INDEX             name of the vector index on the topics collection (default: topic_embedding_index)
    TOPICSLEUTH_TOPICS_COLLECTION        default: topics
    TOPICSLEUTH_OBSERVATIONS_COLLECTION  default: observations
    TOPICSLEUTH_ITEMS_COLLECTION         default: items
    TOPICSLEUTH_SETTINGS    path to a settings YAML layered over the packaged defaults (read by the CLI)
    TOPICSLEUTH_JUDGE_MODEL      default claude-opus-4-8  (ANTHROPIC_API_KEY read by the SDK)
    TOPICSLEUTH_JUDGE_EFFORT     default: the model's own
    TOPICSLEUTH_SECOND_JUDGE_MODEL, _EFFORT   the second judge; default: the store settings', else none
    TOPICSLEUTH_EMBEDDING_MODEL  default voyage-4         (VOYAGE_API_KEY read by the SDK)
    TOPICSLEUTH_DECISION_MODEL   default jev-latest       (TYPESAFE_API_KEY; optional)

For tests: TOPICSLEUTH_STORE=memory, TOPICSLEUTH_JUDGE=scripted,
TOPICSLEUTH_EMBEDDER=hash and TOPICSLEUTH_DECISION=scripted select the
process-wide fakes from topicsleuth.backends.fake instead.

Library code never reads these; only this module and the CLI do.
"""
from __future__ import annotations

import os
from dataclasses import dataclass

from topicsleuth.interfaces import DecisionModel, Embedder, Judge, Store
from topicsleuth.settings import Settings

COLLECTION_VARIABLES = {
    "topics": "TOPICSLEUTH_TOPICS_COLLECTION",
    "observations": "TOPICSLEUTH_OBSERVATIONS_COLLECTION",
    "items": "TOPICSLEUTH_ITEMS_COLLECTION",
}


@dataclass
class Backends:
    store: Store
    embedder: Embedder
    judge: Judge
    decision_model: DecisionModel | None = None
    second_judge: Judge | None = None


def store_from_env(settings: Settings) -> Store:
    if os.environ.get("TOPICSLEUTH_STORE") == "memory":
        from topicsleuth.backends.fake import shared
        return shared("store")
    from topicsleuth.backends.mongo import MongoStore
    uri = os.environ.get("MONGODB_URI")
    if not uri:
        raise RuntimeError("MONGODB_URI is not set")
    # Only the names that are set are passed, so the store's own defaults
    # apply to the rest.
    collections = {k: os.environ[v] for k, v in COLLECTION_VARIABLES.items() if os.environ.get(v)}
    return MongoStore.from_uri(
        uri,
        os.environ.get("TOPICSLEUTH_DATABASE", "topicsleuth"),
        collections=collections or None,
        vector_index=os.environ.get("TOPICSLEUTH_VECTOR_INDEX", "topic_embedding_index"),
        num_candidates=settings.candidates.vector_num_candidates,
    )


def embedder_from_env(settings: Settings) -> Embedder:
    if os.environ.get("TOPICSLEUTH_EMBEDDER") == "hash":
        from topicsleuth.backends.fake import shared
        embedder = shared("embedder")
        embedder.dimensions = settings.embedding.dimensions
        return embedder
    from topicsleuth.backends.voyage import VoyageEmbedder
    return VoyageEmbedder(
        model=os.environ.get("TOPICSLEUTH_EMBEDDING_MODEL", "voyage-4"),
        dimensions=settings.embedding.dimensions,
    )


DEFAULT_JUDGE_MODEL = "claude-opus-4-8"


def judge_from_env(settings: Settings | None = None) -> Judge:
    """The judge for a CLI run: the environment's model and effort when
    set (one run's override), else the store settings' ``judge.model`` and
    ``judge.effort`` (what the feeders run), else the library default."""
    if os.environ.get("TOPICSLEUTH_JUDGE") == "scripted":
        from topicsleuth.backends.fake import shared
        return shared("judge")
    from topicsleuth.backends.anthropic import AnthropicJudge
    configured = settings.judge if settings is not None else None
    model = os.environ.get("TOPICSLEUTH_JUDGE_MODEL") or (configured.model if configured else None) or DEFAULT_JUDGE_MODEL
    effort = os.environ.get("TOPICSLEUTH_JUDGE_EFFORT") or (configured.effort if configured else None) or None
    return AnthropicJudge(model=model, effort=effort)


def second_judge_from_env(settings: Settings | None = None) -> Judge | None:
    """The second judge for a CLI run (``synthesize_item``'s
    ``second_judge``): the environment's model and effort when set, else
    the store settings' ``judge.second_model`` and
    ``judge.second_effort``. None when no model is named."""
    configured = settings.judge if settings is not None else None
    model = os.environ.get("TOPICSLEUTH_SECOND_JUDGE_MODEL") or (configured.second_model if configured else None)
    if not model:
        return None
    if os.environ.get("TOPICSLEUTH_JUDGE") == "scripted":
        from topicsleuth.backends.fake import shared
        return shared("judge")
    from topicsleuth.backends.anthropic import AnthropicJudge
    effort = os.environ.get("TOPICSLEUTH_SECOND_JUDGE_EFFORT") or (configured.second_effort if configured else None) or None
    return AnthropicJudge(model=model, effort=effort)


def decision_model_from_env() -> DecisionModel | None:
    if os.environ.get("TOPICSLEUTH_DECISION") == "scripted":
        from topicsleuth.backends.fake import shared
        return shared("decision_model")
    key = os.environ.get("TYPESAFE_API_KEY")
    if not key:
        return None
    from topicsleuth.backends.jev import JevDecisionModel
    return JevDecisionModel(key, model=os.environ.get("TOPICSLEUTH_DECISION_MODEL", "jev-latest"))


def backends_from_env(settings: Settings, *, need_judge: bool = True, need_embedder: bool = True) -> Backends:
    return Backends(
        store=store_from_env(settings),
        embedder=embedder_from_env(settings) if need_embedder else None,  # type: ignore[arg-type]
        judge=judge_from_env(settings) if need_judge else None,  # type: ignore[arg-type]
        decision_model=decision_model_from_env(),
        second_judge=second_judge_from_env(settings) if need_judge else None,
    )
