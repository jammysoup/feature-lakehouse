"""Lakehouse-native Champion/Challenger Model Registry backed by Delta Lake."""

from __future__ import annotations

import json
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import joblib
import polars as pl

from feature_lakehouse.config import LakehouseSettings
from feature_lakehouse.ml.explainer import FeatureEncoder
from feature_lakehouse.ml.schemas import ModelCard, ModelStatus
from feature_lakehouse.storage.delta import read_delta, table_exists, write_delta


@dataclass
class ModelBundle:
    """Self-contained serialized artifact stored for each registered model."""

    model: Any
    encoder: FeatureEncoder
    card: ModelCard


class ModelRegistry:
    """Persists model artifacts and tracks Champion/Challenger governance in Delta Lake."""

    def __init__(self, settings: LakehouseSettings) -> None:
        self.settings = settings

    @property
    def _registry_table_path(self) -> Path:
        return self.settings.observability_dir / "model_registry"

    def _artifact_dir(self, model_id: str) -> Path:
        return self.settings.models_dir / model_id

    def list_models(self) -> list[ModelCard]:
        """Return all registered ModelCards ordered newest-first."""
        if not table_exists(self._registry_table_path):
            return []
        df = read_delta(self._registry_table_path).sort("trained_at", descending=True)
        cards: list[ModelCard] = []
        for row in df.iter_rows(named=True):
            cards.append(ModelCard.model_validate(json.loads(str(row["card_json"]))))
        return cards

    def get_champion(self) -> ModelCard | None:
        """Return the currently active Champion ModelCard, or None if unregistered."""
        for card in self.list_models():
            if card.status == ModelStatus.CHAMPION:
                return card
        return None

    def load_bundle(self, model_id: str) -> ModelBundle:
        """Load the serialized model + FeatureEncoder + ModelCard from disk."""
        bundle_path = self._artifact_dir(model_id) / "bundle.joblib"
        if not bundle_path.exists():
            msg = f"Model artifact not found at {bundle_path}"
            raise FileNotFoundError(msg)
        loaded: ModelBundle = joblib.load(bundle_path)
        return loaded

    def load_champion_bundle(self) -> ModelBundle:
        """Load the active Champion model bundle."""
        champ = self.get_champion()
        if champ is None:
            msg = "No champion model registered. Run `lakehouse ml train` first."
            raise FileNotFoundError(msg)
        return self.load_bundle(champ.model_id)

    def register(
        self,
        *,
        model: Any,
        encoder: FeatureEncoder,
        card: ModelCard,
        min_pr_auc_delta: float = 0.0,
        force_promote: bool = False,
    ) -> ModelCard:
        """Evaluate promotion gate, save artifact bundle, and commit registry Delta table."""
        existing = self.list_models()
        current_champ = next((c for c in existing if c.status == ModelStatus.CHAMPION), None)

        if current_champ is None:
            new_status = ModelStatus.CHAMPION
            reason = "initial_champion"
        elif force_promote:
            new_status = ModelStatus.CHAMPION
            reason = "forced_promotion"
        elif card.metrics.pr_auc >= current_champ.metrics.pr_auc + min_pr_auc_delta:
            new_status = ModelStatus.CHAMPION
            reason = (
                f"beat_champion_pr_auc ({card.metrics.pr_auc:.4f} >= "
                f"{current_champ.metrics.pr_auc:.4f} + {min_pr_auc_delta:.4f})"
            )
        else:
            new_status = ModelStatus.CHALLENGER
            reason = (
                f"below_promotion_threshold ({card.metrics.pr_auc:.4f} < "
                f"{current_champ.metrics.pr_auc:.4f} + {min_pr_auc_delta:.4f})"
            )

        art_dir = self._artifact_dir(card.model_id)
        art_dir.mkdir(parents=True, exist_ok=True)
        final_card = card.model_copy(
            update={
                "status": new_status,
                "promotion_reason": reason,
                "artifact_dir": str(art_dir),
            }
        )

        # Save model bundle + readable JSON card on disk
        bundle = ModelBundle(model=model, encoder=encoder, card=final_card)
        joblib.dump(bundle, art_dir / "bundle.joblib")
        (art_dir / "model_card.json").write_text(
            json.dumps(final_card.model_dump(mode="json"), indent=2) + "\n",
            encoding="utf-8",
        )

        # Archive prior champion if newly promoted
        updated_cards: list[ModelCard] = []
        for prev in existing:
            if new_status == ModelStatus.CHAMPION and prev.status == ModelStatus.CHAMPION:
                updated_cards.append(prev.model_copy(update={"status": ModelStatus.ARCHIVED}))
            else:
                updated_cards.append(prev)
        updated_cards.append(final_card)

        self._write_registry_table(updated_cards)
        return final_card

    def _write_registry_table(self, cards: list[ModelCard]) -> int:
        schema: dict[str, pl.DataType] = {
            "model_id": pl.String(),
            "trained_at": pl.Datetime("us", "UTC"),
            "algorithm": pl.String(),
            "status": pl.String(),
            "promotion_reason": pl.String(),
            "spec_version": pl.String(),
            "spec_hash": pl.String(),
            "gold_training_version": pl.Int64(),
            "pr_auc": pl.Float64(),
            "roc_auc": pl.Float64(),
            "brier_score": pl.Float64(),
            "arr_capture_rate_top10pct": pl.Float64(),
            "card_json": pl.String(),
        }
        rows = [
            {
                "model_id": c.model_id,
                "trained_at": c.trained_at,
                "algorithm": c.algorithm,
                "status": c.status.value,
                "promotion_reason": c.promotion_reason,
                "spec_version": c.spec_version,
                "spec_hash": c.spec_hash,
                "gold_training_version": c.gold_training_version,
                "pr_auc": c.metrics.pr_auc,
                "roc_auc": c.metrics.roc_auc,
                "brier_score": c.metrics.brier_score,
                "arr_capture_rate_top10pct": c.metrics.arr_capture_rate_top10pct,
                "card_json": json.dumps(c.model_dump(mode="json")),
            }
            for c in cards
        ]
        return write_delta(
            pl.DataFrame(rows, schema=schema),
            self._registry_table_path,
            mode="overwrite",
            schema_mode="overwrite",
        )
