from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple

import yaml

from backend.models import (
    CommandResponse,
    RunnerUp,
    TEMPLATE_MODELS,
    TimingsMs,
)
from backend.nlp.cleaner import clean_command
from backend.nlp.classifier import BucketClassifier
from backend.nlp.extractor import SlotExtractor
from backend.nlp.llm_fallback import try_local_llm_fallback


class ConfigLoader:
    """Loads buckets.yaml and locations.yaml from the config directory."""

    def __init__(self, config_dir: Optional[Path] = None) -> None:
        root = config_dir or Path(__file__).resolve().parents[2] / "config"
        with open(root / "buckets.yaml", "r", encoding="utf-8") as f:
            self.buckets_data = yaml.safe_load(f)
        with open(root / "locations.yaml", "r", encoding="utf-8") as f:
            self.locations_data = yaml.safe_load(f)

    @property
    def settings(self) -> Dict[str, Any]:
        return self.buckets_data.get("settings", {})

    @property
    def buckets(self) -> Dict[str, Any]:
        return self.buckets_data.get("buckets", {})

    @property
    def locations(self) -> Dict[str, Any]:
        return self.locations_data.get("locations", {})

    @property
    def items(self) -> Dict[str, Any]:
        return self.locations_data.get("items", {})


class TemplateFiller:
    """Fills bucket templates from Spoken -> Default -> Context lookup and validates via Pydantic."""

    def __init__(self, config: ConfigLoader) -> None:
        self.config = config
        self._alias_to_location: Dict[str, str] = {}
        for loc_name, loc_info in config.locations.items():
            self._alias_to_location[loc_name.lower()] = loc_name
            for alias in loc_info.get("aliases", []):
                self._alias_to_location[alias.lower()] = loc_name

    def resolve_location(self, loc: Optional[str]) -> Optional[str]:
        if not loc:
            return None
        key = loc.lower().replace("_", " ").strip()
        return self._alias_to_location.get(key) or self._alias_to_location.get(loc.lower())

    def get_distance_m(self, loc: Optional[str]) -> Optional[float]:
        resolved = self.resolve_location(loc)
        if not resolved:
            return None
        info = self.config.locations.get(resolved)
        return float(info["distance_m"]) if info and "distance_m" in info else None

    def fill(
        self,
        bucket: str,
        spoken_slots: Dict[str, Any],
        raw_text: str,
        best_guess_bucket: Optional[str] = None,
        confidence: float = 0.0,
    ) -> Tuple[Dict[str, Any], List[str], Optional[str], str]:
        bucket_cfg = self.config.buckets.get(bucket, {})
        defaults = bucket_cfg.get("defaults", {})
        required_fields = bucket_cfg.get("required_fields", [])
        clarifications = bucket_cfg.get("clarification_questions", {})

        if bucket == "general_unclear":
            model_cls = TEMPLATE_MODELS["general_unclear"]
            validated = model_cls(
                raw_text=raw_text,
                best_guess_bucket=best_guess_bucket,
                confidence=confidence,
            )
            return (
                validated.model_dump(),
                [],
                clarifications.get("general", "Could you please rephrase that?"),
                "normal",
            )

        # 1. Spoken
        merged: Dict[str, Any] = {k: v for k, v in spoken_slots.items() if v is not None}

        # 2. Defaults
        for k, v in defaults.items():
            if k not in merged or merged[k] is None:
                merged[k] = v

        # 3. Context lookup
        if bucket == "fetch_deliver":
            item_name = (merged.get("item") or "").lower()
            item_info = self.config.items.get(item_name)
            if item_info:
                if not merged.get("source") and item_info.get("nearest_source"):
                    merged["source"] = item_info["nearest_source"]
                if not merged.get("variant") and item_info.get("default_variant"):
                    merged["variant"] = item_info["default_variant"]

            if merged.get("distance_m") is None:
                dist = self.get_distance_m(merged.get("source")) or self.get_distance_m(
                    merged.get("destination")
                )
                if dist is not None:
                    merged["distance_m"] = dist

        elif bucket == "navigate_move":
            if merged.get("destination") == "speaker_location":
                merged["destination"] = self.config.locations_data.get(
                    "speaker_default_location", "living_room"
                )

        # Validate with Pydantic
        model_cls = TEMPLATE_MODELS[bucket]
        validated = model_cls(**merged)
        template_dict = validated.model_dump()

        # Check missing required fields
        missing: List[str] = [
            f for f in required_fields if template_dict.get(f) in (None, "", [])
        ]

        clarification: Optional[str] = None
        if missing:
            first = missing[0]
            if first == "variant" and template_dict.get("item"):
                by_item = clarifications.get("variant_by_item", {})
                clarification = by_item.get(str(template_dict["item"]).lower())
            if not clarification:
                tmpl_q = clarifications.get(first)
                if tmpl_q:
                    try:
                        clarification = tmpl_q.format(**{k: (v or "") for k, v in template_dict.items()})
                    except Exception:
                        clarification = tmpl_q
                else:
                    clarification = f"Please specify {first.replace('_', ' ')}."

        priority = str(template_dict.get("priority", "normal"))
        return template_dict, missing, clarification, priority


class NLPPipeline:
    """End-to-end text -> bucket + filled template JSON pipeline."""

    def __init__(self, config_dir: Optional[Path] = None) -> None:
        self.config = ConfigLoader(config_dir)
        settings = self.config.settings
        self.wake_word = settings.get("wake_word", "peaches")
        self.filler_words = settings.get("filler_words", [])
        self.default_llm_fallback = bool(settings.get("use_llm_fallback", False))

        self.classifier = BucketClassifier(
            buckets_config=self.config.buckets,
            model_name=settings.get("embedding_model", "all-MiniLM-L6-v2"),
            confidence_threshold=float(settings.get("confidence_threshold", 0.42)),
        )
        self.extractor = SlotExtractor(
            spacy_model=settings.get("spacy_model", "en_core_web_sm"),
            known_locations=list(self.config.locations.keys()),
            known_items=list(self.config.items.keys()),
        )
        self.filler = TemplateFiller(self.config)

    def process_text(
        self,
        text: str,
        stt_ms: float = 0.0,
        use_llm_fallback: Optional[bool] = None,
    ) -> CommandResponse:
        cleaned = clean_command(
            text=text,
            wake_word=self.wake_word,
            filler_words=self.filler_words,
        )

        clf_res = self.classifier.classify(cleaned.cleaned_text)

        extract_ms = 0.0
        spoken_slots: Dict[str, Any] = {}
        if clf_res.bucket != "general_unclear":
            spoken_slots, extract_ms = self.extractor.extract(cleaned.cleaned_text, clf_res.bucket)

            llm_enabled = self.default_llm_fallback if use_llm_fallback is None else use_llm_fallback
            if llm_enabled:
                schema = TEMPLATE_MODELS[clf_res.bucket].model_json_schema()
                llm_slots = try_local_llm_fallback(
                    cleaned.cleaned_text, clf_res.bucket, schema, enabled=True
                )
                if llm_slots:
                    for k, v in llm_slots.items():
                        if k not in spoken_slots and v is not None:
                            spoken_slots[k] = v

        template_dict, missing, clarification, priority = self.filler.fill(
            bucket=clf_res.bucket,
            spoken_slots=spoken_slots,
            raw_text=cleaned.raw_text,
            best_guess_bucket=clf_res.best_guess_bucket,
            confidence=clf_res.confidence,
        )

        runner_up = (
            RunnerUp(bucket=clf_res.runner_up_bucket, confidence=clf_res.runner_up_confidence)
            if clf_res.runner_up_bucket and clf_res.runner_up_confidence is not None
            else None
        )

        total_ms = round(stt_ms + clf_res.elapsed_ms + extract_ms, 2)
        return CommandResponse(
            raw_text=cleaned.raw_text,
            wake_word=cleaned.wake_word,
            bucket=clf_res.bucket,  # type: ignore[arg-type]
            confidence=clf_res.confidence,
            runner_up=runner_up,
            priority=priority,
            timestamp=datetime.now(timezone.utc).isoformat(),
            template=template_dict,
            missing_required=missing,
            clarification_question=clarification,
            timings_ms=TimingsMs(
                stt=round(stt_ms, 2),
                classify=clf_res.elapsed_ms,
                extract=extract_ms,
                total=total_ms,
            ),
        )
