import re
import time
from dataclasses import dataclass
from typing import Dict, List, Optional, Tuple

import numpy as np
from sentence_transformers import SentenceTransformer


@dataclass
class ClassificationResult:
    bucket: str
    confidence: float
    runner_up_bucket: Optional[str]
    runner_up_confidence: Optional[float]
    best_guess_bucket: str
    best_guess_confidence: float
    elapsed_ms: float


class BucketClassifier:
    """Hybrid sentence-embedding + keyword-rule classifier for the 8 fixed buckets."""

    def __init__(
        self,
        buckets_config: Dict[str, dict],
        model_name: str = "all-MiniLM-L6-v2",
        confidence_threshold: float = 0.42,
    ) -> None:
        self.confidence_threshold = confidence_threshold
        self.model = SentenceTransformer(model_name)
        self.bucket_examples: Dict[str, List[str]] = {}
        self.bucket_embeddings: Dict[str, np.ndarray] = {}
        self.bucket_keywords: Dict[str, List[re.Pattern]] = {}

        for name, cfg in buckets_config.items():
            if name == "general_unclear":
                continue
            examples = cfg.get("examples") or []
            if examples:
                self.bucket_examples[name] = examples
                embs = self.model.encode(examples, normalize_embeddings=True, show_progress_bar=False)
                self.bucket_embeddings[name] = np.asarray(embs, dtype=np.float32)

            keywords = cfg.get("keywords") or []
            self.bucket_keywords[name] = [
                re.compile(rf"\b{re.escape(kw.lower())}\b") for kw in keywords if kw.strip()
            ]

    def classify(self, text: str) -> ClassificationResult:
        t0 = time.perf_counter()
        query = (text or "").strip()
        if not query or len(query) < 2:
            elapsed = (time.perf_counter() - t0) * 1000.0
            return ClassificationResult(
                bucket="general_unclear",
                confidence=0.0,
                runner_up_bucket=None,
                runner_up_confidence=None,
                best_guess_bucket="general_unclear",
                best_guess_confidence=0.0,
                elapsed_ms=round(elapsed, 2),
            )

        q_emb = self.model.encode([query], normalize_embeddings=True, show_progress_bar=False)[0]
        q_emb = np.asarray(q_emb, dtype=np.float32)

        scores: List[Tuple[str, float]] = []
        lowered = query.lower()

        for name, emb_matrix in self.bucket_embeddings.items():
            sims = emb_matrix @ q_emb
            # Combine max similarity with top-2 mean for robustness
            sorted_sims = np.sort(sims)[::-1]
            top_sim = float(sorted_sims[0])
            top2_mean = float(np.mean(sorted_sims[: min(2, len(sorted_sims))]))
            base_score = 0.75 * top_sim + 0.25 * top2_mean

            kw_hits = sum(1 for pat in self.bucket_keywords.get(name, []) if pat.search(lowered))
            kw_boost = min(0.18, kw_hits * 0.10)
            final_score = max(0.0, min(0.99, base_score + kw_boost))
            scores.append((name, round(final_score, 4)))

        scores.sort(key=lambda x: x[1], reverse=True)
        top_bucket, top_conf = scores[0]
        runner_bucket, runner_conf = scores[1] if len(scores) > 1 else (None, None)

        elapsed = (time.perf_counter() - t0) * 1000.0
        if top_conf < self.confidence_threshold:
            return ClassificationResult(
                bucket="general_unclear",
                confidence=round(top_conf, 2),
                runner_up_bucket=runner_bucket,
                runner_up_confidence=round(runner_conf, 2) if runner_conf is not None else None,
                best_guess_bucket=top_bucket,
                best_guess_confidence=round(top_conf, 2),
                elapsed_ms=round(elapsed, 2),
            )

        return ClassificationResult(
            bucket=top_bucket,
            confidence=round(top_conf, 2),
            runner_up_bucket=runner_bucket,
            runner_up_confidence=round(runner_conf, 2) if runner_conf is not None else None,
            best_guess_bucket=top_bucket,
            best_guess_confidence=round(top_conf, 2),
            elapsed_ms=round(elapsed, 2),
        )
