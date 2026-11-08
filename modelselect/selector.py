from __future__ import annotations

import math, random, time, uuid, hashlib
from dataclasses import dataclass
from collections import defaultdict
from typing import Any, Mapping, Sequence

from .types import (
    ModelCallTrace,
    ModelCandidate,
    ModelEvidenceStore,
    ResolvedModel,
    CandidateExplanation,
    SelectionExplanation,
)
from .inventory import ModelsDevInventory

@dataclass(frozen=True)
class _ScoredCandidate:
    candidate: ModelCandidate
    explanation: CandidateExplanation
    
class ModelSelector:
    """Select one concrete registered model for a single invocation."""

    _TASK_METRICS = {
        "coding": ("SWE-Bench Pro", "Terminal-Bench", "DeepSWE"),
        "research": ("BrowseComp", "GPQA Diamond", "Artificial Analysis Intelligence Index"),
        "analysis": ("GPQA Diamond", "FrontierMath", "Artificial Analysis Intelligence Index"),
        "default": ("Artificial Analysis Intelligence Index", "GPQA Diamond", "BrowseComp"),
    }

    _TASK_AA_METRICS = {
        "default": (
            "artificial_analysis_intelligence_index",
            "artificial_analysis_strategy_and_ops_index",
            "artificial_analysis_engineering_index",
        ),
        "analysis": (
            "artificial_analysis_intelligence_index",
            "artificial_analysis_strategy_and_ops_index",
            "artificial_analysis_economics_index",
            "artificial_analysis_finance_and_accounting_index",
        ),
        "research": (
            "artificial_analysis_intelligence_index",
            "artificial_analysis_strategy_and_ops_index",
        ),
        "coding": (
            "artificial_analysis_coding_index",
            "artificial_analysis_engineering_index",
        ),
    }
    
    def __init__(
            self,
            *,
            inventory: ModelsDevInventory,
            evidence_store: ModelEvidenceStore,
            thompson_seed: int | None = 0,
            quality_prior_strength: float = 20.0,
            value_of_time_usd_per_hour: float = 20.0,
            risk_aversion: float = 1.0,
            probability_draws: int = 64,
            wrong_answer_penalty_seconds: float = 300.0,
            unknown_input_cost_per_million_tokens: float = 25.0,
            unknown_output_cost_per_million_tokens: float = 100.0,
            missing_cost_penalty_usd: float = 0.5,
            adapter_cost_penalty_usd: float = 0.3,
            missing_latency_penalty_usd: float = 0.01,
            missing_quality_penalty_usd: float = 0.03,
            ambiguous_aa_metrics_penalty_usd: float = 0.05,
    ) -> None:
        self.inventory = inventory
        self.evidence_store = evidence_store
        self.thompson_seed = thompson_seed
        self.quality_prior_strength = quality_prior_strength
        self.value_of_time_usd_per_hour = value_of_time_usd_per_hour
        self.risk_aversion = risk_aversion
        self.probability_draws = probability_draws
        self.wrong_answer_penalty_seconds = wrong_answer_penalty_seconds
        self.unknown_input_cost_per_million_tokens = unknown_input_cost_per_million_tokens
        self.unknown_output_cost_per_million_tokens = unknown_output_cost_per_million_tokens
        self.missing_cost_penalty_usd = missing_cost_penalty_usd
        self.adapter_cost_penalty_usd = adapter_cost_penalty_usd
        self.missing_latency_penalty_usd = missing_latency_penalty_usd
        self.missing_quality_penalty_usd = missing_quality_penalty_usd
        self.ambiguous_aa_metrics_penalty_usd = ambiguous_aa_metrics_penalty_usd
    
    def _posterior_beta(
            self,
            *,
            quality_prior: float | None,
            successes: int,
            failures: int,
    ) -> tuple[float, float, float]:
        q = 0.5 if quality_prior is None else float(quality_prior)
        q = min(0.999, max(0.001, q))

        n0 = self.quality_prior_strength
        alpha = q * n0 + successes
        beta = (1.0 - q) * n0 + failures
        mean = alpha / (alpha + beta)
        return alpha, beta, mean

    def _thompson_rng(
            self,
            *,
            selection_id: str,
            model_id: str,
            version: str,
            purpose: str,
    ) -> random.Random:
        # If thompson_seed is None, selection_id supplies fresh entropy.
        base = "" if self.thompson_seed is None else str(self.thompson_seed)
        material = f"{base}:{selection_id}:{model_id}:{version}:{purpose}".encode()
        seed = int.from_bytes(hashlib.sha256(material).digest()[:8], "big")
        return random.Random(seed)

    
    def _candidate_rng(self, model_id: str, version: str, purpose: str) -> random.Random:
        base_seed = 0 if self.thompson_seed is None else self.thompson_seed
        material = f"{base_seed}:{model_id}:{version}:{purpose}".encode("utf-8")
        digest = hashlib.sha256(material).hexdigest()
        seed = int(digest[:16], 16)
        return random.Random(seed)

    def _risk_adjusted_loss(
            self,
            *,
            model_id: str,
            version: str,
            purpose: str,
            alpha: float,
            beta: float,
            estimated_cost: float | None,
            estimated_latency: float | None,
            information_penalty_usd: float = 0.0,
            quality_weight: float = 1.0,
            cost_weight: float = 1.0,
            latency_weight: float = 1.0,
    ) -> tuple[float, dict[str, float]]:
        cost = cost_weight * float(estimated_cost or 0.0)
        latency = latency_weight * float(estimated_latency or 0.0)
        
        time_cost = (
            self.value_of_time_usd_per_hour
            * latency
            / 3600.0
        )

        wrong_answer_penalty_usd = (
            self.value_of_time_usd_per_hour
            * self.wrong_answer_penalty_seconds
            / 3600.0
        ) * quality_weight

        single_attempt_loss = cost + time_cost + information_penalty_usd

        rho = self.risk_aversion
        rng = self._candidate_rng(model_id, version, purpose)

        if abs(rho - 1.0) < 1e-9:
            if alpha <= 2.0:
                ce_loss = float("inf")
                mean_effective_loss = float("inf")
            else:
                A = single_attempt_loss + wrong_answer_penalty_usd
                D = wrong_answer_penalty_usd

                inverse_first_moment = (alpha + beta - 1.0) / (alpha - 1.0)
                inverse_second_moment = (
                    (alpha + beta - 1.0)
                    * (alpha + beta - 2.0)
                    / ((alpha - 1.0) * (alpha - 2.0))
                )

                mean_effective_loss = A * inverse_first_moment - D

                ce_loss = math.sqrt(
                    A * A * inverse_second_moment
                    - 2.0 * A * D * inverse_first_moment
                    + D * D
                )

                if alpha <= 1.0:
                    mean_effective_loss = float("inf")
                else:
                    mean_effective_loss = single_attempt_loss * (
                        (alpha + beta - 1.0) / (alpha - 1.0)
                    )
        else:
            utilities = []
            effective_losses = []

            for _ in range(self.probability_draws):
                p = max(0.001, rng.betavariate(alpha, beta))
                loss = (
                    single_attempt_loss / p
                    + wrong_answer_penalty_usd * ((1.0 - p) / p)
                )
                effective_losses.append(loss)
                
                if rho == 0:
                    utilities.append(loss)
                else:
                    utilities.append((loss ** (1.0 + rho)) / (1.0 + rho))

            expected_utility = sum(utilities) / len(utilities)

            if rho == 0:
                ce_loss = expected_utility
            else:
                ce_loss = ((1.0 + rho) * expected_utility) ** (1.0 / (1.0 + rho))

            mean_effective_loss = sum(effective_losses) / len(effective_losses)

        return ce_loss, {
            "single_attempt_cost_usd": cost,
            "single_attempt_time_cost_usd": time_cost,
            "single_attempt_loss_usd": single_attempt_loss,
            "mean_effective_loss_usd": mean_effective_loss,
            "certainty_equivalent_loss_usd": ce_loss,
        }
        
    def resolve(
            self,
            *,
            messages: Sequence[Mapping[str, Any]],
            max_tokens: int | None = None,
            model_id: str | None = None,
            model_version: str | None = None,
            min_quality: float | None = None,
            max_latency_s: float | None = None,
            max_cost_usd: float | None = None,
            required_capabilities: Sequence[str] = (),
            allow_fallback: bool = True,
            purpose: str = "default",
            thompson_sampling: bool = False,
            selection_profile: str = "balanced",
            quality_weight: float = 1.0,
            cost_weight: float = 1.0,
            latency_weight: float = 1.0,
            evidence_key: str | None = None,
            benchmark_profile: str = "default"
    ) -> ResolvedModel:
        explanation = self.explain(
            messages=messages,
            max_tokens=max_tokens,
            model_id=model_id,
            model_version=model_version,
            min_quality=min_quality,
            max_latency_s=max_latency_s,
            max_cost_usd=max_cost_usd,
            required_capabilities=required_capabilities,
            allow_fallback=allow_fallback,
            purpose=purpose,
            thompson_sampling=thompson_sampling,
            selection_profile=selection_profile,
            quality_weight=quality_weight,
            cost_weight=cost_weight,
            latency_weight=latency_weight,
            evidence_key=evidence_key,
            benchmark_profile=benchmark_profile
        )
        return explanation.selected

    def explain(
            self,
            *,
            messages: Sequence[Mapping[str, Any]],
            max_tokens: int | None = None,
            model_id: str | None = None,
            model_version: str | None = None,
            min_quality: float | None = None,
            max_latency_s: float | None = None,
            max_cost_usd: float | None = None,
            required_capabilities: Sequence[str] = (),
            allow_fallback: bool = True,
            purpose: str = "default",
            thompson_sampling: bool = False,
            selection_profile: str = "balanced",
            quality_weight: float = 1.0,
            cost_weight: float = 1.0,
            latency_weight: float = 1.0,
            evidence_key: str | None = None,
            benchmark_profile: str = "default"
    ) -> SelectionExplanation:
        try:
            return self._explain_once(
                messages=messages,
                max_tokens=max_tokens,
                model_id=model_id,
                model_version=model_version,
                min_quality=min_quality,
                max_latency_s=max_latency_s,
                max_cost_usd=max_cost_usd,
                required_capabilities=required_capabilities,
                purpose=purpose,
                thompson_sampling=thompson_sampling,
                fallback_from=None,
                selection_profile=selection_profile,
                quality_weight=quality_weight,
                cost_weight=cost_weight,
                latency_weight=latency_weight,
                evidence_key=evidence_key,
                benchmark_profile=benchmark_profile
            )
        except RuntimeError:
            if model_id is None or not allow_fallback:
                raise

            return self._explain_once(
                messages=messages,
                max_tokens=max_tokens,
                model_id=None,
                model_version=None,
                min_quality=min_quality,
                max_latency_s=max_latency_s,
                max_cost_usd=max_cost_usd,
                required_capabilities=required_capabilities,
                purpose=purpose,
                thompson_sampling=thompson_sampling,
                fallback_from={
                    "model_id": model_id,
                    "model_version": model_version,
                },
                selection_profile=selection_profile,
                quality_weight=quality_weight,
                cost_weight=cost_weight,
                latency_weight=latency_weight,
                evidence_key=evidence_key,
                benchmark_profile=benchmark_profile
            )

    def _explain_once(
            self,
            *,
            messages: Sequence[Mapping[str, Any]],
            max_tokens: int | None,
            model_id: str | None,
            model_version: str | None,
            min_quality: float | None,
            max_latency_s: float | None,
            max_cost_usd: float | None,
            required_capabilities: Sequence[str],
            purpose: str,
            thompson_sampling: bool,
            fallback_from: Mapping[str, Any] | None,
            selection_profile: str = "balanced",
            quality_weight: float = 1.0,
            cost_weight: float = 1.0,
            latency_weight: float = 1.0,
            evidence_key: str | None = None,
            benchmark_profile: str = "default"
    ) -> SelectionExplanation:
        scored = self._score_candidates(
            messages=messages,
            max_tokens=max_tokens,
            model_id=model_id,
            model_version=model_version,
            min_quality=min_quality,
            max_latency_s=max_latency_s,
            max_cost_usd=max_cost_usd,
            required_capabilities=required_capabilities,
            purpose=purpose,
            thompson_sampling=thompson_sampling,
            selection_profile=selection_profile,
            quality_weight=quality_weight,
            cost_weight=cost_weight,
            latency_weight=latency_weight,
            evidence_key=evidence_key,
            benchmark_profile=benchmark_profile
        )

        allowed = [
            row for row in scored
            if row.explanation.allowed and row.explanation.score is not None
        ]

        explanations = [row.explanation for row in scored]
        rejections = [row.explanation for row in scored if not row.explanation.allowed]

        if not allowed:
            requested = {
                "model_id": model_id,
                "model_version": model_version,
                "min_quality": min_quality,
                "max_latency_s": max_latency_s,
                "max_cost_usd": max_cost_usd,
                "required_capabilities": list(required_capabilities),
                "purpose": purpose,
            }
            raise RuntimeError(f"No available model satisfies request {requested!r}.")

        selected_row = max(
            allowed,
            key=lambda row: (
                row.explanation.score
                if row.explanation.score is not None
                else float("-inf")
            ),
        )

        candidate = selected_row.candidate
        selected_explanation = selected_row.explanation

        selected = ResolvedModel(
            model_id=candidate.model_id,
            version=candidate.version,
            adapter=candidate.adapter,
            estimated_cost_usd=selected_explanation.components.get("estimated_cost"),
            estimated_latency_s=selected_explanation.components.get("estimated_latency"),
            score=float(selected_explanation.score),
            decision={
                "purpose": purpose,
                "requested_model": model_id,
                "requested_version": model_version,
                "fallback_from": fallback_from,
                "candidate_count": len(scored),
                "allowed_candidate_count": len(allowed),
                "rejected_candidate_count": len(rejections),
                "score": selected_explanation.score,
                "components": dict(selected_explanation.components),
                "thompson_sampling": thompson_sampling,
            },
        )

        return SelectionExplanation(
            selected=selected,
            candidates=explanations,
            rejections=rejections,
        )

        
    def observe(
            self,
            resolved: ResolvedModel,
            *,
            purpose: str,
            success: bool,
            response_id: str = "manual",
            error: str | None = None,
    ) -> ModelCallTrace:
        now = time.time()
        trace = ModelCallTrace(
            id=str(uuid.uuid4()),
            response_id=response_id,
            model_id=resolved.model_id,
            model_version=resolved.version,
            purpose=purpose,
            started_at=now,
            completed_at=now,
            latency_s=0.0,
            status="completed" if success else "failed",
            estimated_cost_usd=resolved.estimated_cost_usd,
            error=None if success else error or "Observed failure",
        )
        self.evidence_store.save_model_call_trace(trace)
        return trace

    @staticmethod
    def _estimate_cost(
            adapter: Any,
            candidate: ModelCandidate,
            prompt_tokens: int,
            completion_tokens: int,
    ) -> tuple[float | None, str | None]:
        if (
                candidate.input_cost_per_million_tokens is not None
                and candidate.output_cost_per_million_tokens is not None
        ):
            return (
                (
                    prompt_tokens * float(candidate.input_cost_per_million_tokens)
                    + completion_tokens * float(candidate.output_cost_per_million_tokens)
                ) / 1_000_000,
                "candidate_input_output_pricing",
            )

        if candidate.cost_per_million_tokens is not None:
            return (
                (
                    prompt_tokens + completion_tokens
                ) * float(candidate.cost_per_million_tokens) / 1_000_000,
                "candidate_flat_pricing",
            )

        if hasattr(adapter, "estimate_cost"):
            return (
                adapter.estimate_cost(prompt_tokens, completion_tokens),
                "adapter_estimate_cost",
            )

        return None, None

    def begin_call(
            self, *, response_id: str,
            resolved: ResolvedModel, purpose: str,
            prompt_tokens: int | None,
            max_tokens: int | None = None,
            evidence_key: str | None = None
    ) -> ModelCallTrace:
        completion_tokens = (
            max_tokens
            if max_tokens is not None
            else int(getattr(resolved.adapter, "default_max_tokens", 512))
        )

        trace = ModelCallTrace(
            id=str(uuid.uuid4()),
            response_id=response_id,
            model_id=resolved.model_id,
            model_version=resolved.version,
            purpose=evidence_key or purpose,
            started_at=time.time(),
            status="running",
            prompt_tokens=prompt_tokens,
            estimated_cost_usd=resolved.estimated_cost_usd,
            metadata={
                "request_fingerprint": self._request_fingerprint(
                    resolved.adapter,
                    prompt_tokens=prompt_tokens,
                    completion_tokens=completion_tokens,
                ),
            },
        )
        self.evidence_store.save_model_call_trace(trace)
        return trace

    def finish_call(
            self, trace: ModelCallTrace, *, completion_tokens: int | None,
            observed_cost_usd: float | None = None, error: Exception | None = None,
    ) -> None:
        trace.completed_at = time.time()
        trace.latency_s = trace.completed_at - trace.started_at
        trace.completion_tokens = completion_tokens
        trace.observed_cost_usd = observed_cost_usd
        trace.status = "failed" if error else "completed"
        trace.error = None if error is None else f"{type(error).__name__}: {error}"
        self.evidence_store.save_model_call_trace(trace)

    def _score_candidates(
        self,
        *,
        messages: Sequence[Mapping[str, Any]],
        max_tokens: int | None = None,
        model_id: str | None = None,
        model_version: str | None = None,
        min_quality: float | None = None,
        max_latency_s: float | None = None,
        max_cost_usd: float | None = None,
        required_capabilities: Sequence[str] = (),
        purpose: str = "default",
        thompson_sampling: bool = False,
            selection_profile: str = "balanced",
            quality_weight: float = 1.0,
            cost_weight: float = 1.0,
            latency_weight: float = 1.0,
            evidence_key: str | None = None,
            benchmark_profile: str = "default"
    ) -> list[_ScoredCandidate]:
        if selection_profile == "quality_first":
            quality_weight = max(quality_weight, 3.0)
            cost_weight = min(cost_weight, 0.5)
            latency_weight = min(latency_weight, 0.25)
    
        prompt_tokens = max(1, len(str(messages)) // 4)
        required = set(required_capabilities)

        rng = random.Random(self.thompson_seed)

        rows: list[_ScoredCandidate] = []

        candidates = self.inventory.list_models()
        benchmark_priors = self._benchmark_priors(
            candidates,
            benchmark_profile,
        )

        for candidate in candidates:
            completion_tokens = (
                max_tokens
                if max_tokens is not None
                else int(getattr(candidate.adapter, "default_max_tokens", 512))
            )
            
            components: dict[str, Any] = {
                "prompt_tokens": prompt_tokens,
                "completion_tokens": completion_tokens,
                "quality_prior": candidate.quality_prior,
                "capabilities_considered": sorted(required),
            }

            information_penalty_usd = 0.0
            information_penalty_reasons: list[str] = []

            catalog_prior = candidate.quality_prior
            benchmark_prior = benchmark_priors.get(
                (candidate.model_id, candidate.version)
            )

            if catalog_prior is None and benchmark_prior is None:
                effective_quality_prior = 0.50
            elif catalog_prior is None:
                effective_quality_prior = benchmark_prior
            elif benchmark_prior is None:
                # Catalog-derived quality is weaker evidence than matched benchmarks.
                effective_quality_prior = min(float(catalog_prior), 0.80)
            else:
                # Benchmark evidence dominates the catalog heuristic.
                effective_quality_prior = (
                    0.3 * float(catalog_prior)
                    + 0.7 * float(benchmark_prior)
                )

            effective_quality_prior = min(0.98, max(0.02, effective_quality_prior))
            
            rejection_reason: str | None = None

            if model_id is not None and candidate.model_id != model_id:
                rejection_reason = "model_id_mismatch"
            elif model_version is not None and candidate.version != model_version:
                rejection_reason = "model_version_mismatch"
            elif not candidate.adapter.allowed(prompt_tokens):
                rejection_reason = "adapter_disallowed_prompt_tokens"
            elif candidate.metadata.get("disabled"):
                rejection_reason = (
                    "disabled:"
                    + str(candidate.metadata.get("disabled_reason") or "adapter_disabled")
                )
            else:
                capabilities = set(candidate.metadata.get("capabilities", ()))
                missing = sorted(required - capabilities)
                if missing:
                    rejection_reason = f"missing_capabilities:{','.join(missing)}"
                elif (
                        min_quality is not None
                        and effective_quality_prior < min_quality
                ):
                    rejection_reason = "below_min_quality"

            fingerprint = self._selection_fingerprint(
                candidate.adapter,
                prompt_tokens=prompt_tokens,
                max_tokens=max_tokens,
            )

            all_traces = self.evidence_store.model_call_traces_for_model(
                candidate.model_id,
                candidate.version,
                evidence_key or purpose,
            )

            matching_traces = [
                trace for trace in all_traces
                if self._same_fingerprint(trace, fingerprint)
            ]

            traces = matching_traces if len(matching_traces) >= 5 else all_traces

            upvotes = sum(
                trace.satisfaction_outcome == "up"
                for trace in traces
            )
            downvotes = sum(
                trace.satisfaction_outcome == "down"
                for trace in traces
            )
            # Provider/runtime failures are negative reliability evidence.
            execution_failures = sum(trace.status == "failed" for trace in traces)

            successes = upvotes
            failures = downvotes + execution_failures

            catalog_prior = candidate.quality_prior
            benchmark_prior = benchmark_priors[(candidate.model_id, candidate.version)]
            
            alpha, beta, success_probability = self._posterior_beta(
                quality_prior=effective_quality_prior,
                successes=successes,
                failures=failures,
            )
            
            latencies = [
                trace.latency_s
                for trace in traces
                if trace.status == "completed" and trace.latency_s is not None
            ]
            if latencies:
                estimated_latency = sum(latencies) / len(latencies)
                latency_source = "historical_observed_latency"
            else:
                estimated_latency, latency_source = self._estimate_latency(
                    candidate,
                    prompt_tokens,
                    completion_tokens,
                )
            if latency_source == "default_latency":
                information_penalty_usd += self.missing_latency_penalty_usd
                information_penalty_reasons.append("missing_latency")
            elif candidate.metadata.get("aa_match_kind") == "family":
                information_penalty_usd += self.ambiguous_aa_metrics_penalty_usd
                information_penalty_reasons.append("ambiguous_aa_configuration_family")
                
            baseline_cost, baseline_cost_source = self._estimate_cost(
                candidate.adapter,
                candidate,
                prompt_tokens,
                completion_tokens,
            )

            if baseline_cost is None:
                baseline_cost = (
                    prompt_tokens * self.unknown_input_cost_per_million_tokens
                    + completion_tokens * self.unknown_output_cost_per_million_tokens
                ) / 1_000_000
                baseline_cost_source = "imputed_unknown_cost"
                information_penalty_usd += self.missing_cost_penalty_usd
                information_penalty_reasons.append("missing_cost")
            elif baseline_cost_source == "adapter_estimate_cost":
                information_penalty_usd += self.adapter_cost_penalty_usd
                information_penalty_reasons.append("adapter_cost_estimate")

            observed_costs = [
                trace.observed_cost_usd
                for trace in traces
                if trace.status == "completed" and trace.observed_cost_usd is not None
            ]
            
            if observed_costs:
                estimated_cost = sum(observed_costs) / len(observed_costs)
                cost_source = "historical_observed_cost"
            else:
                estimated_cost = baseline_cost
                cost_source = baseline_cost_source


            if candidate.quality_prior is None:
                information_penalty_usd += self.missing_quality_penalty_usd
                information_penalty_reasons.append("missing_quality")

            if rejection_reason is None:
                if (
                        max_cost_usd is not None
                        and estimated_cost is not None
                        and estimated_cost > max_cost_usd
                ):
                    rejection_reason = "above_max_cost"
                elif (
                        max_latency_s is not None
                        and estimated_latency is not None
                        and estimated_latency > max_latency_s
                ):
                    rejection_reason = "above_max_latency"

            allowed = rejection_reason is None

            risk_adjusted_loss = None
            loss_components: dict[str, float] = {}

            if allowed:
                if thompson_sampling:
                    rng = self._thompson_rng(
                        selection_id=selection_id,
                        model_id=candidate.model_id,
                        version=candidate.version,
                        purpose=evidence_key or purpose,
                    )

                    # One posterior draw per arm / selection decision.
                    sampled_p = max(0.001, rng.betavariate(alpha, beta))

                    # Expected cumulative loss if retrying until success:
                    # attempts cost L/p; failures incur penalty (1-p)/p.
                    sampled_loss = (
                        single_attempt_loss / sampled_p
                        + wrong_answer_penalty_usd * (1.0 - sampled_p) / sampled_p
                    )

                    risk_adjusted_loss = sampled_loss
                    loss_components = {
                        "thompson_sampled_success_probability": sampled_p,
                        "thompson_sampled_loss_usd": sampled_loss,
                        "single_attempt_cost_usd": cost,
                        "single_attempt_time_cost_usd": time_cost,
                        "single_attempt_loss_usd": single_attempt_loss,
                    }
                else:
                    risk_adjusted_loss, loss_components = self._risk_adjusted_loss(
                        model_id=candidate.model_id,
                        version=candidate.version,
                        purpose=purpose,
                        alpha=alpha,
                        beta=beta,
                        estimated_cost=estimated_cost,
                        estimated_latency=estimated_latency,
                        information_penalty_usd=information_penalty_usd,
                        quality_weight=quality_weight,
                        cost_weight=cost_weight,
                        latency_weight=latency_weight
                    )
                    
                score = -risk_adjusted_loss
            else:
                score = None

            components.update({
                "catalog_quality_prior": catalog_prior,
                "benchmark_quality_prior": benchmark_prior,
                "effective_quality_prior": effective_quality_prior,
                "historical_upvotes": upvotes,
                "historical_downvotes": downvotes,
                "historical_execution_failures": execution_failures,
                "quality_prior": candidate.quality_prior,
                "posterior_alpha": alpha,
                "posterior_beta": beta,
                "success_probability": success_probability,
                "estimated_cost": estimated_cost,
                "estimated_cost_source": cost_source,
                "estimated_latency": estimated_latency,
                "estimated_latency_source": latency_source,
                "baseline_cost": baseline_cost,
                "baseline_cost_source": baseline_cost_source,
                "historical_successes": successes,
                "historical_failures": failures,
                "value_of_time_usd_per_hour": self.value_of_time_usd_per_hour,
                "risk_aversion": self.risk_aversion,
                "probability_draws": self.probability_draws,
                "risk_adjusted_loss_usd": risk_adjusted_loss,
                "information_penalty_usd": information_penalty_usd,
                "information_penalty_reasons": information_penalty_reasons,
                "required_capabilities_effective": sorted(required),
                "catalog_quality_prior": catalog_prior,
                "benchmark_quality_prior": benchmark_prior,
                "benchmark_profile": benchmark_profile,
                "aa_match_kind": candidate.metadata.get("aa_match_kind"),
                "aa_match_confidence": candidate.metadata.get("aa_match_confidence"),
                "aa_source_slugs": candidate.metadata.get("aa_source_slugs"),
                **loss_components,
                "score": score,
            })

            rows.append(_ScoredCandidate(
                candidate=candidate,
                explanation=CandidateExplanation(
                    model_id=candidate.model_id,
                    version=candidate.version,
                    allowed=allowed,
                    rejection_reason=rejection_reason,
                    score=score,
                    components=components,
                ),
            ))

        # Deterministic ordering: allowed scored models first by score, then stable ids.
        rows.sort(
            key=lambda row: (
                not row.explanation.allowed,
                -(
                    row.explanation.score
                    if row.explanation.score is not None
                    else float("-inf")
                ),
                row.candidate.model_id,
                row.candidate.version,
            )
        )
        return rows

    @staticmethod
    def _estimate_latency(candidate, prompt_tokens, completion_tokens):
        tps = candidate.metadata.get("median_output_tokens_per_second")
        ttft = candidate.metadata.get("median_time_to_first_token_seconds")
        e2e = candidate.metadata.get("median_end_to_end_response_time_seconds")

        if tps and ttft:
            return float(ttft) + completion_tokens / max(float(tps), 1.0), "artificial_analysis_tps_ttft"
        if e2e:
            return float(e2e), "artificial_analysis_e2e"

        return 5.0, "default_latency"

    def _benchmark_values(
            self,
            candidate: ModelCandidate,
            profile: str,
    ) -> dict[str, float]:
        metadata = candidate.metadata
        wanted = set(self._TASK_METRICS.get(profile, self._TASK_METRICS["default"]))
        values: dict[str, float] = {}

        for benchmark in metadata.get("benchmarks", ()):
            if not isinstance(benchmark, Mapping):
                continue
            name, score = benchmark.get("name"), benchmark.get("score")
            if name in wanted and isinstance(score, (int, float)):
                values[str(name)] = float(score)

        # Preserve AA's domain-specific scores as comparable named measures.
        evaluations = metadata.get("evaluations", {})
        if isinstance(evaluations, Mapping):
            wanted_aa = self._TASK_AA_METRICS.get(
                profile,
                self._TASK_AA_METRICS["default"],
            )
            for name in wanted_aa:
                score = evaluations.get(name)
                if isinstance(score, (int, float)):
                    values[f"aa:{name}"] = float(score)

        return values

    def _benchmark_priors(
            self,
            candidates: Sequence[ModelCandidate],
            profile: str,
    ) -> dict[tuple[str, str], float | None]:
        """Rank models only against others currently in the inventory.

        Per-metric rank avoids incorrectly comparing, e.g., GPQA percentages
        directly to an Artificial Analysis domain index.
        """
        values = {
            (c.model_id, c.version): self._benchmark_values(c, profile)
            for c in candidates
        }
        all_metric_values: dict[str, list[float]] = defaultdict(list)

        for candidate_values in values.values():
            for metric, value in candidate_values.items():
                all_metric_values[metric].append(value)

        result: dict[tuple[str, str], float | None] = {}
        for key, candidate_values in values.items():
            ranks: list[float] = []
            for metric, value in candidate_values.items():
                population = sorted(all_metric_values[metric])
                if len(population) < 2:
                    continue

                # Smoothed empirical percentile; never gives absolute 0 or 1.
                below_or_equal = sum(x <= value for x in population)
                ranks.append((below_or_equal + 1) / (len(population) + 2))

            result[key] = (
                sum(sorted(ranks, reverse=True)[:3]) / min(3, len(ranks))
                if ranks else None
            )


        return result

    @staticmethod
    def _token_bucket(tokens: int | None) -> str:
        if tokens is None or tokens <= 0:
            return "unknown"
        return str(2 ** (tokens.bit_length() - 1))

    def _request_fingerprint(
            self,
            adapter: Any,
            *,
            prompt_tokens: int | None,
            completion_tokens: int | None,
    ) -> dict[str, Any]:
        base = {}
        if hasattr(adapter, "modelselect_request_metadata"):
            base = dict(adapter.modelselect_request_metadata())

        return {
            **base,
            "prompt_token_bucket": self._token_bucket(prompt_tokens),
            "completion_token_bucket": self._token_bucket(completion_tokens),
        }
    
    def _selection_fingerprint(
            self,
            adapter: Any,
            *,
            prompt_tokens: int,
            max_tokens: int | None,
    ) -> dict[str, Any]:
        request_settings = {}
        if hasattr(adapter, "modelselect_request_metadata"):
            request_settings = dict(adapter.modelselect_request_metadata())

        expected_output_cap = (
            max_tokens
            if max_tokens is not None
            else int(getattr(adapter, "default_max_tokens", 512))
        )

        return {
            **request_settings,
            "prompt_token_bucket": self._token_bucket(prompt_tokens),
            "output_cap_bucket": self._token_bucket(expected_output_cap),
        }


    @staticmethod
    def _same_fingerprint(
            trace: ModelCallTrace,
            expected: Mapping[str, Any],
    ) -> bool:
        actual = trace.metadata.get("request_fingerprint", {})
        return (
            isinstance(actual, Mapping)
            and all(actual.get(key) == value for key, value in expected.items())
        )
