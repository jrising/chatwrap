from __future__ import annotations

import math, random, time, uuid, hashlib
from dataclasses import dataclass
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

    def __init__(
            self,
            *,
            inventory: ModelsDevInventory,
            evidence_store: ModelEvidenceStore,
            thompson_seed: int | None = 0,
            quality_prior_strength: float = 20.0,
            value_of_time_usd_per_hour: float = 10.0,
            risk_aversion: float = 1.0,
            probability_draws: int = 64,
            wrong_answer_penalty_seconds: float = 30.0,
            unknown_input_cost_per_million_tokens: float = 25.0,
            unknown_output_cost_per_million_tokens: float = 100.0,
            missing_cost_penalty_usd: float = 0.5,
            adapter_cost_penalty_usd: float = 0.3,
            missing_latency_penalty_usd: float = 0.01,
            missing_quality_penalty_usd: float = 0.03,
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
    ) -> tuple[float, dict[str, float]]:
        cost = float(estimated_cost or 0.0)
        latency = float(estimated_latency or 0.0)
        
        time_cost = (
            self.value_of_time_usd_per_hour
            * latency
            / 3600.0
        )

        wrong_answer_penalty_usd = (
            self.value_of_time_usd_per_hour
            * self.wrong_answer_penalty_seconds
            / 3600.0
        )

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
            self, *, response_id: str, resolved: ResolvedModel, purpose: str,
            prompt_tokens: int | None,
    ) -> ModelCallTrace:
        trace = ModelCallTrace(
            id=str(uuid.uuid4()),
            response_id=response_id,
            model_id=resolved.model_id,
            model_version=resolved.version,
            purpose=purpose,
            started_at=time.time(),
            status="running",
            prompt_tokens=prompt_tokens,
            estimated_cost_usd=resolved.estimated_cost_usd,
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
    ) -> list[_ScoredCandidate]:
        prompt_tokens = max(1, len(str(messages)) // 4)
        completion_tokens = max_tokens or 512
        required = set(required_capabilities)

        rng = random.Random(self.thompson_seed)

        rows: list[_ScoredCandidate] = []

        for candidate in self.inventory.list_models():
            components: dict[str, Any] = {
                "prompt_tokens": prompt_tokens,
                "completion_tokens": completion_tokens,
                "quality_prior": candidate.quality_prior,
                "capabilities_considered": sorted(required),
            }

            information_penalty_usd = 0.0
            information_penalty_reasons: list[str] = []
            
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
                elif min_quality is not None and (candidate.quality_prior or 0.0) < min_quality:
                    rejection_reason = "below_min_quality"

            traces = self.evidence_store.model_call_traces_for_model(
                candidate.model_id,
                candidate.version,
                purpose,
            )

            successes = sum(trace.status == "completed" for trace in traces)
            failures = sum(trace.status == "failed" for trace in traces)

            alpha, beta, success_probability = self._posterior_beta(
                quality_prior=candidate.quality_prior,
                successes=successes,
                failures=failures,
            )
            
            latencies = [
                trace.latency_s
                for trace in traces
                if trace.latency_s is not None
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
                risk_adjusted_loss, loss_components = self._risk_adjusted_loss(
                    model_id=candidate.model_id,
                    version=candidate.version,
                    purpose=purpose,
                    alpha=alpha,
                    beta=beta,
                    estimated_cost=estimated_cost,
                    estimated_latency=estimated_latency,
                    information_penalty_usd=information_penalty_usd
                )
                score = -risk_adjusted_loss
            else:
                score = None

            components.update({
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
