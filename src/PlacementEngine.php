<?php

declare(strict_types=1);

namespace Valgorithms\Rigmesh\Placement;

use Valgorithms\Rigmesh\Protocol\Dto\PlacementVerdict;
use Valgorithms\Rigmesh\Protocol\Dto\WorkloadSpec;
use Valgorithms\Rigmesh\Protocol\Enum\Provenance;
use Valgorithms\Rigmesh\Protocol\Enum\VerdictKind;
use Valgorithms\Rigmesh\Protocol\HostDomain;

/**
 * Pure-math, zero-I/O placement decision engine comparing a candidate target against a local baseline.
 * Returns benefits, does_not_benefit, or unknown (staying local on unknown unless explicitly overridden).
 */
final class PlacementEngine
{
    public function __construct(
        private readonly PlacementPolicy $policy = new PlacementPolicy(),
    ) {
    }

    public function evaluate(WorkloadSpec $spec, CandidateMetrics $localBaseline, CandidateMetrics $candidate): PlacementVerdict
    {
        $localP50 = $localBaseline->totalP50Ms();
        $localP95 = $localBaseline->totalP95Ms();
        $candP50 = $candidate->totalP50Ms();
        $candP95 = $candidate->totalP95Ms();

        $hostGpuDelta = ($localBaseline->hostGpuPercent !== null && $candidate->hostGpuPercent !== null)
            ? round($candidate->hostGpuPercent - $localBaseline->hostGpuPercent, 2)
            : null;
        $hostCpuDelta = ($localBaseline->hostCpuPercent !== null && $candidate->hostCpuPercent !== null)
            ? round($candidate->hostCpuPercent - $localBaseline->hostCpuPercent, 2)
            : null;
        $sameHostDomain = HostDomain::same($localBaseline->hostDomain, $candidate->hostDomain);

        $measurements = [
            'local_p50_ms' => round($localP50, 2),
            'local_p95_ms' => round($localP95, 2),
            'candidate_p50_ms' => round($candP50, 2),
            'candidate_p95_ms' => round($candP95, 2),
            'serialize_ms' => round($candidate->serializeMs, 2),
            'wire_rtt_p95_ms' => round($candidate->wireRttP95Ms, 2),
            'compute_p95_ms' => round($candidate->computeP95Ms, 2),
            'deserialize_ms' => round($candidate->deserializeMs, 2),
            'jitter_ms' => round($candidate->jitterMs, 2),
            'miss_rate' => round($candidate->missRate, 4),
            'cold_start_ms' => round($candidate->coldStartMs, 2),
            'host_gpu_delta' => $hostGpuDelta,
            'host_cpu_delta' => $hostCpuDelta,
            'same_host_domain' => $sameHostDomain,
            'sample_count' => $candidate->sampleCount,
        ];

        $overrideStayLocal = $this->policy->overrideStayLocalOnUnknown ? false : null;

        if ($candidate->provenance === Provenance::Untested || $localBaseline->provenance === Provenance::Untested) {
            return new PlacementVerdict(
                verdict: VerdictKind::Unknown,
                reason: 'Target or baseline has not been benchmarked yet (untested).',
                targetDeviceId: $candidate->targetDeviceId,
                targetPeerId: $candidate->targetPeerId,
                measurements: $measurements,
                provenance: Provenance::Untested,
                overrideStayLocalOnUnknown: $overrideStayLocal,
            );
        }

        if ($candidate->sampleCount < $this->policy->minSamples || $localBaseline->sampleCount < $this->policy->minSamples) {
            return new PlacementVerdict(
                verdict: VerdictKind::Unknown,
                reason: "Insufficient samples (need at least {$this->policy->minSamples} for both baseline and candidate).",
                targetDeviceId: $candidate->targetDeviceId,
                targetPeerId: $candidate->targetPeerId,
                measurements: $measurements,
                provenance: $candidate->provenance,
                overrideStayLocalOnUnknown: $overrideStayLocal,
            );
        }

        if ($candidate->accuracyPassed === false) {
            return new PlacementVerdict(
                verdict: VerdictKind::DoesNotBenefit,
                reason: 'Candidate failed accuracy verification against CPU reference.',
                targetDeviceId: $candidate->targetDeviceId,
                targetPeerId: $candidate->targetPeerId,
                measurements: $measurements,
                provenance: $candidate->provenance,
            );
        }

        if ($spec->accuracyTolerance !== null && $candidate->accuracyPassed === null) {
            return new PlacementVerdict(
                verdict: VerdictKind::Unknown,
                reason: 'Workload requires accuracy verification, but no accuracy check result is available.',
                targetDeviceId: $candidate->targetDeviceId,
                targetPeerId: $candidate->targetPeerId,
                measurements: $measurements,
                provenance: $candidate->provenance,
                overrideStayLocalOnUnknown: $overrideStayLocal,
            );
        }

        if ($candP95 > $spec->maxP95Ms) {
            return new PlacementVerdict(
                verdict: VerdictKind::DoesNotBenefit,
                reason: sprintf('Candidate p95 (%.2f ms) exceeds SLO limit (%.2f ms).', $candP95, $spec->maxP95Ms),
                targetDeviceId: $candidate->targetDeviceId,
                targetPeerId: $candidate->targetPeerId,
                measurements: $measurements,
                provenance: $candidate->provenance,
            );
        }

        if ($candidate->missRate > $spec->maxMissRate) {
            return new PlacementVerdict(
                verdict: VerdictKind::DoesNotBenefit,
                reason: sprintf('Candidate deadline miss rate (%.2f%%) exceeds SLO limit (%.2f%%).', $candidate->missRate * 100.0, $spec->maxMissRate * 100.0),
                targetDeviceId: $candidate->targetDeviceId,
                targetPeerId: $candidate->targetPeerId,
                measurements: $measurements,
                provenance: $candidate->provenance,
            );
        }

        // 1. Direct latency improvement
        if ($localP95 > 0.0 && $candP95 <= $localP95 * (1.0 - $this->policy->minLatencyImprovementRatio)) {
            $pct = round((1.0 - $candP95 / $localP95) * 100.0, 1);

            return new PlacementVerdict(
                verdict: VerdictKind::Benefits,
                reason: sprintf('Candidate improves p95 latency by %.1f%% (%.2f ms vs %.2f ms local).', $pct, $candP95, $localP95),
                targetDeviceId: $candidate->targetDeviceId,
                targetPeerId: $candidate->targetPeerId,
                measurements: $measurements,
                provenance: $candidate->provenance,
            );
        }

        // 2. Host contention relief while staying within SLO
        $gpuContended = ($candidate->localContentionGpuPercent ?? $localBaseline->localContentionGpuPercent ?? 0.0) >= $this->policy->contentionGpuThreshold;
        $cpuContended = ($candidate->localContentionCpuPercent ?? $localBaseline->localContentionCpuPercent ?? 0.0) >= $this->policy->contentionCpuThreshold;

        if (($gpuContended || $cpuContended) && $sameHostDomain && !$this->policy->allowSameHostContentionRelief) {
            return new PlacementVerdict(
                verdict: VerdictKind::DoesNotBenefit,
                reason: 'Candidate shares physical host_domain with the local node and cannot relieve physical host contention.',
                targetDeviceId: $candidate->targetDeviceId,
                targetPeerId: $candidate->targetPeerId,
                measurements: $measurements,
                provenance: $candidate->provenance,
            );
        }

        if ($gpuContended) {
            if ($localBaseline->hostGpuPercent === null || $candidate->hostGpuPercent === null) {
                return new PlacementVerdict(
                    verdict: VerdictKind::Unknown,
                    reason: 'Local GPU is contended, but host GPU impact telemetry is missing.',
                    targetDeviceId: $candidate->targetDeviceId,
                    targetPeerId: $candidate->targetPeerId,
                    measurements: $measurements,
                    provenance: $candidate->provenance,
                    overrideStayLocalOnUnknown: $overrideStayLocal,
                );
            }
            if ($localBaseline->hostGpuPercent > 0.0 &&
                $candidate->hostGpuPercent <= $localBaseline->hostGpuPercent * (1.0 - $this->policy->minContentionReliefRatio)) {
                return new PlacementVerdict(
                    verdict: VerdictKind::Benefits,
                    reason: sprintf(
                        'Relieves contended local GPU (%.1f%% -> %.1f%%) while staying within %.2f ms SLO.',
                        $localBaseline->hostGpuPercent,
                        $candidate->hostGpuPercent,
                        $spec->maxP95Ms
                    ),
                    targetDeviceId: $candidate->targetDeviceId,
                    targetPeerId: $candidate->targetPeerId,
                    measurements: $measurements,
                    provenance: $candidate->provenance,
                );
            }
        }

        if ($cpuContended && $localBaseline->hostCpuPercent !== null && $candidate->hostCpuPercent !== null) {
            if ($localBaseline->hostCpuPercent > 0.0 &&
                $candidate->hostCpuPercent <= $localBaseline->hostCpuPercent * (1.0 - $this->policy->minContentionReliefRatio)) {
                return new PlacementVerdict(
                    verdict: VerdictKind::Benefits,
                    reason: sprintf(
                        'Relieves contended local CPU (%.1f%% -> %.1f%%) while staying within %.2f ms SLO.',
                        $localBaseline->hostCpuPercent,
                        $candidate->hostCpuPercent,
                        $spec->maxP95Ms
                    ),
                    targetDeviceId: $candidate->targetDeviceId,
                    targetPeerId: $candidate->targetPeerId,
                    measurements: $measurements,
                    provenance: $candidate->provenance,
                );
            }
        }

        return new PlacementVerdict(
            verdict: VerdictKind::DoesNotBenefit,
            reason: sprintf('Candidate (%.2f ms p95) does not sufficiently beat local baseline (%.2f ms p95) or relieve contended resources.', $candP95, $localP95),
            targetDeviceId: $candidate->targetDeviceId,
            targetPeerId: $candidate->targetPeerId,
            measurements: $measurements,
            provenance: $candidate->provenance,
        );
    }

    /**
     * Evaluate multiple candidates and return the best beneficial verdict, or the first fallback verdict.
     *
     * @param list<CandidateMetrics> $candidates
     */
    public function chooseBest(WorkloadSpec $spec, CandidateMetrics $localBaseline, array $candidates): PlacementVerdict
    {
        $beneficial = [];
        $fallback = null;

        foreach ($candidates as $candidate) {
            $verdict = $this->evaluate($spec, $localBaseline, $candidate);
            if ($fallback === null) {
                $fallback = $verdict;
            }
            if ($verdict->verdict === VerdictKind::Benefits) {
                $beneficial[] = $verdict;
            }
        }

        if ($beneficial !== []) {
            usort(
                $beneficial,
                static fn (PlacementVerdict $a, PlacementVerdict $b): int =>
                    ((float) ($a->measurements['candidate_p95_ms'] ?? INF)) <=> ((float) ($b->measurements['candidate_p95_ms'] ?? INF))
            );

            return $beneficial[0];
        }

        return $fallback ?? new PlacementVerdict(
            verdict: VerdictKind::Unknown,
            reason: 'No candidate targets evaluated.',
            provenance: Provenance::Untested,
            overrideStayLocalOnUnknown: $this->policy->overrideStayLocalOnUnknown ? false : null,
        );
    }
}
