<?php

declare(strict_types=1);

namespace Valgorithms\Rigmesh\Placement;

use Valgorithms\Rigmesh\Protocol\Dto\PlacementVerdict;
use Valgorithms\Rigmesh\Protocol\Dto\WorkloadSpec;
use Valgorithms\Rigmesh\Protocol\Enum\Provenance;
use Valgorithms\Rigmesh\Protocol\Enum\VerdictKind;
use Valgorithms\Rigmesh\Protocol\HostDomain;

/**
 * Pure zero-I/O advisor deciding whether remote OpenCL/CUDA/HIP compute offload
 * beats local CPU/iGPU execution given command-queue batching mode and FAH contention.
 */
final class ComputePlacementAdvisor
{
    private readonly PlacementEngine $engine;

    public function __construct(
        private readonly PlacementPolicy $policy = new PlacementPolicy(),
        ?PlacementEngine $engine = null,
    ) {
        $this->engine = $engine ?? new PlacementEngine($this->policy);
    }

    public function evaluateComputeOffload(
        WorkloadSpec $spec,
        CandidateMetrics $localCpuOrIgpu,
        CandidateMetrics $remoteCompute,
        int $queuedOpsPerStep = 1,
        bool $asyncPipelined = true,
        ?FahContentionState $fahState = null,
    ): PlacementVerdict {
        $validationError = $this->validateInputs($spec, $localCpuOrIgpu, $remoteCompute, $queuedOpsPerStep, $fahState);
        if ($validationError !== null) {
            return new PlacementVerdict(
                verdict: VerdictKind::Unknown,
                reason: $validationError,
                targetDeviceId: $remoteCompute->targetDeviceId,
                targetPeerId: $remoteCompute->targetPeerId,
                measurements: [
                    'queued_ops_per_step' => $queuedOpsPerStep,
                    'async_pipelined' => $asyncPipelined,
                    'sample_count' => $remoteCompute->sampleCount,
                    'invalid_metrics' => true,
                ],
                provenance: Provenance::Untested,
                overrideStayLocalOnUnknown: null,
            );
        }

        $ops = $queuedOpsPerStep;
        $isRemote = $remoteCompute->isRemote
            || $remoteCompute->targetPeerId !== null
            || $remoteCompute->wireRttP95Ms > 0.0
            || $remoteCompute->wireRttP50Ms > 0.0;

        $effectiveWireRttP50 = (!$asyncPipelined && $ops > 1 && $isRemote)
            ? $remoteCompute->wireRttP50Ms * $ops
            : $remoteCompute->wireRttP50Ms;
        $effectiveWireRttP95 = (!$asyncPipelined && $ops > 1 && $isRemote)
            ? $remoteCompute->wireRttP95Ms * $ops
            : $remoteCompute->wireRttP95Ms;

        $fahContended = $fahState !== null && (
            $fahState->isContending
            || ($fahState->foldingActive && ($fahState->gpuUtilizationPct ?? 0.0) >= $this->policy->contentionGpuThreshold)
        );
        $sameHostDomain = HostDomain::same($localCpuOrIgpu->hostDomain, $remoteCompute->hostDomain);

        $effectiveLocal = $localCpuOrIgpu;
        $effectiveRemote = new CandidateMetrics(
            targetDeviceId: $remoteCompute->targetDeviceId,
            targetPeerId: $remoteCompute->targetPeerId,
            isRemote: $remoteCompute->isRemote,
            sampleCount: $remoteCompute->sampleCount,
            accuracyPassed: $remoteCompute->accuracyPassed,
            coldStartMs: $remoteCompute->coldStartMs,
            serializeMs: $remoteCompute->serializeMs,
            wireRttP50Ms: $effectiveWireRttP50,
            wireRttP95Ms: $effectiveWireRttP95,
            remoteQueueMs: $remoteCompute->remoteQueueMs,
            computeP50Ms: $remoteCompute->computeP50Ms,
            computeP95Ms: $remoteCompute->computeP95Ms,
            deserializeMs: $remoteCompute->deserializeMs,
            jitterMs: $remoteCompute->jitterMs,
            missRate: $remoteCompute->missRate,
            hostCpuPercent: $remoteCompute->hostCpuPercent,
            hostGpuPercent: $remoteCompute->hostGpuPercent ?? ($fahContended && $isRemote && !$sameHostDomain ? 0.0 : null),
            localContentionGpuPercent: $fahContended
                ? max(
                    $remoteCompute->localContentionGpuPercent ?? 0.0,
                    $localCpuOrIgpu->localContentionGpuPercent ?? 0.0,
                    $fahState->gpuUtilizationPct ?? 0.0,
                    $this->policy->contentionGpuThreshold,
                )
                : $remoteCompute->localContentionGpuPercent,
            localContentionCpuPercent: $remoteCompute->localContentionCpuPercent,
            remoteOnBattery: $remoteCompute->remoteOnBattery,
            remoteBatteryPercent: $remoteCompute->remoteBatteryPercent,
            provenance: $remoteCompute->provenance,
            hostDomain: $remoteCompute->hostDomain,
        );

        if ($fahContended && $effectiveLocal->hostGpuPercent === null) {
            $effectiveLocal = new CandidateMetrics(
                targetDeviceId: $localCpuOrIgpu->targetDeviceId,
                targetPeerId: $localCpuOrIgpu->targetPeerId,
                isRemote: $localCpuOrIgpu->isRemote,
                sampleCount: $localCpuOrIgpu->sampleCount,
                accuracyPassed: $localCpuOrIgpu->accuracyPassed,
                coldStartMs: $localCpuOrIgpu->coldStartMs,
                serializeMs: $localCpuOrIgpu->serializeMs,
                wireRttP50Ms: $localCpuOrIgpu->wireRttP50Ms,
                wireRttP95Ms: $localCpuOrIgpu->wireRttP95Ms,
                remoteQueueMs: $localCpuOrIgpu->remoteQueueMs,
                computeP50Ms: $localCpuOrIgpu->computeP50Ms,
                computeP95Ms: $localCpuOrIgpu->computeP95Ms,
                deserializeMs: $localCpuOrIgpu->deserializeMs,
                jitterMs: $localCpuOrIgpu->jitterMs,
                missRate: $localCpuOrIgpu->missRate,
                hostCpuPercent: $localCpuOrIgpu->hostCpuPercent,
                hostGpuPercent: max($fahState->gpuUtilizationPct ?? 0.0, $this->policy->contentionGpuThreshold),
                localContentionGpuPercent: max(
                    $localCpuOrIgpu->localContentionGpuPercent ?? 0.0,
                    $fahState->gpuUtilizationPct ?? 0.0,
                    $this->policy->contentionGpuThreshold,
                ),
                localContentionCpuPercent: $localCpuOrIgpu->localContentionCpuPercent,
                remoteOnBattery: $localCpuOrIgpu->remoteOnBattery,
                remoteBatteryPercent: $localCpuOrIgpu->remoteBatteryPercent,
                provenance: $localCpuOrIgpu->provenance,
                hostDomain: $localCpuOrIgpu->hostDomain,
            );
        }

        $verdict = $this->engine->evaluate($spec, $effectiveLocal, $effectiveRemote);

        $transportOverheadMs = $effectiveRemote->serializeMs + $effectiveRemote->wireRttP95Ms + $effectiveRemote->deserializeMs;
        $localP95 = $effectiveLocal->totalP95Ms();

        $measurements = array_merge($verdict->measurements, [
            'queued_ops_per_step' => $ops,
            'async_pipelined' => $asyncPipelined,
            'transport_overhead_ms' => round($transportOverheadMs, 2),
            'effective_wire_rtt_p95_ms' => round($effectiveWireRttP95, 2),
            'fah_contending' => $fahContended,
            'same_host_domain' => $sameHostDomain,
        ]);

        if (
            $verdict->verdict === VerdictKind::Benefits
            && $isRemote
            && $localP95 > 0.0
            && $transportOverheadMs >= $localP95
        ) {
            return new PlacementVerdict(
                verdict: VerdictKind::DoesNotBenefit,
                reason: sprintf(
                    'Remote transport overhead (%.2f ms = serialize + wire RTT + deserialize) meets or exceeds local baseline p95 (%.2f ms).',
                    $transportOverheadMs,
                    $localP95,
                ),
                targetDeviceId: $verdict->targetDeviceId,
                targetPeerId: $verdict->targetPeerId,
                measurements: $measurements,
                provenance: $verdict->provenance,
            );
        }

        $overrideStayLocalOnUnknown = $verdict->verdict === VerdictKind::Unknown
            ? ($verdict->stayLocal ? null : false)
            : null;

        return new PlacementVerdict(
            verdict: $verdict->verdict,
            reason: $verdict->reason,
            targetDeviceId: $verdict->targetDeviceId,
            targetPeerId: $verdict->targetPeerId,
            measurements: $measurements,
            provenance: $verdict->provenance,
            overrideStayLocalOnUnknown: $overrideStayLocalOnUnknown,
        );
    }

    private function validateInputs(
        WorkloadSpec $spec,
        CandidateMetrics $local,
        CandidateMetrics $remote,
        int $queuedOpsPerStep,
        ?FahContentionState $fahState,
    ): ?string {
        if ($queuedOpsPerStep < 1) {
            return sprintf('Invalid queuedOpsPerStep (%d): must be >= 1.', $queuedOpsPerStep);
        }

        if (!is_finite($spec->maxP95Ms) || $spec->maxP95Ms < 0.0) {
            return 'Invalid workload maxP95Ms: must be finite and >= 0.0.';
        }

        if (!is_finite($spec->maxMissRate) || $spec->maxMissRate < 0.0 || $spec->maxMissRate > 1.0) {
            return 'Invalid workload maxMissRate: must be finite and within [0.0, 1.0].';
        }

        $localErr = $this->validateCandidateMetrics('local', $local);
        if ($localErr !== null) {
            return $localErr;
        }

        $remoteErr = $this->validateCandidateMetrics('remote', $remote);
        if ($remoteErr !== null) {
            return $remoteErr;
        }

        if ($fahState !== null) {
            if ($fahState->gpuUtilizationPct !== null && (!is_finite($fahState->gpuUtilizationPct) || $fahState->gpuUtilizationPct < 0.0)) {
                return 'Invalid FAH gpuUtilizationPct: must be finite and >= 0.0.';
            }
            if ($fahState->thermalCelsius !== null && !is_finite($fahState->thermalCelsius)) {
                return 'Invalid FAH thermalCelsius: must be finite.';
            }
            if (($fahState->vramUsedMb !== null && $fahState->vramUsedMb < 0)
                || ($fahState->vramTotalMb !== null && $fahState->vramTotalMb < 0)
            ) {
                return 'Invalid FAH VRAM metrics: must be >= 0.';
            }
            if (!is_finite($fahState->totalPpd) || $fahState->totalPpd < 0.0) {
                return 'Invalid FAH totalPpd: must be finite and >= 0.0.';
            }
        }

        return null;
    }

    private function validateCandidateMetrics(string $role, CandidateMetrics $metrics): ?string
    {
        if ($metrics->sampleCount < 0) {
            return sprintf('Invalid %s sampleCount (%d): must be >= 0.', $role, $metrics->sampleCount);
        }

        $nonNegativeFloats = [
            'coldStartMs' => $metrics->coldStartMs,
            'serializeMs' => $metrics->serializeMs,
            'wireRttP50Ms' => $metrics->wireRttP50Ms,
            'wireRttP95Ms' => $metrics->wireRttP95Ms,
            'remoteQueueMs' => $metrics->remoteQueueMs,
            'computeP50Ms' => $metrics->computeP50Ms,
            'computeP95Ms' => $metrics->computeP95Ms,
            'deserializeMs' => $metrics->deserializeMs,
            'jitterMs' => $metrics->jitterMs,
        ];

        foreach ($nonNegativeFloats as $field => $value) {
            if (!is_finite($value) || $value < 0.0) {
                return sprintf('Invalid %s metric %s: must be finite and >= 0.0.', $role, $field);
            }
        }

        if (!is_finite($metrics->missRate) || $metrics->missRate < 0.0 || $metrics->missRate > 1.0) {
            return sprintf('Invalid %s metric missRate: must be finite and within [0.0, 1.0].', $role);
        }

        $nullablePercentages = [
            'hostCpuPercent' => $metrics->hostCpuPercent,
            'hostGpuPercent' => $metrics->hostGpuPercent,
            'localContentionGpuPercent' => $metrics->localContentionGpuPercent,
            'localContentionCpuPercent' => $metrics->localContentionCpuPercent,
        ];

        foreach ($nullablePercentages as $field => $value) {
            if ($value !== null && (!is_finite($value) || $value < 0.0)) {
                return sprintf('Invalid %s metric %s: must be finite and >= 0.0.', $role, $field);
            }
        }

        $totalP50 = $metrics->totalP50Ms();
        $totalP95 = $metrics->totalP95Ms();
        if (!is_finite($totalP50) || $totalP50 < 0.0 || !is_finite($totalP95) || $totalP95 < 0.0) {
            return sprintf('Invalid %s total latency: must be finite and >= 0.0.', $role);
        }

        return null;
    }
}
