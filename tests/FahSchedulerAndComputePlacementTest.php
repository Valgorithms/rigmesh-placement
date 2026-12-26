<?php

declare(strict_types=1);

namespace Valgorithms\Rigmesh\Placement\Tests;

use PHPUnit\Framework\TestCase;
use Valgorithms\Rigmesh\Placement\CandidateMetrics;
use Valgorithms\Rigmesh\Placement\ComputePlacementAdvisor;
use Valgorithms\Rigmesh\Placement\FahContentionScheduler;
use Valgorithms\Rigmesh\Placement\FahContentionState;
use Valgorithms\Rigmesh\Placement\FahSchedulerPolicy;
use Valgorithms\Rigmesh\Placement\PlacementPolicy;
use Valgorithms\Rigmesh\Protocol\Dto\WorkloadSpec;
use Valgorithms\Rigmesh\Protocol\Enum\Provenance;
use Valgorithms\Rigmesh\Protocol\Enum\VerdictKind;

final class FahSchedulerAndComputePlacementTest extends TestCase
{
    public function testFahContentionStateRoundTripAndClamping(): void
    {
        $state = new FahContentionState(
            isContending: true,
            foldingActive: true,
            gpuUtilizationPct: 94.5,
            vramUsedMb: 4096,
            vramTotalMb: 12288,
            thermalCelsius: 79.2,
            activeUnitCount: 2,
            totalPpd: 2_450_000.0,
        );

        $array = $state->toArray();
        $rehydrated = FahContentionState::fromArray($array);

        self::assertSame($array, $rehydrated->toArray());
        self::assertTrue($rehydrated->isContending);
        self::assertTrue($rehydrated->foldingActive);
        self::assertSame(94.5, $rehydrated->gpuUtilizationPct);
        self::assertSame(4096, $rehydrated->vramUsedMb);
        self::assertSame(12288, $rehydrated->vramTotalMb);
        self::assertSame(79.2, $rehydrated->thermalCelsius);
        self::assertSame(2, $rehydrated->activeUnitCount);
        self::assertSame(2_450_000.0, $rehydrated->totalPpd);

        $defaults = FahContentionState::fromArray(['active_unit_count' => -3, 'total_ppd' => -10.0]);
        self::assertFalse($defaults->isContending);
        self::assertNull($defaults->gpuUtilizationPct);
        self::assertSame(0, $defaults->activeUnitCount);
        self::assertSame(0.0, $defaults->totalPpd);
    }

    public function testComputePlacementAdvisorAsyncPipelinedWinsWhileSyncHeavyLoopLoses(): void
    {
        $advisor = new ComputePlacementAdvisor();
        $spec = new WorkloadSpec('opencl.openmm_step', maxP95Ms: 30.0, maxMissRate: 0.02);

        $localCpu = new CandidateMetrics(
            targetDeviceId: 'CPU.0',
            isRemote: false,
            sampleCount: 20,
            accuracyPassed: true,
            computeP50Ms: 20.0,
            computeP95Ms: 24.0,
            provenance: Provenance::Measured,
        );

        $remoteOpenCl = new CandidateMetrics(
            targetDeviceId: 'OpenCL.0',
            targetPeerId: 'gpu-node-1',
            isRemote: true,
            sampleCount: 20,
            accuracyPassed: true,
            serializeMs: 0.8,
            wireRttP50Ms: 1.5,
            wireRttP95Ms: 2.2,
            computeP50Ms: 5.5,
            computeP95Ms: 7.0,
            deserializeMs: 0.6,
            missRate: 0.002,
            provenance: Provenance::Measured,
        );

        // Positive: async pipelined batches 16 ops into 1 wire round-trip (10.6 ms vs 24.0 ms local)
        $asyncVerdict = $advisor->evaluateComputeOffload(
            $spec,
            $localCpu,
            $remoteOpenCl,
            queuedOpsPerStep: 16,
            asyncPipelined: true,
        );
        self::assertSame(VerdictKind::Benefits, $asyncVerdict->verdict);
        self::assertFalse($asyncVerdict->stayLocal);
        self::assertTrue($asyncVerdict->measurements['async_pipelined']);
        self::assertSame(16, $asyncVerdict->measurements['queued_ops_per_step']);
        self::assertSame(2.2, $asyncVerdict->measurements['effective_wire_rtt_p95_ms']);

        // Negative: sync-heavy loop pays 16 * 2.2 ms = 35.2 ms wire RTT, exceeding localP95 & SLO
        $syncVerdict = $advisor->evaluateComputeOffload(
            $spec,
            $localCpu,
            $remoteOpenCl,
            queuedOpsPerStep: 16,
            asyncPipelined: false,
        );
        self::assertSame(VerdictKind::DoesNotBenefit, $syncVerdict->verdict);
        self::assertTrue($syncVerdict->stayLocal);
        self::assertFalse($syncVerdict->measurements['async_pipelined']);
        self::assertSame(35.2, $syncVerdict->measurements['effective_wire_rtt_p95_ms']);
    }

    public function testComputePlacementAdvisorOffloadsUnderFahContention(): void
    {
        $advisor = new ComputePlacementAdvisor();
        $spec = new WorkloadSpec('opencl.compute_step', maxP95Ms: 30.0, maxMissRate: 0.02);

        $localIgpu = new CandidateMetrics(
            targetDeviceId: 'GPU.0',
            isRemote: false,
            sampleCount: 15,
            accuracyPassed: true,
            computeP50Ms: 12.0,
            computeP95Ms: 14.0,
            provenance: Provenance::Measured,
        );

        // Remote p95 = 0.8 + 3.0 + 10.0 + 0.7 = 14.5 ms (does NOT beat 14.0 ms by 10% on latency alone)
        $remoteCompute = new CandidateMetrics(
            targetDeviceId: 'CUDA.0',
            targetPeerId: 'render-peer',
            isRemote: true,
            sampleCount: 15,
            accuracyPassed: true,
            serializeMs: 0.8,
            wireRttP50Ms: 2.0,
            wireRttP95Ms: 3.0,
            computeP50Ms: 8.5,
            computeP95Ms: 10.0,
            deserializeMs: 0.7,
            missRate: 0.005,
            provenance: Provenance::Measured,
        );

        $idleVerdict = $advisor->evaluateComputeOffload($spec, $localIgpu, $remoteCompute, queuedOpsPerStep: 8, asyncPipelined: true);
        self::assertSame(VerdictKind::DoesNotBenefit, $idleVerdict->verdict);
        self::assertTrue($idleVerdict->stayLocal);

        $fahContended = new FahContentionState(
            isContending: true,
            foldingActive: true,
            gpuUtilizationPct: 96.0,
            vramUsedMb: 5120,
            vramTotalMb: 12288,
            thermalCelsius: 80.0,
            activeUnitCount: 1,
            totalPpd: 1_800_000.0,
        );

        $contendedVerdict = $advisor->evaluateComputeOffload(
            $spec,
            $localIgpu,
            $remoteCompute,
            queuedOpsPerStep: 8,
            asyncPipelined: true,
            fahState: $fahContended,
        );
        self::assertSame(VerdictKind::Benefits, $contendedVerdict->verdict);
        self::assertFalse($contendedVerdict->stayLocal);
        self::assertTrue($contendedVerdict->measurements['fah_contending']);
    }

    public function testComputePlacementAdvisorNegativeCasesSmallKernelSlowLinkAndUnknown(): void
    {
        $advisor = new ComputePlacementAdvisor();
        $spec = new WorkloadSpec('opencl.micro_kernel', maxP95Ms: 30.0, maxMissRate: 0.02);

        // 1. Small/fast local kernel where serialize + wireRtt + deserialize >= localP95 (even with FAH contention)
        $fastLocal = new CandidateMetrics(
            targetDeviceId: 'iGPU.0',
            isRemote: false,
            sampleCount: 15,
            accuracyPassed: true,
            computeP50Ms: 1.5,
            computeP95Ms: 2.0,
            provenance: Provenance::Measured,
        );
        $remoteOverheadExceedsLocal = new CandidateMetrics(
            targetDeviceId: 'OpenCL.0',
            targetPeerId: 'peer-1',
            isRemote: true,
            sampleCount: 15,
            accuracyPassed: true,
            serializeMs: 0.7,
            wireRttP50Ms: 1.2,
            wireRttP95Ms: 1.8,
            computeP50Ms: 0.3,
            computeP95Ms: 0.4,
            deserializeMs: 0.5, // transport overhead = 3.0 ms >= 2.0 ms localP95
            missRate: 0.0,
            provenance: Provenance::Measured,
        );

        $smallKernelVerdict = $advisor->evaluateComputeOffload(
            $spec,
            $fastLocal,
            $remoteOverheadExceedsLocal,
            queuedOpsPerStep: 4,
            asyncPipelined: true,
            fahState: new FahContentionState(isContending: true, foldingActive: true, gpuUtilizationPct: 90.0),
        );
        self::assertSame(VerdictKind::DoesNotBenefit, $smallKernelVerdict->verdict);
        self::assertTrue($smallKernelVerdict->stayLocal);
        self::assertStringContainsString('transport overhead', $smallKernelVerdict->reason);

        // 2. Slow/jittery link (high missRate > maxMissRate)
        $normalLocal = new CandidateMetrics(
            targetDeviceId: 'CPU.0',
            isRemote: false,
            sampleCount: 15,
            accuracyPassed: true,
            computeP50Ms: 18.0,
            computeP95Ms: 22.0,
            provenance: Provenance::Measured,
        );
        $bluetoothPanLink = new CandidateMetrics(
            targetDeviceId: 'OpenCL.0',
            targetPeerId: 'phone-pan',
            isRemote: true,
            sampleCount: 15,
            accuracyPassed: true,
            serializeMs: 0.5,
            wireRttP50Ms: 3.0,
            wireRttP95Ms: 5.0,
            computeP50Ms: 4.0,
            computeP95Ms: 5.0,
            deserializeMs: 0.5,
            jitterMs: 9.0,
            missRate: 0.08, // exceeds 0.02 SLO
            provenance: Provenance::Measured,
        );
        $slowLinkVerdict = $advisor->evaluateComputeOffload($spec, $normalLocal, $bluetoothPanLink);
        self::assertSame(VerdictKind::DoesNotBenefit, $slowLinkVerdict->verdict);
        self::assertTrue($slowLinkVerdict->stayLocal);

        // 3. Untested provenance & insufficient samples -> Unknown (stayLocal = true by default)
        $untestedRemote = new CandidateMetrics(
            targetDeviceId: 'OpenCL.0',
            targetPeerId: 'new-peer',
            isRemote: true,
            sampleCount: 20,
            computeP95Ms: 3.0,
            provenance: Provenance::Untested,
        );
        $untestedVerdict = $advisor->evaluateComputeOffload($spec, $normalLocal, $untestedRemote);
        self::assertSame(VerdictKind::Unknown, $untestedVerdict->verdict);
        self::assertTrue($untestedVerdict->stayLocal);

        $lowSampleRemote = new CandidateMetrics(
            targetDeviceId: 'OpenCL.0',
            targetPeerId: 'new-peer',
            isRemote: true,
            sampleCount: 2,
            computeP95Ms: 3.0,
            provenance: Provenance::Measured,
        );
        $lowSampleVerdict = $advisor->evaluateComputeOffload($spec, $normalLocal, $lowSampleRemote);
        self::assertSame(VerdictKind::Unknown, $lowSampleVerdict->verdict);
        self::assertTrue($lowSampleVerdict->stayLocal);

        // Override stayLocalOnUnknown = true is respected
        $overrideAdvisor = new ComputePlacementAdvisor(new PlacementPolicy(overrideStayLocalOnUnknown: true));
        $overrideVerdict = $overrideAdvisor->evaluateComputeOffload($spec, $normalLocal, $lowSampleRemote);
        self::assertSame(VerdictKind::Unknown, $overrideVerdict->verdict);
        self::assertFalse($overrideVerdict->stayLocal);
    }

    public function testSchedulerOverlappingWorkloadsCooldownAndClearResume(): void
    {
        $now = 1000.0;
        $scheduler = new FahContentionScheduler(
            new FahSchedulerPolicy(resumeCooldownSeconds: 30.0),
            static function () use (&$now): float {
                return $now;
            },
        );

        $clearTelemetry = [
            'thermal_celsius' => 62.0,
            'gpu_utilization_pct' => 5.0,
            'gpu_vram_free_mb' => 11000,
            'gpu_vram_total_mb' => 12288,
        ];

        // Job 1 starts while FAH is folding -> emits pause_fah
        $start1 = $scheduler->onWorkloadStarting('job-1', true);
        self::assertSame('pause_fah', $start1['action']);
        self::assertSame('workload_starting', $start1['reason']);
        self::assertTrue($scheduler->isPausedByRigmesh());
        self::assertSame(['job-1'], $scheduler->activeWorkloadIds());

        // Job 2 starts while FAH is already paused by Rigmesh -> noop, keeps pausedByRigmesh=true
        $now = 1005.0;
        $start2 = $scheduler->onWorkloadStarting('job-2', false);
        self::assertSame('noop', $start2['action']);
        self::assertSame('fah_already_paused', $start2['reason']);
        self::assertTrue($scheduler->isPausedByRigmesh());
        self::assertSame(['job-1', 'job-2'], $scheduler->activeWorkloadIds());

        // Job 1 finishes while Job 2 is still running -> hold workload_active
        $now = 1010.0;
        $scheduler->onWorkloadFinished('job-1');
        $eval1 = $scheduler->evaluateResume($clearTelemetry, true);
        self::assertSame('hold', $eval1['action']);
        self::assertSame('workload_active', $eval1['reason']);

        // Job 2 finishes -> hold cooldown_active until 30s passes
        $now = 1020.0;
        $scheduler->onWorkloadFinished('job-2');
        self::assertSame([], $scheduler->activeWorkloadIds());
        self::assertSame(1020.0, $scheduler->lastWorkloadFinishedAt());

        $now = 1049.0;
        $evalCooldown = $scheduler->evaluateResume($clearTelemetry, true);
        self::assertSame('hold', $evalCooldown['action']);
        self::assertSame('cooldown_active', $evalCooldown['reason']);

        // Cooldown elapsed and telemetry clear -> resume_fah & clears pausedByRigmesh
        $now = 1050.0;
        $evalResume = $scheduler->evaluateResume($clearTelemetry, true);
        self::assertSame('resume_fah', $evalResume['action']);
        self::assertSame('thermals_and_vram_clear', $evalResume['reason']);
        self::assertFalse($scheduler->isPausedByRigmesh());

        // Already folding -> noop
        $evalAlready = $scheduler->evaluateResume($clearTelemetry, false);
        self::assertSame('noop', $evalAlready['action']);
        self::assertSame('already_folding', $evalAlready['reason']);
    }

    public function testSchedulerPreservesManualOperatorPauseEvenAcrossWorkload(): void
    {
        $scheduler = new FahContentionScheduler(new FahSchedulerPolicy(resumeCooldownSeconds: 10.0));
        $clearTelemetry = [
            'thermal_celsius' => 55.0,
            'gpu_utilization_pct' => 2.0,
            'gpu_vram_free_mb' => 11500,
            'gpu_vram_total_mb' => 12288,
        ];

        // Operator manually paused FAH before any Rigmesh workload started
        $evalBefore = $scheduler->evaluateResume($clearTelemetry, fahPaused: true, nowSeconds: 100.0);
        self::assertSame('hold', $evalBefore['action']);
        self::assertSame('manual_pause_preserved', $evalBefore['reason']);

        // Workload starts while FAH was already manually paused -> records lease, does NOT claim ownership
        $start = $scheduler->onWorkloadStarting('job-manual', fahCurrentlyFolding: false, nowSeconds: 110.0);
        self::assertSame('noop', $start['action']);
        self::assertSame('fah_already_paused', $start['reason']);
        self::assertFalse($scheduler->isPausedByRigmesh());
        self::assertSame(['job-manual'], $scheduler->activeWorkloadIds());

        // Workload finishes and cooldown elapses -> manual pause MUST remain preserved
        $scheduler->onWorkloadFinished('job-manual', nowSeconds: 120.0);
        $evalAfter = $scheduler->evaluateResume($clearTelemetry, fahPaused: true, nowSeconds: 200.0);
        self::assertSame('hold', $evalAfter['action']);
        self::assertSame('manual_pause_preserved', $evalAfter['reason']);
        self::assertFalse($scheduler->isPausedByRigmesh());
    }

    public function testSchedulerEnforcesThermalGpuVramTelemetryMissingAndLeaseExpiry(): void
    {
        $policy = new FahSchedulerPolicy(
            resumeCooldownSeconds: 10.0,
            maxResumeThermalCelsius: 78.0,
            maxResumeGpuUtilPct: 20.0,
            minResumeFreeVramRatio: 0.75,
            allowResumeWhenTelemetryMissing: false,
            maxWorkloadLeaseSeconds: 600.0,
        );
        $scheduler = new FahContentionScheduler($policy);

        $scheduler->onWorkloadStarting('job-a', true, 0.0);
        $scheduler->onWorkloadFinished('job-a', 10.0);

        // Missing telemetry fails closed
        self::assertSame(
            ['action' => 'hold', 'reason' => 'telemetry_unavailable'],
            $scheduler->evaluateResume(['thermal_celsius' => null, 'gpu_utilization_pct' => 5.0, 'gpu_vram_free_mb' => 10000, 'gpu_vram_total_mb' => 12000], true, 30.0),
        );
        self::assertSame(
            ['action' => 'hold', 'reason' => 'telemetry_unavailable'],
            $scheduler->evaluateResume(['thermal_celsius' => 60.0, 'gpu_utilization_pct' => null, 'gpu_vram_free_mb' => 10000, 'gpu_vram_total_mb' => 12000], true, 30.0),
        );
        self::assertSame(
            ['action' => 'hold', 'reason' => 'telemetry_unavailable'],
            $scheduler->evaluateResume(['thermal_celsius' => 60.0, 'gpu_utilization_pct' => 5.0, 'gpu_vram_free_mb' => null, 'gpu_vram_total_mb' => null], true, 30.0),
        );

        // Thermal hold
        self::assertSame(
            ['action' => 'hold', 'reason' => 'thermal_hold'],
            $scheduler->evaluateResume(['thermal_celsius' => 81.5, 'gpu_utilization_pct' => 5.0, 'gpu_vram_free_mb' => 11000, 'gpu_vram_total_mb' => 12000], true, 30.0),
        );

        // GPU busy hold
        self::assertSame(
            ['action' => 'hold', 'reason' => 'gpu_busy'],
            $scheduler->evaluateResume(['thermal_celsius' => 65.0, 'gpu_utilization_pct' => 45.0, 'gpu_vram_free_mb' => 11000, 'gpu_vram_total_mb' => 12000], true, 30.0),
        );

        // VRAM ratio occupied hold (6000 / 12000 = 0.50 < 0.75)
        self::assertSame(
            ['action' => 'hold', 'reason' => 'vram_occupied'],
            $scheduler->evaluateResume(['thermal_celsius' => 65.0, 'gpu_utilization_pct' => 5.0, 'gpu_vram_free_mb' => 6000, 'gpu_vram_total_mb' => 12000], true, 30.0),
        );

        // Absolute minResumeFreeVramMb check
        $absScheduler = new FahContentionScheduler(new FahSchedulerPolicy(resumeCooldownSeconds: 0.0, minResumeFreeVramMb: 8192));
        $absScheduler->onWorkloadStarting('job-abs', true, 0.0);
        $absScheduler->onWorkloadFinished('job-abs', 1.0);
        self::assertSame(
            ['action' => 'hold', 'reason' => 'vram_occupied'],
            $absScheduler->evaluateResume(['thermal_celsius' => 65.0, 'gpu_utilization_pct' => 5.0, 'gpu_vram_free_mb' => 7500], true, 2.0),
        );
        self::assertSame(
            ['action' => 'resume_fah', 'reason' => 'thermals_and_vram_clear'],
            $absScheduler->evaluateResume(['thermal_celsius' => 65.0, 'gpu_utilization_pct' => 5.0, 'gpu_vram_free_mb' => 9000], true, 3.0),
        );

        // Lease expiry crash recovery: crashed workload never calls onWorkloadFinished
        $scheduler->onWorkloadStarting('crashed-job', true, 100.0);
        self::assertSame(
            ['action' => 'hold', 'reason' => 'workload_active'],
            $scheduler->evaluateResume(['thermal_celsius' => 60.0, 'gpu_utilization_pct' => 5.0, 'gpu_vram_free_mb' => 11000, 'gpu_vram_total_mb' => 12000], true, 699.0),
        );
        // At t=700.0 (100 + 600 lease), expired lease is evicted and FAH resumes
        self::assertSame(
            ['action' => 'resume_fah', 'reason' => 'thermals_and_vram_clear'],
            $scheduler->evaluateResume(['thermal_celsius' => 60.0, 'gpu_utilization_pct' => 5.0, 'gpu_vram_free_mb' => 11000, 'gpu_vram_total_mb' => 12000], true, 700.0),
        );
        self::assertSame([], $scheduler->activeWorkloadIds());

        // allowResumeWhenTelemetryMissing = true allows resume with missing telemetry
        $permissive = new FahContentionScheduler(new FahSchedulerPolicy(resumeCooldownSeconds: 0.0, allowResumeWhenTelemetryMissing: true));
        $permissive->onWorkloadStarting('job-p', true, 0.0);
        $permissive->onWorkloadFinished('job-p', 1.0);
        self::assertSame(
            ['action' => 'resume_fah', 'reason' => 'thermals_and_vram_clear'],
            $permissive->evaluateResume([], true, 2.0),
        );
    }

    public function testSchedulerAlertsDeduplicateRespectCooldownAndResetOnClear(): void
    {
        $scheduler = new FahContentionScheduler(new FahSchedulerPolicy(
            alertThermalCelsius: 88.0,
            stallTimeoutSeconds: 600.0,
            alertCooldownSeconds: 300.0,
        ));

        // 1. Thermal alert edge-trigger, cooldown suppression, and reset on clear
        $hot = ['thermal_celsius' => 90.0];
        $cool = ['thermal_celsius' => 70.0];
        $healthyFah = ['paused' => false, 'folding' => true, 'stalled_units' => 0, 'units' => []];

        $a1 = $scheduler->evaluateAlerts($hot, $healthyFah, 100.0);
        self::assertCount(1, $a1);
        self::assertSame('fah.alert.thermal', $a1[0]['type']);
        self::assertSame(90.0, $a1[0]['thermal_celsius']);

        // Suppressed within 300s cooldown
        self::assertSame([], $scheduler->evaluateAlerts($hot, $healthyFah, 250.0));

        // Re-emits after 300s cooldown elapses
        $a2 = $scheduler->evaluateAlerts($hot, $healthyFah, 400.0);
        self::assertCount(1, $a2);
        self::assertSame('fah.alert.thermal', $a2[0]['type']);

        // Condition clears -> resets cooldown tracking
        self::assertSame([], $scheduler->evaluateAlerts($cool, $healthyFah, 410.0));

        // Immediate spike after clearing fires right away without waiting 300s
        $a3 = $scheduler->evaluateAlerts($hot, $healthyFah, 420.0);
        self::assertCount(1, $a3);
        self::assertSame('fah.alert.thermal', $a3[0]['type']);

        // Clear thermal before testing stall alerts
        $scheduler->evaluateAlerts($cool, $healthyFah, 430.0);

        // 2. Stall detection via unchanged progress_pct beyond stallTimeoutSeconds
        $runningUnit = static fn (float $progress): array => [
            'paused' => false,
            'folding' => true,
            'stalled_units' => 0,
            'units' => [
                ['unit_id' => 'wu-1', 'state' => 'RUN', 'progress_pct' => $progress, 'stalled' => false],
            ],
        ];

        // Progress advances from 10.0 -> 12.0 -> no stall
        self::assertSame([], $scheduler->evaluateAlerts($cool, $runningUnit(10.0), 500.0));
        self::assertSame([], $scheduler->evaluateAlerts($cool, $runningUnit(12.0), 900.0));

        // Unchanged at 12.0 for 599s -> not stalled yet
        self::assertSame([], $scheduler->evaluateAlerts($cool, $runningUnit(12.0), 1499.0));

        // Unchanged at 12.0 for >= 600s -> emits fah.alert.stall
        $stall1 = $scheduler->evaluateAlerts($cool, $runningUnit(12.0), 1500.0);
        self::assertCount(1, $stall1);
        self::assertSame('fah.alert.stall', $stall1[0]['type']);
        self::assertSame(['wu-1'], $stall1[0]['unit_ids']);

        // Cooldown suppresses duplicate stall alert at +100s
        self::assertSame([], $scheduler->evaluateAlerts($cool, $runningUnit(12.0), 1600.0));

        // Progress resumes (13.5%) -> clears stall state; then immediate explicit stall fires immediately
        self::assertSame([], $scheduler->evaluateAlerts($cool, $runningUnit(13.5), 1610.0));
        $explicitStall = $scheduler->evaluateAlerts($cool, [
            'paused' => false,
            'folding' => true,
            'stalled_units' => 1,
            'units' => [['unit_id' => 'wu-1', 'state' => 'RUN', 'progress_pct' => 13.5, 'stalled' => true]],
        ], 1620.0);
        self::assertCount(1, $explicitStall);
        self::assertSame('fah.alert.stall', $explicitStall[0]['type']);

        // Paused FAH does not falsely accumulate stall time across long pauses
        $pausedUnit = [
            'paused' => true,
            'folding' => false,
            'stalled_units' => 0,
            'units' => [['unit_id' => 'wu-2', 'state' => 'PAUSE', 'progress_pct' => 25.0, 'stalled' => false]],
        ];
        self::assertSame([], $scheduler->evaluateAlerts($cool, $pausedUnit, 2000.0));
        self::assertSame([], $scheduler->evaluateAlerts($cool, $pausedUnit, 3000.0));
    }

    public function testComputePlacementAdvisorFailsClosedOnInvalidOrNegativeMetrics(): void
    {
        $advisor = new ComputePlacementAdvisor(new PlacementPolicy(overrideStayLocalOnUnknown: true));
        $spec = new WorkloadSpec('opencl.validate', maxP95Ms: 30.0, maxMissRate: 0.02);

        $validLocal = new CandidateMetrics(
            targetDeviceId: 'CPU.0',
            isRemote: false,
            sampleCount: 15,
            accuracyPassed: true,
            computeP50Ms: 8.0,
            computeP95Ms: 10.0,
            provenance: Provenance::Measured,
        );

        // Exact FAIL-8 reproducer: negative wireRttP95Ms must NEVER return Benefits
        $negativeRttRemote = new CandidateMetrics(
            targetDeviceId: 'OpenCL.0',
            targetPeerId: 'peer-1',
            isRemote: true,
            sampleCount: 15,
            accuracyPassed: true,
            wireRttP95Ms: -5.0,
            computeP95Ms: 2.0,
            provenance: Provenance::Measured,
        );
        $v1 = $advisor->evaluateComputeOffload($spec, $validLocal, $negativeRttRemote);
        self::assertSame(VerdictKind::Unknown, $v1->verdict);
        self::assertTrue($v1->stayLocal);
        self::assertTrue($v1->measurements['invalid_metrics']);
        self::assertSame(Provenance::Untested, $v1->provenance);

        // Negative serializeMs / deserializeMs / computeP95Ms
        $negativeCompute = new CandidateMetrics(
            targetDeviceId: 'OpenCL.0',
            targetPeerId: 'peer-1',
            isRemote: true,
            sampleCount: 15,
            accuracyPassed: true,
            serializeMs: -1.0,
            computeP95Ms: 2.0,
            provenance: Provenance::Measured,
        );
        $v2 = $advisor->evaluateComputeOffload($spec, $validLocal, $negativeCompute);
        self::assertSame(VerdictKind::Unknown, $v2->verdict);
        self::assertTrue($v2->stayLocal);

        // NaN / Inf latency
        $nanRemote = new CandidateMetrics(
            targetDeviceId: 'OpenCL.0',
            targetPeerId: 'peer-1',
            isRemote: true,
            sampleCount: 15,
            accuracyPassed: true,
            computeP95Ms: NAN,
            provenance: Provenance::Measured,
        );
        $v3 = $advisor->evaluateComputeOffload($spec, $validLocal, $nanRemote);
        self::assertSame(VerdictKind::Unknown, $v3->verdict);
        self::assertTrue($v3->stayLocal);

        $infRemote = new CandidateMetrics(
            targetDeviceId: 'OpenCL.0',
            targetPeerId: 'peer-1',
            isRemote: true,
            sampleCount: 15,
            accuracyPassed: true,
            wireRttP95Ms: INF,
            computeP95Ms: 2.0,
            provenance: Provenance::Measured,
        );
        $v4 = $advisor->evaluateComputeOffload($spec, $validLocal, $infRemote);
        self::assertSame(VerdictKind::Unknown, $v4->verdict);
        self::assertTrue($v4->stayLocal);

        // Out-of-range missRate and queuedOpsPerStep < 1
        $validRemote = new CandidateMetrics(
            targetDeviceId: 'OpenCL.0',
            targetPeerId: 'peer-1',
            isRemote: true,
            sampleCount: 15,
            accuracyPassed: true,
            wireRttP95Ms: 1.0,
            computeP95Ms: 2.0,
            missRate: 1.5,
            provenance: Provenance::Measured,
        );
        $v5 = $advisor->evaluateComputeOffload($spec, $validLocal, $validRemote);
        self::assertSame(VerdictKind::Unknown, $v5->verdict);
        self::assertTrue($v5->stayLocal);

        $goodRemote = new CandidateMetrics(
            targetDeviceId: 'OpenCL.0',
            targetPeerId: 'peer-1',
            isRemote: true,
            sampleCount: 15,
            accuracyPassed: true,
            wireRttP95Ms: 1.0,
            computeP95Ms: 2.0,
            provenance: Provenance::Measured,
        );
        $v6 = $advisor->evaluateComputeOffload($spec, $validLocal, $goodRemote, queuedOpsPerStep: 0);
        self::assertSame(VerdictKind::Unknown, $v6->verdict);
        self::assertTrue($v6->stayLocal);

        // Negative local baseline metric also fails closed
        $negativeLocal = new CandidateMetrics(
            targetDeviceId: 'CPU.0',
            isRemote: false,
            sampleCount: 15,
            accuracyPassed: true,
            computeP95Ms: -1.0,
            provenance: Provenance::Measured,
        );
        $v7 = $advisor->evaluateComputeOffload($spec, $negativeLocal, $goodRemote);
        self::assertSame(VerdictKind::Unknown, $v7->verdict);
        self::assertTrue($v7->stayLocal);
    }
}
