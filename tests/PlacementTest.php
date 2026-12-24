<?php

declare(strict_types=1);

namespace Valgorithms\Rigmesh\Placement\Tests;

use PHPUnit\Framework\TestCase;
use Valgorithms\Rigmesh\Placement\CandidateMetrics;
use Valgorithms\Rigmesh\Placement\MigrationPlanner;
use Valgorithms\Rigmesh\Placement\PlacementEngine;
use Valgorithms\Rigmesh\Placement\PlacementPolicy;
use Valgorithms\Rigmesh\Protocol\Dto\WorkloadSpec;
use Valgorithms\Rigmesh\Protocol\Enum\Provenance;
use Valgorithms\Rigmesh\Protocol\Enum\VerdictKind;

final class PlacementTest extends TestCase
{
    public function testUnknownStaysLocalByDefaultAndRespectsOverride(): void
    {
        $spec = new WorkloadSpec('ml.small_rt', maxP95Ms: 25.0, maxMissRate: 0.02);
        $local = new CandidateMetrics('GPU.0', null, false, sampleCount: 10, computeP50Ms: 10.0, computeP95Ms: 12.0, provenance: Provenance::Measured);
        $tooFew = new CandidateMetrics('NPU.0', 'laptop', true, sampleCount: 2, wireRttP95Ms: 4.0, computeP95Ms: 6.0, provenance: Provenance::Measured);

        $engine = new PlacementEngine();
        $v = $engine->evaluate($spec, $local, $tooFew);
        self::assertSame(VerdictKind::Unknown, $v->verdict);
        self::assertTrue($v->stayLocal);

        $overrideEngine = new PlacementEngine(new PlacementPolicy(overrideStayLocalOnUnknown: true));
        $v2 = $overrideEngine->evaluate($spec, $local, $tooFew);
        self::assertSame(VerdictKind::Unknown, $v2->verdict);
        self::assertFalse($v2->stayLocal);
    }

    public function testIdleDesktopRejectsSlowerRemoteAndAcceptsContendedGpuOffload(): void
    {
        $spec = new WorkloadSpec('ml.small_rt', maxP95Ms: 25.0, maxMissRate: 0.02, accuracyTolerance: 0.02);

        $idleLocal = new CandidateMetrics(
            targetDeviceId: 'GPU.0',
            sampleCount: 30,
            accuracyPassed: true,
            computeP50Ms: 10.5,
            computeP95Ms: 12.5,
            hostCpuPercent: 42.0,
            hostGpuPercent: 14.0,
            localContentionGpuPercent: 20.0,
            provenance: Provenance::Measured,
        );

        $laptopNpu = new CandidateMetrics(
            targetDeviceId: 'NPU.0',
            targetPeerId: 'laptop',
            isRemote: true,
            sampleCount: 30,
            accuracyPassed: true,
            serializeMs: 1.0,
            wireRttP50Ms: 3.6,
            wireRttP95Ms: 4.8,
            computeP50Ms: 12.0,
            computeP95Ms: 14.0,
            deserializeMs: 0.5,
            jitterMs: 1.2,
            missRate: 0.005,
            hostCpuPercent: 21.5,
            hostGpuPercent: 2.5,
            localContentionGpuPercent: 20.0,
            provenance: Provenance::Measured,
        );

        $engine = new PlacementEngine();
        $idleVerdict = $engine->evaluate($spec, $idleLocal, $laptopNpu);
        self::assertSame(VerdictKind::DoesNotBenefit, $idleVerdict->verdict);
        self::assertTrue($idleVerdict->stayLocal);

        // Now game + OBS push local dGPU to 92% contention while offload stays within 25 ms SLO
        $contendedNpu = new CandidateMetrics(
            targetDeviceId: 'NPU.0',
            targetPeerId: 'laptop',
            isRemote: true,
            sampleCount: 30,
            accuracyPassed: true,
            serializeMs: 1.0,
            wireRttP50Ms: 3.6,
            wireRttP95Ms: 4.8,
            computeP50Ms: 12.0,
            computeP95Ms: 14.0,
            deserializeMs: 0.5,
            jitterMs: 1.2,
            missRate: 0.005,
            hostCpuPercent: 21.5,
            hostGpuPercent: 2.5,
            localContentionGpuPercent: 92.0,
            provenance: Provenance::Measured,
        );

        $contendedVerdict = $engine->evaluate($spec, $idleLocal, $contendedNpu);
        self::assertSame(VerdictKind::Benefits, $contendedVerdict->verdict);
        self::assertFalse($contendedVerdict->stayLocal);
        self::assertStringContainsString('contended local GPU', $contendedVerdict->reason);
    }

    public function testAccuracyFailureAndSloBreachReturnDoesNotBenefit(): void
    {
        $spec = new WorkloadSpec('ml.small_rt', maxP95Ms: 25.0, maxMissRate: 0.02, accuracyTolerance: 0.01);
        $local = new CandidateMetrics('CPU.0', sampleCount: 10, accuracyPassed: true, computeP95Ms: 30.0, provenance: Provenance::Measured);

        $badAccuracy = new CandidateMetrics('NPU.0', sampleCount: 10, accuracyPassed: false, computeP95Ms: 8.0, provenance: Provenance::Measured);
        $tooSlow = new CandidateMetrics('NPU.0', 'laptop', true, sampleCount: 10, accuracyPassed: true, wireRttP95Ms: 18.0, computeP95Ms: 15.0, provenance: Provenance::Measured);

        $engine = new PlacementEngine();
        self::assertSame(VerdictKind::DoesNotBenefit, $engine->evaluate($spec, $local, $badAccuracy)->verdict);
        self::assertSame(VerdictKind::DoesNotBenefit, $engine->evaluate($spec, $local, $tooSlow)->verdict);
    }

    public function testMigrationPlannerHysteresisBackoffAndImmediateFallback(): void
    {
        $planner = new MigrationPlanner(holdSeconds: 2.0, baseReturnCooldownSeconds: 30.0, maxReturnCooldownSeconds: 120.0);

        // Must stay healthy for holdSeconds before switching to remote
        self::assertFalse($planner->update(true, 0.0));
        self::assertFalse($planner->update(true, 1.5));
        self::assertTrue($planner->update(true, 2.1));

        // Disconnect triggers immediate fallback to local + cooldown
        self::assertTrue($planner->recordFailure(disconnected: true, nowSeconds: 10.0));
        self::assertFalse($planner->isUsingRemote());
        self::assertSame(60.0, $planner->currentCooldownSeconds());

        // Blocked during cooldown
        self::assertFalse($planner->update(true, 20.0));
        self::assertFalse($planner->update(true, 69.0));

        // After cooldown + hold window, returns to remote
        self::assertFalse($planner->update(true, 71.0));
        self::assertTrue($planner->update(true, 73.1));

        // Sustained degradation triggers switch back after hold window
        self::assertTrue($planner->update(false, 80.0));
        self::assertFalse($planner->update(false, 82.1));
    }
}
