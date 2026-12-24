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

    public function testCapabilityDelegationSelectsBrandAndFeatureCapablePeersWithFailover(): void
    {
        $matcher = new \Valgorithms\Rigmesh\Placement\CapabilityMatcher();
        $planner = new \Valgorithms\Rigmesh\Placement\CapabilityDelegationPlanner($matcher);

        $localPreAv1 = new \Valgorithms\Rigmesh\Protocol\Dto\NodeCapabilityProfile(
            peerId: 'local',
            osEnv: \Valgorithms\Rigmesh\Protocol\Enum\OsEnvironment::Windows,
            devices: [
                new \Valgorithms\Rigmesh\Protocol\Dto\DeviceInfo(
                    'GPU.0',
                    \Valgorithms\Rigmesh\Protocol\Enum\DeviceKind::Dgpu,
                    'GeForce RTX 3080 Ti',
                    'cuda',
                    'NVIDIA',
                    memoryBytes: 12_884_901_888,
                    provenance: Provenance::Measured,
                    osEnv: \Valgorithms\Rigmesh\Protocol\Enum\OsEnvironment::Windows,
                    metadata: ['encoders' => ['hevc_nvenc', 'h264_nvenc']],
                ),
            ],
            isLocal: true,
            provenance: Provenance::Measured,
        );

        $amdPeer = new \Valgorithms\Rigmesh\Protocol\Dto\NodeCapabilityProfile(
            peerId: 'peer_amd',
            osEnv: \Valgorithms\Rigmesh\Protocol\Enum\OsEnvironment::Windows,
            devices: [
                new \Valgorithms\Rigmesh\Protocol\Dto\DeviceInfo(
                    'GPU.0',
                    \Valgorithms\Rigmesh\Protocol\Enum\DeviceKind::Dgpu,
                    'Radeon RX 7900 XTX',
                    'rocm',
                    'AMD',
                    memoryBytes: 25_769_803_776,
                    provenance: Provenance::Measured,
                    osEnv: \Valgorithms\Rigmesh\Protocol\Enum\OsEnvironment::Windows,
                    metadata: ['encoders' => ['av1_amf', 'hevc_amf']],
                ),
            ],
            estimatedRttMs: 2.0,
            provenance: Provenance::Measured,
        );

        $unhealthyNvidia = new \Valgorithms\Rigmesh\Protocol\Dto\NodeCapabilityProfile(
            peerId: 'peer_bad_nv',
            osEnv: \Valgorithms\Rigmesh\Protocol\Enum\OsEnvironment::Windows,
            devices: [
                new \Valgorithms\Rigmesh\Protocol\Dto\DeviceInfo(
                    'GPU.0',
                    \Valgorithms\Rigmesh\Protocol\Enum\DeviceKind::Dgpu,
                    'NVIDIA RTX 4090',
                    'cuda',
                    'NVIDIA',
                    memoryBytes: 25_769_803_776,
                    provenance: Provenance::Measured,
                    metadata: ['encoders' => ['av1_nvenc', 'hevc_nvenc']],
                ),
            ],
            healthy: false,
            estimatedRttMs: 1.0,
            provenance: Provenance::Measured,
        );

        $rtx4090Fast = new \Valgorithms\Rigmesh\Protocol\Dto\NodeCapabilityProfile(
            peerId: 'peer_rtx_fast',
            osEnv: \Valgorithms\Rigmesh\Protocol\Enum\OsEnvironment::Windows,
            devices: [
                new \Valgorithms\Rigmesh\Protocol\Dto\DeviceInfo(
                    'GPU.0',
                    \Valgorithms\Rigmesh\Protocol\Enum\DeviceKind::Dgpu,
                    'NVIDIA GeForce RTX 4090',
                    'cuda',
                    'NVIDIA',
                    memoryBytes: 25_769_803_776,
                    provenance: Provenance::Measured,
                    metadata: ['encoders' => ['av1_nvenc', 'hevc_nvenc'], 'features' => ['fp8']],
                ),
            ],
            estimatedRttMs: 6.0,
            provenance: Provenance::Measured,
        );

        $rtx4090Backup = new \Valgorithms\Rigmesh\Protocol\Dto\NodeCapabilityProfile(
            peerId: 'peer_rtx_backup',
            osEnv: \Valgorithms\Rigmesh\Protocol\Enum\OsEnvironment::LinuxNative,
            devices: [
                new \Valgorithms\Rigmesh\Protocol\Dto\DeviceInfo(
                    'GPU.0',
                    \Valgorithms\Rigmesh\Protocol\Enum\DeviceKind::Dgpu,
                    'NVIDIA GeForce RTX 4080',
                    'cuda',
                    'NVIDIA',
                    memoryBytes: 17_179_869_184,
                    provenance: Provenance::Measured,
                    metadata: ['encoders' => ['av1_nvenc', 'hevc_nvenc']],
                ),
            ],
            estimatedRttMs: 3.0,
            provenance: Provenance::Measured,
        );

        $spec = new WorkloadSpec(
            id: 'encode.av1',
            capabilityRequirement: new \Valgorithms\Rigmesh\Protocol\Dto\CapabilityRequirement(
                requiredVendors: ['nvidia'],
                requiredDeviceKinds: [\Valgorithms\Rigmesh\Protocol\Enum\DeviceKind::Dgpu],
                requiredBackends: ['cuda'],
                requiredFeatures: ['av1_nvenc'],
                preferredFeatures: ['fp8'],
                minMemoryBytes: 16_000_000_000,
            ),
        );

        $plan = $planner->plan($spec, $localPreAv1, [$amdPeer, $unhealthyNvidia, $rtx4090Backup, $rtx4090Fast]);
        self::assertTrue($plan->canExecute);
        self::assertFalse($plan->executeLocally);
        self::assertTrue($plan->delegatedDueToLocalIncapability);
        self::assertSame('peer_rtx_fast', $plan->primaryPeerId);
        self::assertSame(['peer_rtx_fast', 'peer_rtx_backup'], $plan->rankedPeerIds);
        self::assertContains('missing_feature:av1_nvenc', $plan->localEvaluation->missingRequirements);

        // Excluded primary peer fails over to backup
        $failover = $planner->plan($spec, $localPreAv1, [$amdPeer, $unhealthyNvidia, $rtx4090Backup, $rtx4090Fast], ['peer_rtx_fast']);
        self::assertTrue($failover->canExecute);
        self::assertSame('peer_rtx_backup', $failover->primaryPeerId);
        self::assertSame(['peer_rtx_backup'], $failover->rankedPeerIds);

        // Same-device tuple constraint: Intel iGPU + 32 GB CPU must NOT match NVIDIA dGPU with 16 GB VRAM
        $splitNode = new \Valgorithms\Rigmesh\Protocol\Dto\NodeCapabilityProfile(
            peerId: 'split',
            devices: [
                new \Valgorithms\Rigmesh\Protocol\Dto\DeviceInfo('GPU.0', \Valgorithms\Rigmesh\Protocol\Enum\DeviceKind::Dgpu, 'RTX 4060', 'cuda', 'NVIDIA', memoryBytes: 8_589_934_592),
                new \Valgorithms\Rigmesh\Protocol\Dto\DeviceInfo('CPU.0', \Valgorithms\Rigmesh\Protocol\Enum\DeviceKind::Cpu, 'Host CPU', 'php-cpu', 'Intel', memoryBytes: 34_359_738_368),
            ],
            isLocal: true,
        );
        $splitReq = new \Valgorithms\Rigmesh\Protocol\Dto\CapabilityRequirement(
            requiredVendors: ['nvidia'],
            requiredDeviceKinds: [\Valgorithms\Rigmesh\Protocol\Enum\DeviceKind::Dgpu],
            requiredBackends: ['cuda'],
            minMemoryBytes: 16_000_000_000,
        );
        $splitEval = $matcher->evaluate($splitNode, $splitReq);
        self::assertFalse($splitEval->capable);
        self::assertContains('no_single_device_matches_all_constraints', $splitEval->missingRequirements);

        // Any-of features and runtime failure fallback
        $hevcSpec = new WorkloadSpec(
            id: 'encode.hevc',
            capabilityRequirement: new \Valgorithms\Rigmesh\Protocol\Dto\CapabilityRequirement(
                requiredAnyFeatures: ['hevc_nvenc', 'hevc_amf', 'hevc_qsv'],
            ),
        );
        $localOk = $planner->plan($hevcSpec, $localPreAv1, [$amdPeer, $rtx4090Fast]);
        self::assertTrue($localOk->executeLocally);
        self::assertSame(['peer_amd', 'peer_rtx_fast'], $localOk->rankedPeerIds);

        $localCrashed = $planner->plan($hevcSpec, $localPreAv1, [$amdPeer, $rtx4090Fast], localFailedAtRuntime: true);
        self::assertFalse($localCrashed->executeLocally);
        self::assertFalse($localCrashed->delegatedDueToLocalIncapability);
        self::assertSame('peer_amd', $localCrashed->primaryPeerId);

        // Unavailable hard capability fails honestly unless allowDegradedLocalFallback is true
        $appleSpec = new WorkloadSpec(
            id: 'metal.shader',
            capabilityRequirement: new \Valgorithms\Rigmesh\Protocol\Dto\CapabilityRequirement(
                requiredVendors: ['apple'],
                requiredBackends: ['metal'],
            ),
        );
        $impossible = $planner->plan($appleSpec, $localPreAv1, [$amdPeer, $rtx4090Fast]);
        self::assertFalse($impossible->canExecute);
        self::assertFalse($impossible->executeLocally);
        self::assertNull($impossible->primaryPeerId);

        $degradedSpec = new WorkloadSpec(
            id: 'metal.shader',
            capabilityRequirement: new \Valgorithms\Rigmesh\Protocol\Dto\CapabilityRequirement(
                requiredVendors: ['apple'],
                requiredBackends: ['metal'],
                allowDegradedLocalFallback: true,
            ),
        );
        $degraded = $planner->plan($degradedSpec, $localPreAv1, [$amdPeer, $rtx4090Fast]);
        self::assertTrue($degraded->canExecute);
        self::assertTrue($degraded->executeLocally);
        self::assertTrue($degraded->degradedLocalFallback);
    }
}
