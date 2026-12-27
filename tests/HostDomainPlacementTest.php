<?php

declare(strict_types=1);

namespace Valgorithms\Rigmesh\Placement\Tests;

use PHPUnit\Framework\TestCase;
use Valgorithms\Rigmesh\Placement\CandidateMetrics;
use Valgorithms\Rigmesh\Placement\CapabilityDelegationPlanner;
use Valgorithms\Rigmesh\Placement\ComputePlacementAdvisor;
use Valgorithms\Rigmesh\Placement\FahContentionState;
use Valgorithms\Rigmesh\Placement\PlacementEngine;
use Valgorithms\Rigmesh\Placement\PlacementPolicy;
use Valgorithms\Rigmesh\Protocol\Dto\CapabilityRequirement;
use Valgorithms\Rigmesh\Protocol\Dto\NodeCapabilityProfile;
use Valgorithms\Rigmesh\Protocol\Dto\WorkloadSpec;
use Valgorithms\Rigmesh\Protocol\Enum\CapabilityScope;
use Valgorithms\Rigmesh\Protocol\Enum\OsEnvironment;
use Valgorithms\Rigmesh\Protocol\Enum\Provenance;
use Valgorithms\Rigmesh\Protocol\Enum\VerdictKind;

final class HostDomainPlacementTest extends TestCase
{
    public function testSameHostContentionReliefBlockedByDefaultAndDirectSpeedupAllowed(): void
    {
        $spec = new WorkloadSpec('ml.rt', maxP95Ms: 25.0, maxMissRate: 0.02);
        $engine = new PlacementEngine();

        // Host GPU is contended, VM reports lower GPU load on the same physical host domain.
        $localContended = new CandidateMetrics(
            targetDeviceId: 'GPU.0',
            sampleCount: 20,
            computeP50Ms: 10.0,
            computeP95Ms: 12.0,
            hostGpuPercent: 90.0,
            hostCpuPercent: 92.0,
            localContentionGpuPercent: 90.0,
            localContentionCpuPercent: 92.0,
            provenance: Provenance::Measured,
            hostDomain: 'host-alpha',
        );
        $colocatedVm = new CandidateMetrics(
            targetDeviceId: 'GPU.0',
            targetPeerId: 'peer_vm',
            isRemote: true,
            sampleCount: 20,
            wireRttP50Ms: 2.0,
            wireRttP95Ms: 3.0,
            computeP50Ms: 10.0,
            computeP95Ms: 12.0,
            hostGpuPercent: 10.0,
            hostCpuPercent: 10.0,
            provenance: Provenance::Measured,
            hostDomain: 'HOST-ALPHA',
        );

        $blocked = $engine->evaluate($spec, $localContended, $colocatedVm);
        self::assertSame(VerdictKind::DoesNotBenefit, $blocked->verdict);
        self::assertTrue($blocked->measurements['same_host_domain']);
        self::assertStringContainsString('host_domain', $blocked->reason);

        // Explicit opt-in override allows same-host contention relief.
        $optInEngine = new PlacementEngine(new PlacementPolicy(allowSameHostContentionRelief: true));
        $allowed = $optInEngine->evaluate($spec, $localContended, $colocatedVm);
        self::assertSame(VerdictKind::Benefits, $allowed->verdict);

        // Direct latency speedup (e.g., VM CPU -> host GPU on same domain) still benefits.
        $vmCpu = new CandidateMetrics(
            targetDeviceId: 'CPU.0',
            sampleCount: 20,
            computeP50Ms: 18.0,
            computeP95Ms: 22.0,
            provenance: Provenance::Measured,
            hostDomain: 'host-alpha',
        );
        $hostGpu = new CandidateMetrics(
            targetDeviceId: 'GPU.0',
            targetPeerId: 'peer_host',
            isRemote: true,
            sampleCount: 20,
            wireRttP50Ms: 1.5,
            wireRttP95Ms: 2.5,
            computeP50Ms: 4.0,
            computeP95Ms: 5.0,
            provenance: Provenance::Measured,
            hostDomain: 'host-alpha',
        );
        $speedup = $engine->evaluate($spec, $vmCpu, $hostGpu);
        self::assertSame(VerdictKind::Benefits, $speedup->verdict);
        self::assertTrue($speedup->measurements['same_host_domain']);
    }

    public function testComputeAdvisorDoesNotAssumeZeroGpuOnSameHostUnderFahContention(): void
    {
        $spec = new WorkloadSpec('compute.opencl', maxP95Ms: 40.0, maxMissRate: 0.05);
        $advisor = new ComputePlacementAdvisor();
        $fah = new FahContentionState(foldingActive: true, gpuUtilizationPct: 95.0, isContending: true);

        $local = new CandidateMetrics(
            targetDeviceId: 'GPU.0',
            sampleCount: 15,
            computeP50Ms: 12.0,
            computeP95Ms: 14.0,
            provenance: Provenance::Measured,
            hostDomain: 'host-alpha',
        );
        $sameHostPeer = new CandidateMetrics(
            targetDeviceId: 'GPU.0',
            targetPeerId: 'peer_vm',
            isRemote: true,
            sampleCount: 15,
            wireRttP50Ms: 1.0,
            wireRttP95Ms: 2.0,
            computeP50Ms: 12.0,
            computeP95Ms: 14.0,
            provenance: Provenance::Measured,
            hostDomain: 'host-alpha',
        );
        $otherHostPeer = new CandidateMetrics(
            targetDeviceId: 'GPU.0',
            targetPeerId: 'peer_beta',
            isRemote: true,
            sampleCount: 15,
            wireRttP50Ms: 2.0,
            wireRttP95Ms: 3.0,
            computeP50Ms: 12.0,
            computeP95Ms: 14.0,
            provenance: Provenance::Measured,
            hostDomain: 'host-beta',
        );

        $sameVerdict = $advisor->evaluateComputeOffload($spec, $local, $sameHostPeer, fahState: $fah);
        self::assertSame(VerdictKind::DoesNotBenefit, $sameVerdict->verdict);
        self::assertTrue($sameVerdict->measurements['same_host_domain']);

        $otherVerdict = $advisor->evaluateComputeOffload($spec, $local, $otherHostPeer, fahState: $fah);
        self::assertSame(VerdictKind::Benefits, $otherVerdict->verdict);
        self::assertFalse($otherVerdict->measurements['same_host_domain']);
    }

    public function testDelegationPlannerAllowsSameHostCapabilityButPrefersDistinctDomainOnTie(): void
    {
        $planner = new CapabilityDelegationPlanner();
        $req = new CapabilityRequirement(requiredFeatures: ['h264_nvenc']);
        $spec = new WorkloadSpec('video.encode', maxP95Ms: 50.0, capabilityRequirement: $req);

        $localVm = new NodeCapabilityProfile(
            peerId: 'peer_vm',
            osEnv: OsEnvironment::LinuxNative,
            features: [],
            offeredScopes: [CapabilityScope::Compute],
            isLocal: true,
            provenance: Provenance::Measured,
            hostDomain: 'host-alpha',
        );
        $sameHost = new NodeCapabilityProfile(
            peerId: 'peer_host',
            osEnv: OsEnvironment::Windows,
            features: ['h264_nvenc'],
            offeredScopes: [CapabilityScope::Compute],
            estimatedRttMs: 2.0,
            provenance: Provenance::Measured,
            hostDomain: 'host-alpha',
        );
        $distinctPeer = new NodeCapabilityProfile(
            peerId: 'peer_beta',
            osEnv: OsEnvironment::Windows,
            features: ['h264_nvenc'],
            offeredScopes: [CapabilityScope::Compute],
            estimatedRttMs: 15.0,
            provenance: Provenance::Measured,
            hostDomain: 'host-beta',
        );

        // Still delegates to same-host peer when it is the only capable node.
        $onlySame = $planner->plan($spec, $localVm, [$sameHost]);
        self::assertTrue($onlySame->canExecute);
        self::assertSame('peer_host', $onlySame->primaryPeerId);

        // When score and provenance tie, prefers distinct physical host domain even with higher RTT.
        $both = $planner->plan($spec, $localVm, [$sameHost, $distinctPeer]);
        self::assertSame(['peer_beta', 'peer_host'], $both->rankedPeerIds);
        self::assertSame('peer_beta', $both->primaryPeerId);

        // Opting out of preference restores RTT tie-breaking.
        $rttOnly = $planner->plan($spec, $localVm, [$sameHost, $distinctPeer], preferDistinctHostDomain: false);
        self::assertSame(['peer_host', 'peer_beta'], $rttOnly->rankedPeerIds);
    }
}
