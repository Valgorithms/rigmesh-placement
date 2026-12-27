<?php

declare(strict_types=1);

namespace Valgorithms\Rigmesh\Placement;

use Valgorithms\Rigmesh\Protocol\Dto\CapabilityMatchResult;
use Valgorithms\Rigmesh\Protocol\Dto\CapabilityRequirement;
use Valgorithms\Rigmesh\Protocol\Dto\NodeCapabilityProfile;
use Valgorithms\Rigmesh\Protocol\Dto\WorkloadSpec;
use Valgorithms\Rigmesh\Protocol\Enum\CapabilityScope;
use Valgorithms\Rigmesh\Protocol\Enum\Provenance;
use Valgorithms\Rigmesh\Protocol\HostDomain;

/**
 * Pure-math planner selecting local execution or delegating to ranked capable remote peers
 * when the local node lacks a required capability or fails at runtime.
 */
final class CapabilityDelegationPlanner
{
    public function __construct(
        private readonly CapabilityMatcher $matcher = new CapabilityMatcher(),
    ) {
    }

    /**
     * @param list<NodeCapabilityProfile> $remoteProfiles
     * @param list<string> $excludedPeerIds
     */
    public function plan(
        WorkloadSpec $spec,
        NodeCapabilityProfile $localProfile,
        array $remoteProfiles,
        array $excludedPeerIds = [],
        bool $localFailedAtRuntime = false,
        CapabilityScope $requiredScope = CapabilityScope::Compute,
        bool $preferHigherCapabilityScore = false,
        bool $preferDistinctHostDomain = true,
    ): DelegationPlan {
        $req = $spec->capabilityRequirement ?? new CapabilityRequirement();
        $localEval = $this->matcher->evaluate($localProfile, $req, $requiredScope);

        $excludedSet = [];
        foreach ($excludedPeerIds as $pid) {
            $excludedSet[$pid] = true;
        }

        $peerEvals = [];
        $capableRemotes = [];
        $sameHostByPeerId = [];
        foreach ($remoteProfiles as $remote) {
            $sameHostByPeerId[$remote->peerId] = HostDomain::same($localProfile->hostDomain, $remote->hostDomain);
            if (isset($excludedSet[$remote->peerId])) {
                $peerEvals[] = new CapabilityMatchResult(
                    peerId: $remote->peerId,
                    capable: false,
                    isLocal: false,
                    missingRequirements: ['excluded_or_in_cooldown'],
                    estimatedRttMs: $remote->estimatedRttMs,
                    provenance: $remote->provenance,
                );
                continue;
            }

            $eval = $this->matcher->evaluate($remote, $req, $requiredScope);
            $peerEvals[] = $eval;
            if ($eval->capable) {
                $capableRemotes[] = $eval;
            }
        }

        usort($capableRemotes, static function (CapabilityMatchResult $a, CapabilityMatchResult $b) use ($preferDistinctHostDomain, $localProfile, $sameHostByPeerId): int {
            $scoreCmp = $b->preferenceScore <=> $a->preferenceScore;
            if ($scoreCmp !== 0) {
                return $scoreCmp;
            }

            $provCmp = self::provenanceRank($b->provenance) <=> self::provenanceRank($a->provenance);
            if ($provCmp !== 0) {
                return $provCmp;
            }

            if ($preferDistinctHostDomain && HostDomain::normalize($localProfile->hostDomain) !== null) {
                $sameA = ($sameHostByPeerId[$a->peerId] ?? false) ? 1 : 0;
                $sameB = ($sameHostByPeerId[$b->peerId] ?? false) ? 1 : 0;
                if ($sameA !== $sameB) {
                    return $sameA <=> $sameB;
                }
            }

            $rttCmp = ($a->estimatedRttMs ?? INF) <=> ($b->estimatedRttMs ?? INF);
            if ($rttCmp !== 0) {
                return $rttCmp;
            }

            return $a->peerId <=> $b->peerId;
        });

        $rankedPeerIds = array_values(array_map(
            static fn (CapabilityMatchResult $r): string => $r->peerId,
            $capableRemotes,
        ));

        if (!$localFailedAtRuntime && $localEval->capable) {
            if (
                $preferHigherCapabilityScore
                && $capableRemotes !== []
                && $capableRemotes[0]->preferenceScore > $localEval->preferenceScore
            ) {
                $top = $capableRemotes[0];

                return new DelegationPlan(
                    canExecute: true,
                    executeLocally: false,
                    delegatedDueToLocalIncapability: false,
                    degradedLocalFallback: false,
                    primaryPeerId: $top->peerId,
                    rankedPeerIds: $rankedPeerIds,
                    localEvaluation: $localEval,
                    peerEvaluations: $peerEvals,
                    reason: "Delegating to '{$top->peerId}' due to higher capability preference score ({$top->preferenceScore} > {$localEval->preferenceScore}).",
                );
            }

            return new DelegationPlan(
                canExecute: true,
                executeLocally: true,
                delegatedDueToLocalIncapability: false,
                degradedLocalFallback: false,
                primaryPeerId: $localProfile->peerId,
                rankedPeerIds: $rankedPeerIds,
                localEvaluation: $localEval,
                peerEvaluations: $peerEvals,
                reason: 'Local node satisfies all required capabilities.',
            );
        }

        if ($rankedPeerIds !== []) {
            $target = $rankedPeerIds[0];
            $reason = $localFailedAtRuntime
                ? "Local node failed at runtime; delegating to capable peer '{$target}'."
                : 'Local node missing [' . implode(', ', $localEval->missingRequirements) . "]; delegating to capable peer '{$target}'.";

            return new DelegationPlan(
                canExecute: true,
                executeLocally: false,
                delegatedDueToLocalIncapability: !$localEval->capable,
                degradedLocalFallback: false,
                primaryPeerId: $target,
                rankedPeerIds: $rankedPeerIds,
                localEvaluation: $localEval,
                peerEvaluations: $peerEvals,
                reason: $reason,
            );
        }

        if ($req->allowDegradedLocalFallback && !$localFailedAtRuntime) {
            return new DelegationPlan(
                canExecute: true,
                executeLocally: true,
                delegatedDueToLocalIncapability: false,
                degradedLocalFallback: true,
                primaryPeerId: $localProfile->peerId,
                rankedPeerIds: [],
                localEvaluation: $localEval,
                peerEvaluations: $peerEvals,
                reason: 'No capable remote peer available; using degraded local fallback as explicitly permitted.',
            );
        }

        $ineligibleCount = count($peerEvals);
        $cause = $localFailedAtRuntime
            ? 'Local node failed at runtime'
            : 'Local node missing [' . implode(', ', $localEval->missingRequirements) . ']';

        return new DelegationPlan(
            canExecute: false,
            executeLocally: false,
            delegatedDueToLocalIncapability: !$localEval->capable,
            degradedLocalFallback: false,
            primaryPeerId: null,
            rankedPeerIds: [],
            localEvaluation: $localEval,
            peerEvaluations: $peerEvals,
            reason: "{$cause} and no capable remote peer was found ({$ineligibleCount} remote peer(s) evaluated).",
        );
    }

    private static function provenanceRank(Provenance $provenance): int
    {
        return match ($provenance) {
            Provenance::Measured => 3,
            Provenance::Simulated => 2,
            Provenance::Untested => 1,
        };
    }
}
