<?php

declare(strict_types=1);

namespace Valgorithms\Rigmesh\Placement;

use Valgorithms\Rigmesh\Protocol\Dto\CapabilityMatchResult;

/**
 * Deterministic execution and failover plan produced by CapabilityDelegationPlanner.
 */
final readonly class DelegationPlan
{
    /**
     * @param list<string> $rankedPeerIds ordered capable remote peer IDs for delegation or runtime failover
     * @param list<CapabilityMatchResult> $peerEvaluations
     */
    public function __construct(
        public bool $canExecute,
        public bool $executeLocally,
        public bool $delegatedDueToLocalIncapability,
        public bool $degradedLocalFallback,
        public ?string $primaryPeerId,
        public array $rankedPeerIds,
        public CapabilityMatchResult $localEvaluation,
        public array $peerEvaluations,
        public string $reason,
    ) {
    }

    /**
     * @return array<string, mixed>
     */
    public function toArray(): array
    {
        return [
            'can_execute' => $this->canExecute,
            'execute_locally' => $this->executeLocally,
            'delegated_due_to_local_incapability' => $this->delegatedDueToLocalIncapability,
            'degraded_local_fallback' => $this->degradedLocalFallback,
            'primary_peer_id' => $this->primaryPeerId,
            'ranked_peer_ids' => array_values($this->rankedPeerIds),
            'local_evaluation' => $this->localEvaluation->toArray(),
            'peer_evaluations' => array_map(static fn (CapabilityMatchResult $r): array => $r->toArray(), $this->peerEvaluations),
            'reason' => $this->reason,
        ];
    }
}
