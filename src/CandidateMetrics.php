<?php

declare(strict_types=1);

namespace Valgorithms\Rigmesh\Placement;

use Valgorithms\Rigmesh\Protocol\Enum\Provenance;

/**
 * Measured or simulated performance & impact metrics for one candidate execution target.
 */
final readonly class CandidateMetrics
{
    public function __construct(
        public string $targetDeviceId,
        public ?string $targetPeerId = null,
        public bool $isRemote = false,
        public int $sampleCount = 0,
        public ?bool $accuracyPassed = null,
        public float $coldStartMs = 0.0,
        public float $serializeMs = 0.0,
        public float $wireRttP50Ms = 0.0,
        public float $wireRttP95Ms = 0.0,
        public float $remoteQueueMs = 0.0,
        public float $computeP50Ms = 0.0,
        public float $computeP95Ms = 0.0,
        public float $deserializeMs = 0.0,
        public float $jitterMs = 0.0,
        public float $missRate = 0.0,
        public ?float $hostCpuPercent = null,
        public ?float $hostGpuPercent = null,
        public ?float $localContentionGpuPercent = null,
        public ?float $localContentionCpuPercent = null,
        public ?bool $remoteOnBattery = null,
        public ?int $remoteBatteryPercent = null,
        public Provenance $provenance = Provenance::Untested,
        public ?string $hostDomain = null,
    ) {
    }

    public function totalP50Ms(): float
    {
        return $this->serializeMs + $this->wireRttP50Ms + $this->remoteQueueMs + $this->computeP50Ms + $this->deserializeMs;
    }

    public function totalP95Ms(): float
    {
        return $this->serializeMs + $this->wireRttP95Ms + $this->remoteQueueMs + $this->computeP95Ms + $this->deserializeMs;
    }
}
