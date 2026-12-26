<?php

declare(strict_types=1);

namespace Valgorithms\Rigmesh\Placement;

/**
 * Policy thresholds governing contention-aware Folding@home pause/resume and alerting.
 */
final readonly class FahSchedulerPolicy
{
    public function __construct(
        public float $resumeCooldownSeconds = 30.0,
        public float $maxResumeThermalCelsius = 78.0,
        public float $maxResumeGpuUtilPct = 20.0,
        public float $minResumeFreeVramRatio = 0.75,
        public ?int $minResumeFreeVramMb = null,
        public bool $allowResumeWhenTelemetryMissing = false,
        public float $maxWorkloadLeaseSeconds = 1800.0,
        public float $alertThermalCelsius = 88.0,
        public float $stallTimeoutSeconds = 600.0,
        public float $alertCooldownSeconds = 300.0,
    ) {
    }
}
