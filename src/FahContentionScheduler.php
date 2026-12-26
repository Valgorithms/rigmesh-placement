<?php

declare(strict_types=1);

namespace Valgorithms\Rigmesh\Placement;

use Closure;
use Valgorithms\Rigmesh\Protocol\Privacy\PrivacySanitizer;

/**
 * Pure zero-I/O state machine for workload- and contention-aware Folding@home scheduling.
 *
 * Tracks overlapping workload leases, preserves manual operator pauses, enforces
 * thermal/GPU/VRAM/cooldown guards (fail-closed on missing telemetry by default),
 * and emits cooldown-deduplicated thermal and stall alerts.
 */
final class FahContentionScheduler
{
    /** @var Closure(): float */
    private readonly Closure $clock;

    /** @var array<string, float> */
    private array $activeWorkloads = [];

    private bool $pausedByRigmesh = false;

    private ?float $lastWorkloadFinishedAt = null;

    /** @var array<string, float> */
    private array $lastAlertAt = [];

    /** @var array<string, array{progress: float, last_changed_at: float}> */
    private array $unitProgressHistory = [];

    /**
     * @param ?callable(): float $clock
     */
    public function __construct(
        private readonly FahSchedulerPolicy $policy = new FahSchedulerPolicy(),
        ?callable $clock = null,
    ) {
        $this->clock = $clock !== null
            ? $clock(...)
            : static fn (): float => microtime(true);
    }

    /**
     * @return array{action: string, reason: string, workload_id: string}
     */
    public function onWorkloadStarting(
        string $workloadId,
        bool $fahCurrentlyFolding,
        ?float $nowSeconds = null,
    ): array {
        $now = $nowSeconds ?? ($this->clock)();
        $this->evictExpiredLeases($now);
        $this->activeWorkloads[$workloadId] = $now + $this->policy->maxWorkloadLeaseSeconds;

        if ($fahCurrentlyFolding) {
            $this->pausedByRigmesh = true;

            return [
                'action' => 'pause_fah',
                'reason' => 'workload_starting',
                'workload_id' => $workloadId,
            ];
        }

        return [
            'action' => 'noop',
            'reason' => 'fah_already_paused',
            'workload_id' => $workloadId,
        ];
    }

    public function onWorkloadFinished(string $workloadId, ?float $nowSeconds = null): void
    {
        $now = $nowSeconds ?? ($this->clock)();
        unset($this->activeWorkloads[$workloadId]);
        $this->lastWorkloadFinishedAt = $now;
        $this->evictExpiredLeases($now);
    }

    /**
     * @param array<string, mixed> $telemetry
     * @return array{action: string, reason: string}
     */
    public function evaluateResume(
        array $telemetry,
        bool $fahPaused,
        ?float $nowSeconds = null,
    ): array {
        $now = $nowSeconds ?? ($this->clock)();
        $this->evictExpiredLeases($now);

        if (!$fahPaused) {
            $this->pausedByRigmesh = false;

            return [
                'action' => 'noop',
                'reason' => 'already_folding',
            ];
        }

        if (!$this->pausedByRigmesh) {
            return [
                'action' => 'hold',
                'reason' => 'manual_pause_preserved',
            ];
        }

        if ($this->activeWorkloads !== []) {
            return [
                'action' => 'hold',
                'reason' => 'workload_active',
            ];
        }

        if (
            $this->lastWorkloadFinishedAt !== null
            && ($now - $this->lastWorkloadFinishedAt) < $this->policy->resumeCooldownSeconds
        ) {
            return [
                'action' => 'hold',
                'reason' => 'cooldown_active',
            ];
        }

        $thermalCelsius = isset($telemetry['thermal_celsius']) && is_numeric($telemetry['thermal_celsius'])
            ? (float) $telemetry['thermal_celsius']
            : null;
        $gpuUtilPct = isset($telemetry['gpu_utilization_pct']) && is_numeric($telemetry['gpu_utilization_pct'])
            ? (float) $telemetry['gpu_utilization_pct']
            : null;
        $vramFreeMb = isset($telemetry['gpu_vram_free_mb']) && is_numeric($telemetry['gpu_vram_free_mb'])
            ? (int) $telemetry['gpu_vram_free_mb']
            : null;
        $vramTotalMb = isset($telemetry['gpu_vram_total_mb']) && is_numeric($telemetry['gpu_vram_total_mb'])
            ? (int) $telemetry['gpu_vram_total_mb']
            : null;

        $vramMissing = $this->policy->minResumeFreeVramMb !== null
            ? $vramFreeMb === null
            : ($vramFreeMb === null || $vramTotalMb === null || $vramTotalMb <= 0);

        if (
            !$this->policy->allowResumeWhenTelemetryMissing
            && ($thermalCelsius === null || $gpuUtilPct === null || $vramMissing)
        ) {
            return [
                'action' => 'hold',
                'reason' => 'telemetry_unavailable',
            ];
        }

        if ($thermalCelsius !== null && $thermalCelsius > $this->policy->maxResumeThermalCelsius) {
            return [
                'action' => 'hold',
                'reason' => 'thermal_hold',
            ];
        }

        if ($gpuUtilPct !== null && $gpuUtilPct > $this->policy->maxResumeGpuUtilPct) {
            return [
                'action' => 'hold',
                'reason' => 'gpu_busy',
            ];
        }

        if ($this->policy->minResumeFreeVramMb !== null) {
            if ($vramFreeMb !== null && $vramFreeMb < $this->policy->minResumeFreeVramMb) {
                return [
                    'action' => 'hold',
                    'reason' => 'vram_occupied',
                ];
            }
        } elseif ($vramFreeMb !== null && $vramTotalMb !== null && $vramTotalMb > 0) {
            $freeRatio = $vramFreeMb / $vramTotalMb;
            if ($freeRatio < $this->policy->minResumeFreeVramRatio) {
                return [
                    'action' => 'hold',
                    'reason' => 'vram_occupied',
                ];
            }
        }

        $this->pausedByRigmesh = false;

        return [
            'action' => 'resume_fah',
            'reason' => 'thermals_and_vram_clear',
        ];
    }

    /**
     * @param array<string, mixed> $telemetry
     * @param array<string, mixed> $fahStatus
     * @return list<array<string, mixed>>
     */
    public function evaluateAlerts(
        array $telemetry,
        array $fahStatus,
        ?float $nowSeconds = null,
    ): array {
        $now = $nowSeconds ?? ($this->clock)();
        $alerts = [];

        $thermalCelsius = isset($telemetry['thermal_celsius']) && is_numeric($telemetry['thermal_celsius'])
            ? (float) $telemetry['thermal_celsius']
            : null;

        if ($thermalCelsius !== null && $thermalCelsius >= $this->policy->alertThermalCelsius) {
            if ($this->canEmitAlert('fah.alert.thermal', $now)) {
                $this->lastAlertAt['fah.alert.thermal'] = $now;
                $alerts[] = PrivacySanitizer::sanitizeArray([
                    'type' => 'fah.alert.thermal',
                    'severity' => 'warning',
                    'thermal_celsius' => round($thermalCelsius, 2),
                    'threshold_celsius' => round($this->policy->alertThermalCelsius, 2),
                    'timestamp' => $now,
                ]);
            }
        } else {
            unset($this->lastAlertAt['fah.alert.thermal']);
        }

        $isPaused = (bool) ($fahStatus['paused'] ?? false);
        $explicitStalledUnits = max(0, (int) ($fahStatus['stalled_units'] ?? 0));
        $stalledDetected = $explicitStalledUnits > 0;
        $stalledUnitIds = [];

        $units = is_array($fahStatus['units'] ?? null) ? $fahStatus['units'] : [];
        $seenUnitIds = [];

        foreach ($units as $idx => $unit) {
            if (!is_array($unit)) {
                continue;
            }

            $unitId = (string) ($unit['unit_id'] ?? $unit['id'] ?? ('unit-' . $idx));
            $seenUnitIds[$unitId] = true;

            if ((bool) ($unit['stalled'] ?? false)) {
                $stalledDetected = true;
                $stalledUnitIds[] = $unitId;
                continue;
            }

            $state = strtoupper(trim((string) ($unit['state'] ?? '')));
            $unitPausedOrDone = $isPaused
                || in_array($state, ['PAUSE', 'PAUSED', 'FINISH', 'FINISHED', 'DUMP', 'DUMPED', 'WAIT'], true);

            if ($unitPausedOrDone) {
                unset($this->unitProgressHistory[$unitId]);
                continue;
            }

            $isRunning = $state === 'RUN'
                || $state === 'RUNNING'
                || ($state === '' && (bool) ($fahStatus['folding'] ?? false));

            if (!$isRunning || !isset($unit['progress_pct']) || !is_numeric($unit['progress_pct'])) {
                continue;
            }

            $progress = (float) $unit['progress_pct'];
            $previous = $this->unitProgressHistory[$unitId] ?? null;

            if ($previous === null || abs($previous['progress'] - $progress) > 1e-6) {
                $this->unitProgressHistory[$unitId] = [
                    'progress' => $progress,
                    'last_changed_at' => $now,
                ];
            } elseif (($now - $previous['last_changed_at']) >= $this->policy->stallTimeoutSeconds) {
                $stalledDetected = true;
                $stalledUnitIds[] = $unitId;
            }
        }

        foreach (array_keys($this->unitProgressHistory) as $trackedUnitId) {
            if (!isset($seenUnitIds[$trackedUnitId])) {
                unset($this->unitProgressHistory[$trackedUnitId]);
            }
        }

        if ($stalledDetected) {
            if ($this->canEmitAlert('fah.alert.stall', $now)) {
                $this->lastAlertAt['fah.alert.stall'] = $now;
                $uniqueUnitIds = array_values(array_unique($stalledUnitIds));
                $alerts[] = PrivacySanitizer::sanitizeArray([
                    'type' => 'fah.alert.stall',
                    'severity' => 'warning',
                    'stalled_units' => max($explicitStalledUnits, count($uniqueUnitIds)),
                    'unit_ids' => $uniqueUnitIds,
                    'stall_timeout_seconds' => $this->policy->stallTimeoutSeconds,
                    'timestamp' => $now,
                ]);
            }
        } else {
            unset($this->lastAlertAt['fah.alert.stall']);
        }

        return $alerts;
    }

    public function isPausedByRigmesh(): bool
    {
        return $this->pausedByRigmesh;
    }

    /**
     * @return list<string>
     */
    public function activeWorkloadIds(): array
    {
        return array_values(array_map('strval', array_keys($this->activeWorkloads)));
    }

    public function lastWorkloadFinishedAt(): ?float
    {
        return $this->lastWorkloadFinishedAt;
    }

    private function evictExpiredLeases(float $now): void
    {
        foreach ($this->activeWorkloads as $workloadId => $leaseExpiresAt) {
            if ($now >= $leaseExpiresAt) {
                unset($this->activeWorkloads[$workloadId]);
            }
        }
    }

    private function canEmitAlert(string $alertKey, float $now): bool
    {
        if (!isset($this->lastAlertAt[$alertKey])) {
            return true;
        }

        return ($now - $this->lastAlertAt[$alertKey]) >= $this->policy->alertCooldownSeconds;
    }
}
