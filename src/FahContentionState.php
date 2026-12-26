<?php

declare(strict_types=1);

namespace Valgorithms\Rigmesh\Placement;

/**
 * Snapshot of Folding@home contention, GPU load, VRAM, and thermal telemetry
 * consumed by ComputePlacementAdvisor when evaluating compute offloads.
 */
final readonly class FahContentionState
{
    public function __construct(
        public bool $isContending = false,
        public bool $foldingActive = false,
        public ?float $gpuUtilizationPct = null,
        public ?int $vramUsedMb = null,
        public ?int $vramTotalMb = null,
        public ?float $thermalCelsius = null,
        public int $activeUnitCount = 0,
        public float $totalPpd = 0.0,
    ) {
    }

    /**
     * @return array{
     *     is_contending: bool,
     *     folding_active: bool,
     *     gpu_utilization_pct: ?float,
     *     vram_used_mb: ?int,
     *     vram_total_mb: ?int,
     *     thermal_celsius: ?float,
     *     active_unit_count: int,
     *     total_ppd: float,
     * }
     */
    public function toArray(): array
    {
        return [
            'is_contending' => $this->isContending,
            'folding_active' => $this->foldingActive,
            'gpu_utilization_pct' => $this->gpuUtilizationPct,
            'vram_used_mb' => $this->vramUsedMb,
            'vram_total_mb' => $this->vramTotalMb,
            'thermal_celsius' => $this->thermalCelsius,
            'active_unit_count' => $this->activeUnitCount,
            'total_ppd' => $this->totalPpd,
        ];
    }

    /**
     * @param array<string, mixed> $data
     */
    public static function fromArray(array $data): self
    {
        return new self(
            isContending: (bool) ($data['is_contending'] ?? false),
            foldingActive: (bool) ($data['folding_active'] ?? false),
            gpuUtilizationPct: isset($data['gpu_utilization_pct']) && is_numeric($data['gpu_utilization_pct'])
                ? (float) $data['gpu_utilization_pct']
                : null,
            vramUsedMb: isset($data['vram_used_mb']) && is_numeric($data['vram_used_mb'])
                ? (int) $data['vram_used_mb']
                : null,
            vramTotalMb: isset($data['vram_total_mb']) && is_numeric($data['vram_total_mb'])
                ? (int) $data['vram_total_mb']
                : null,
            thermalCelsius: isset($data['thermal_celsius']) && is_numeric($data['thermal_celsius'])
                ? (float) $data['thermal_celsius']
                : null,
            activeUnitCount: max(0, (int) ($data['active_unit_count'] ?? 0)),
            totalPpd: max(0.0, (float) ($data['total_ppd'] ?? 0.0)),
        );
    }
}
