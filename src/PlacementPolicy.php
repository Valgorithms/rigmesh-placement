<?php

declare(strict_types=1);

namespace Valgorithms\Rigmesh\Placement;

final readonly class PlacementPolicy
{
    public function __construct(
        public int $minSamples = 5,
        public float $minLatencyImprovementRatio = 0.10,
        public float $contentionGpuThreshold = 75.0,
        public float $contentionCpuThreshold = 85.0,
        public float $minContentionReliefRatio = 0.25,
        public bool $overrideStayLocalOnUnknown = false,
        public bool $allowSameHostContentionRelief = false,
    ) {
    }
}
