<?php

declare(strict_types=1);

namespace Valgorithms\Rigmesh\Placement;

/**
 * Stateful hysteresis, cooldown, exponential backoff, and instant local fallback controller.
 */
final class MigrationPlanner
{
    private ?float $degradedSince = null;
    private ?float $healthySince = null;
    private float $lastReturnAt = -INF;
    private float $returnCooldownSeconds;
    private float $blockedUntil = -INF;
    private int $consecutiveLate = 0;
    private bool $usingRemote = false;

    public function __construct(
        private readonly float $holdSeconds = 2.0,
        private readonly float $baseReturnCooldownSeconds = 30.0,
        private readonly float $maxReturnCooldownSeconds = 600.0,
        private readonly int $maxConsecutiveLate = 3,
    ) {
        $this->returnCooldownSeconds = $baseReturnCooldownSeconds;
    }

    public function isUsingRemote(): bool
    {
        return $this->usingRemote;
    }

    public function currentCooldownSeconds(): float
    {
        return $this->returnCooldownSeconds;
    }

    /**
     * Record a healthy/degraded sample and decide whether to migrate to/from remote.
     * Returns true when active target should be remote, false when local.
     */
    public function update(bool $remoteBeneficial, float $nowSeconds): bool
    {
        if ($this->usingRemote) {
            if (!$remoteBeneficial) {
                $this->healthySince = null;
                $this->degradedSince ??= $nowSeconds;
                if (($nowSeconds - $this->degradedSince) >= $this->holdSeconds) {
                    $this->switchBackToLocal($nowSeconds);
                }
            } else {
                $this->degradedSince = null;
                $this->consecutiveLate = 0;
                if (($nowSeconds - $this->lastReturnAt) > 120.0) {
                    $this->returnCooldownSeconds = $this->baseReturnCooldownSeconds;
                }
            }

            return $this->usingRemote;
        }

        if (!$remoteBeneficial || $nowSeconds < $this->blockedUntil) {
            $this->healthySince = null;

            return false;
        }

        $this->healthySince ??= $nowSeconds;
        if (($nowSeconds - $this->healthySince) >= $this->holdSeconds) {
            $this->usingRemote = true;
            $this->healthySince = null;
            $this->degradedSince = null;
            $this->consecutiveLate = 0;
            $this->lastReturnAt = $nowSeconds;
        }

        return $this->usingRemote;
    }

    /**
     * Record a timeout/late response or disconnect. Disconnects immediately fall back to local;
     * repeated consecutive late responses trigger fallback with exponential backoff.
     *
     * @return bool True if caller should immediately fall back to local for this item.
     */
    public function recordFailure(bool $disconnected, float $nowSeconds): bool
    {
        $this->consecutiveLate++;
        if ($disconnected || $this->consecutiveLate >= $this->maxConsecutiveLate) {
            $this->switchBackToLocal($nowSeconds);
        }

        return true;
    }

    private function switchBackToLocal(float $nowSeconds): void
    {
        if ($this->usingRemote && ($nowSeconds - $this->lastReturnAt) < 60.0) {
            $this->returnCooldownSeconds = min($this->maxReturnCooldownSeconds, $this->returnCooldownSeconds * 2.0);
        }
        $this->usingRemote = false;
        $this->degradedSince = null;
        $this->healthySince = null;
        $this->consecutiveLate = 0;
        $this->blockedUntil = $nowSeconds + $this->returnCooldownSeconds;
    }
}
