<?php

declare(strict_types=1);

namespace Valgorithms\Rigmesh\Placement;

use Valgorithms\Rigmesh\Protocol\Dto\CapabilityMatchResult;
use Valgorithms\Rigmesh\Protocol\Dto\CapabilityRequirement;
use Valgorithms\Rigmesh\Protocol\Dto\NodeCapabilityProfile;
use Valgorithms\Rigmesh\Protocol\Enum\CapabilityScope;
use Valgorithms\Rigmesh\Protocol\Enum\DeviceKind;
use Valgorithms\Rigmesh\Protocol\Enum\Provenance;

/**
 * Evaluates whether a node satisfies a CapabilityRequirement (vendor/brand, device kind,
 * backend API, required ALL-of/ANY-of features, OS environment, and single-device VRAM floor).
 */
final class CapabilityMatcher
{
    public function evaluate(
        NodeCapabilityProfile $profile,
        CapabilityRequirement $requirement,
        CapabilityScope $requiredScope = CapabilityScope::Compute,
    ): CapabilityMatchResult {
        $missing = [];

        if (!$profile->healthy) {
            $missing[] = 'unhealthy_peer';
        }

        if (!$profile->isLocal && !in_array($requiredScope, $profile->offeredScopes, true)) {
            $missing[] = "missing_scope:{$requiredScope->value}";
        }

        if ($requirement->requiredOsEnvs !== [] && !in_array($profile->osEnv, $requirement->requiredOsEnvs, true)) {
            $missing[] = "unsupported_os_env:{$profile->osEnv->value}";
        }

        $allFeatures = $profile->allFeatures();
        foreach ($requirement->requiredFeatures as $feature) {
            $norm = CapabilityRequirement::normalizeToken($feature);
            if ($norm !== '' && !in_array($norm, $allFeatures, true)) {
                $missing[] = "missing_feature:{$norm}";
            }
        }

        if ($requirement->requiredAnyFeatures !== []) {
            $normalizedAny = array_values(array_filter(array_map(
                static fn (string $f): string => CapabilityRequirement::normalizeToken($f),
                $requirement->requiredAnyFeatures,
            )));
            $anyMatched = false;
            foreach ($normalizedAny as $norm) {
                if (in_array($norm, $allFeatures, true)) {
                    $anyMatched = true;
                    break;
                }
            }
            if ($normalizedAny !== [] && !$anyMatched) {
                $missing[] = 'missing_any_feature:' . implode('|', $normalizedAny);
            }
        }

        $normalizedBackends = array_values(array_filter(array_map(
            static fn (string $b): string => CapabilityRequirement::normalizeToken($b),
            $requirement->requiredBackends,
        )));

        $hasDeviceConstraints = $requirement->requiredVendors !== []
            || $requirement->requiredDeviceKinds !== []
            || $normalizedBackends !== []
            || $requirement->minMemoryBytes !== null;

        $matchedDeviceIds = [];
        if ($hasDeviceConstraints) {
            $anyVendor = false;
            $anyKind = false;
            $anyBackend = false;
            $anyMemory = false;

            foreach ($profile->devices as $device) {
                $vendorOk = $requirement->requiredVendors === [];
                if (!$vendorOk) {
                    foreach ($requirement->requiredVendors as $reqVendor) {
                        if (CapabilityRequirement::vendorMatches($device->vendor, $device->name, $reqVendor)) {
                            $vendorOk = true;
                            break;
                        }
                    }
                }
                if ($vendorOk) {
                    $anyVendor = true;
                }

                $kindOk = $requirement->requiredDeviceKinds === []
                    || in_array($device->kind, $requirement->requiredDeviceKinds, true);
                if ($kindOk) {
                    $anyKind = true;
                }

                $backendOk = $normalizedBackends === []
                    || in_array(CapabilityRequirement::normalizeToken($device->backend), $normalizedBackends, true);
                if ($backendOk) {
                    $anyBackend = true;
                }

                $memoryOk = $requirement->minMemoryBytes === null
                    || ($device->memoryBytes !== null && $device->memoryBytes >= $requirement->minMemoryBytes);
                if ($memoryOk) {
                    $anyMemory = true;
                }

                if ($vendorOk && $kindOk && $backendOk && $memoryOk) {
                    $matchedDeviceIds[] = $device->id;
                }
            }

            if ($matchedDeviceIds === []) {
                if (!$anyVendor && $requirement->requiredVendors !== []) {
                    $missing[] = 'missing_vendor:' . implode('|', array_map(
                        static fn (string $v): string => CapabilityRequirement::normalizeVendor($v),
                        $requirement->requiredVendors,
                    ));
                }
                if (!$anyKind && $requirement->requiredDeviceKinds !== []) {
                    $missing[] = 'missing_device_kind:' . implode('|', array_map(
                        static fn (DeviceKind $k): string => $k->value,
                        $requirement->requiredDeviceKinds,
                    ));
                }
                if (!$anyBackend && $normalizedBackends !== []) {
                    $missing[] = 'missing_backend:' . implode('|', $normalizedBackends);
                }
                if (!$anyMemory && $requirement->minMemoryBytes !== null) {
                    $missing[] = "insufficient_memory_bytes:{$requirement->minMemoryBytes}";
                }
                if ($anyVendor && $anyKind && $anyBackend && $anyMemory) {
                    $missing[] = 'no_single_device_matches_all_constraints';
                }
            }
        } else {
            foreach ($profile->devices as $device) {
                $matchedDeviceIds[] = $device->id;
            }
        }

        $score = 0;
        foreach ($requirement->preferredFeatures as $prefFeat) {
            $norm = CapabilityRequirement::normalizeToken($prefFeat);
            if ($norm !== '' && in_array($norm, $allFeatures, true)) {
                $score += 10;
            }
        }
        foreach ($requirement->preferredVendors as $prefVendor) {
            foreach ($profile->devices as $device) {
                if (CapabilityRequirement::vendorMatches($device->vendor, $device->name, $prefVendor)) {
                    $score += 10;
                    break;
                }
            }
        }
        $score += match ($profile->provenance) {
            Provenance::Measured => 5,
            Provenance::Simulated => 2,
            Provenance::Untested => 0,
        };

        return new CapabilityMatchResult(
            peerId: $profile->peerId,
            capable: $missing === [],
            isLocal: $profile->isLocal,
            matchedDeviceIds: $matchedDeviceIds,
            missingRequirements: array_values(array_unique($missing)),
            preferenceScore: $score,
            estimatedRttMs: $profile->estimatedRttMs,
            provenance: $profile->provenance,
        );
    }
}
