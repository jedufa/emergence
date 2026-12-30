"""Bind W32 effective observations to the resident request and durable sink.

The provider writes the running observation digest into the owner-verified
sink ID. The checkpoint seals the final sink receipt digest. This lets a fresh
owner check a prefix, including founder observations no longer recoverable
from the current population, without consulting released event envelopes.
"""
from __future__ import annotations

from collections.abc import Mapping, Sequence
from copy import deepcopy
from typing import Any

from .canonical import canonical_sha256
from .cuda_full_evolution_v2_perf_surface import direct_sparse_runtime_v2 as native
from .providers import CampaignProviderError
from .w32_execution_history_v1 import W32ExecutionHistory, verified_observations


def _advance(chain: str | None, digest: str) -> str:
    return canonical_sha256(["w32_ordered_dispatch_chain_v1", chain, digest])


def sink_receipt_id_v1(sample: str, durable_sha256: str, chain: str) -> str:
    return f"{sample}:{durable_sha256}:w32:{chain}"


class W32ExecutionProof:
    """Track only verified, ordered dispatch evidence on the direct sparse route."""

    def __init__(
        self, *, contract: Any, world_uids: tuple[int, ...], seed: int,
        capability_mask: int, native_control: Mapping[str, Any] | None,
        controls: Sequence[Mapping[str, Any]], control_set_sha256: str | None,
        loaded: Any, sink_id: str,
    ):
        self.start = contract.start_next_tick
        self.end = self.start + contract.total_ticks
        self.world_uids = world_uids
        self.mask = capability_mask
        self.sink_id = sink_id
        self.expected = {
            "schema_version": native.DIRECT_SPARSE_EXECUTION_RECEIPT_SCHEMA_V3,
            "owner_schema_version": native.DIRECT_SPARSE_OWNER_SCHEMA_V3,
            "artifact_sha256": loaded.artifact_sha256,
            "manifest_sha256": loaded.manifest_sha256,
            "device_identity": dict(loaded.device_identity),
            "profile_id": contract.profile_id,
            "B": contract.B,
            "native_control": native_control,
            "capability_mask": capability_mask,
        }
        self.projection = None
        self.boundary = None
        self.rows = None
        self.world_binding = None
        self.founders = None
        self.keys = (seed,) * contract.B
        if controls:
            try:
                self.projection = native.ScienceNativeWorldRuntimeProjectionV1.from_controls(controls)
                self.founders = self.projection.founder_binding_v1()
                self._resolve(self.start)
            except ValueError as exc:
                raise CampaignProviderError(f"W32 requested controls are invalid: {exc}") from exc
            if (self.projection.control_set_sha256 != control_set_sha256
                    or len(self.rows) != contract.B
                    or any(world.payload["time"].get("start_next_tick", 0) != self.start
                           or world.payload["time"].get("total_ticks") != contract.total_ticks
                           for world in self.projection.worlds)):
                raise CampaignProviderError("W32 request differs from the control set")
            self.keys = tuple(row[21] for row in self.rows)
            self.world_binding = {
                "schema_version": "eiel_science_native_world_runtime_binding_v1",
                "control_set_sha256": control_set_sha256,
                "founder_registry_sha256": self.projection.founder_registry_sha256,
            }
        self.history = W32ExecutionHistory(self.world_uids, self.start)
        self.chain = None
        self.previous: list = []
        self.receipt = None
        self.sink = None

    def _resolve(self, start: int) -> None:
        self.rows = self.projection.rows_at_tick(start)
        self.boundary = self.projection.next_boundary_after(start)

    def _check_schedule(self, value: Mapping[str, Any], start: int, end: int) -> None:
        if (tuple(value["ordered_world_uids"]) != self.world_uids
                or tuple(value["ordered_rng_keys"]) != self.keys
                or value["scalar_capability_mask"] != self.mask
                or end > self.end):
            raise ValueError("W32 execution differs from the physical batch")
        seeds = value["ordered_seed_words"]
        if self.projection is None:
            if seeds is not None:
                raise ValueError("W32 scalar owner unexpectedly used projected controls")
            return
        if self.boundary is not None and start >= self.boundary:
            self._resolve(start)
        if self.boundary is not None and end > self.boundary:
            raise ValueError("W32 dispatch crossed a scheduled control boundary")
        if seeds is None:
            raise ValueError("W32 projected seed table is absent")
        profiles = value["effective_profiles"]
        for row, index, words in zip(self.rows, value["ordered_profile_indices"], seeds, strict=True):
            if tuple(profiles[index]["control_words"] + words) != row:
                raise ValueError("W32 applied words differ from the requested schedule")

    def _check_binding(self, receipt: Mapping[str, Any]) -> None:
        binding = receipt.get("native_world_control")
        if self.world_binding is None:
            if binding is not None:
                raise ValueError("W32 unexpected world binding")
            return
        if not isinstance(binding, Mapping):
            raise ValueError("W32 world binding is missing")
        fields = dict(binding)
        application = fields.pop("founder_application", None)
        if fields != self.world_binding or not isinstance(application, Mapping):
            raise ValueError("W32 world binding differs from the plan")
        # A fresh owner records the application mode and carrier loci. A
        # restored owner rebinds the founder registry without applying it again.
        body = dict(application)
        digest = body.pop("binding_sha256", None)
        if digest != canonical_sha256(body):
            raise ValueError("W32 founder application seal differs")
        if "hereditary_identity_application_mode" in body:
            exact = [world.payload["initialization"].get("exact_natural_source_states")
                     is not None for world in self.projection.worlds]
            mode = ("exact_natural_full_genome_v1" if all(exact) else
                    "mixed_per_world_v1" if any(exact) else "registered_founder_profile_v1")
            if (body.pop("hereditary_identity_application_mode") != mode
                    or body.pop("preserved_trait_loci_by_world", None)
                    != [[] if flag else [0] for flag in exact]):
                raise ValueError("W32 founder application mode differs")
        if canonical_sha256(body) != self.founders["binding_sha256"]:
            raise ValueError("W32 founder application differs from the plan")

    def _verify_ack(
        self, receipt: object, sink: object, *, last: Mapping[str, Any],
        chain: str, expected_digest: str,
    ) -> None:
        if not isinstance(receipt, Mapping) or not isinstance(sink, Mapping):
            raise ValueError("W32 sink proof or execution receipt missing")
        start, end = last["start_next_absolute_tick"], last["end_next_absolute_tick"]
        ticks = end - start
        volume = ticks * len(self.world_uids)
        common = {
            "artifact_sha256": self.expected["artifact_sha256"],
            "manifest_sha256": self.expected["manifest_sha256"],
            "start_next_absolute_tick": start, "end_next_absolute_tick": end,
            "tick_count": ticks,
        }
        sample = f"dispatch-tick-{start:012d}-{end:012d}"
        body = dict(sink)
        digest = body.pop("receipt_sha256", None)
        if (digest != expected_digest or canonical_sha256(body) != digest
                or body.get("sink_id") != self.sink_id
                or body.get("schema_version") != native.DIRECT_SPARSE_DURABLE_SINK_RECEIPT_SCHEMA_V3
                or body.get("sample_id") != sample
                or body.get("world_uids") != list(self.world_uids)
                or body.get("sink_receipt_id") != sink_receipt_id_v1(
                    sample, body.get("durable_content_sha256"), chain
                ) or any(body.get(k) != v for k, v in common.items())):
            raise ValueError("W32 evidence does not match the checkpoint sink")
        fields = {
            **self.expected, **common, "sink_receipt_sha256": digest,
            "committed_next_absolute_tick": end, "enqueued_world_ticks": volume,
            "committed_world_ticks": volume, "runtime_status": "committed",
            "event_status": "exact_direct_sparse_content_sink_acknowledged",
            "event_content_sha256": body["dispatch_content_sha256"],
            "event_wire_abi": body["wire_abi"],
            "durable_envelope": {k: v for k, v in body.items() if k.startswith("durable_")},
        }
        actual = {k: receipt.get(k) for k in fields}
        if (canonical_sha256(actual) != canonical_sha256(fields)
                or canonical_sha256(receipt.get("effective_execution_v1")) != canonical_sha256(last)):
            raise ValueError("W32 committed receipt differs from the verified dispatch")
        self._check_binding(receipt)

    def restore(self, checkpoint: Any, previous: object, *, current: int) -> None:
        """A missing or inconsistent prefix blocks restoration, including at the terminal tick."""
        try:
            if (self.world_uids != checkpoint.world_uids or self.keys != checkpoint.rng_keys
                    or checkpoint.initial_next_absolute_tick != self.start
                    or checkpoint.advanced_ticks != current - self.start
                    or checkpoint.acknowledged_event_next_tick != current
                    or not self.start <= current <= self.end):
                raise ValueError("W32 checkpoint differs from requested tick or owners")
            if current == self.start:
                if checkpoint.last_sink_receipt_sha256 is not None:
                    raise ValueError("W32 initial checkpoint has an unexpected sink")
                return
            verified = (verified_observations(previous, expected_start=self.start)
                        if isinstance(previous, Mapping) else None)
            if verified is None or previous.get("next_absolute_tick") != current:
                raise ValueError("W32 checkpoint has no matching execution prefix")
            prior = verified["effective_execution_segments_v1"]
            chain = None
            for segment in prior:
                for group in segment:
                    rows = group["dispatches"]
                    for row in rows:
                        self._check_schedule(group["binding"], row["start_next_absolute_tick"],
                                             row["end_next_absolute_tick"])
                        chain = _advance(chain, row["receipt_sha256"])
            last = prior[-1][-1]
            receipt = previous["direct_sparse_execution_receipt"]
            sink = previous.get("w32_last_sink_v1")
            self._verify_ack(
                receipt, sink, last={**last["binding"], **last["dispatches"][-1]},
                chain=chain, expected_digest=checkpoint.last_sink_receipt_sha256,
            )
        except (ValueError, KeyError, TypeError, IndexError) as exc:
            raise CampaignProviderError(f"W32 resume evidence rejected: {exc}") from exc
        self.chain = chain
        self.previous = deepcopy(prior)
        self.receipt = deepcopy(receipt)
        self.sink = deepcopy(sink)
        self.history = W32ExecutionHistory(self.world_uids, current)

    def record(self, receipt: object, *, start: int, end: int) -> str:
        """Verify request conformance before the durable sink can acknowledge a dispatch."""
        try:
            value = receipt.get("effective_execution_v1") if isinstance(receipt, Mapping) else None
            self.history.record(value, start=start, end=end)
            self._check_schedule(value, start, end)
            self.chain = _advance(self.chain, value["receipt_sha256"])
        except (ValueError, KeyError, TypeError, IndexError) as exc:
            raise CampaignProviderError(f"W32 execution cannot be verified: {exc}") from exc
        return self.chain

    def snapshot(self, receipt: object) -> dict[str, Any]:
        """Freeze only this checkpoint's evidence, before any asynchronous settlement."""
        segments = list(self.previous)
        current = self.history.frontier
        if self.history.ranges:
            last = self.history.ranges[-1]
            try:
                self._verify_ack(
                    receipt, self.sink,
                    last={**last["binding"], **last["dispatches"][-1]},
                    chain=self.chain, expected_digest=self.sink.get("receipt_sha256"),
                )
            except (ValueError, KeyError, TypeError, AttributeError) as exc:
                raise CampaignProviderError(f"W32 checkpoint evidence rejected: {exc}") from exc
            segments.append(deepcopy(self.history.ranges))
        elif receipt is not None:
            raise CampaignProviderError("W32 receipt without a new dispatch")
        else:
            receipt = self.receipt
        if not segments:
            return {}
        return {
            "next_absolute_tick": current,
            "world_count": len(self.world_uids),
            "committed_world_ticks": (current - self.start) * len(self.world_uids),
            "direct_sparse_execution_receipt": receipt,
            "w32_last_sink_v1": self.sink,
            "effective_execution_segments_v1": segments,
            "effective_execution_start_next_tick": self.start,
        }
