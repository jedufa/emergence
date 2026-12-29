"""Non-dispatching ERG preflight for the shared D2 research mechanism.

Local parity and a commissioned ERG template are separate obligations.
The vector4 rehearsal, historical allocation and grants cover neither D2 route.
"""
from . import wire

TEMPLATES = {"duet.d2.cpu.v1": "cpu", "duet.d2.cuda.v1": "cuda"}
REASON = "D2 needs separate ERG commissioning, allocation and owner grants."


class Unavailable(wire.Error):
    def __init__(self, preview):
        super().__init__(422, "capability_unavailable", REASON)
        self.preview = preview

    def body(self, request_id=None):
        return dict(super().body(request_id), preview=self.preview)


class Discovery:
    def __init__(self, revision):
        # Resolve the installed source at coordinator startup. Never accept a
        # source path, executable, build recipe or checkpoint from the network.
        self.revision = revision
        try:
            from examples.research.duet.shared import science
            from examples.research.duet.shared.capabilities import capabilities

            self.science = science
            matrix = capabilities()
            self.routes = matrix["routes"]
            if matrix["mechanism"] != science.SCHEMA or any(
                type(self.routes[b]["qualified"]) is not bool for b in TEMPLATES.values()
            ):
                raise ValueError("Incompatible D2 capability matrix")
            self.engine = science.source_sha256()
        except (ImportError, OSError, KeyError, TypeError, ValueError):
            # A partial D2 install cannot take the other studies offline.
            self.engine = None

    def templates(self):
        if self.engine is None:
            return
        for template, backend in TEMPLATES.items():
            yield dict(template=template, source_revision=self.revision,
                       engine_sha256=self.engine, enabled=False, reason=REASON,
                       execution_kind="gpu" if backend == "cuda" else "cpu",
                       parameter_schema_id="D2Parameters", analysis_ids=[],
                       rehearsal_required=True, rehearsal_state="required",
                       control_actions=[], resume_unit="none", checkpoint_branching=False)

    def guard(self, proposal):
        """Pass existing templates through. A D2 proposal can never enqueue."""
        backend = TEMPLATES.get(proposal["template"])
        if backend is None:
            return
        if self.engine is None:
            wire.fail(422, "capability_unavailable", "D2 source or capabilities are unavailable.")
        if proposal["source_revision"] != self.revision or proposal["engine_sha256"] != self.engine:
            wire.fail(409, "source_changed", "Check the installed D2 revision and engine digest.")
        if backend != proposal["parameters"]["backend"]:
            wire.fail(422, "backend_mismatch", "The D2 template must match the requested backend.")
        try:
            request = self.science.validate(proposal["parameters"])
        except ValueError:
            wire.fail(422, "unsupported_d2_design", "Check D2 bounds, checkpoint order and backend limits.")
        assignments = len(request["origins"]) * len(request["arms"])
        raise Unavailable(dict(
            admitted=False, backend=backend, source_revision=self.revision,
            engine_sha256=self.engine, local_qualified=self.routes[backend]["qualified"],
            semantic_sha256=self.science.semantic_sha256(request),
            execution_sha256=self.science.execution_sha256(request),
            assigned_rows=assignments, logical_world_ticks=assignments * request["total_ticks"],
        ))
