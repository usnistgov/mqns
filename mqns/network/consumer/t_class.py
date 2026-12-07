from typing import TypedDict, Unpack, override

from mqns.entity.memory import MemoryQubit, QubitState
from mqns.models.delay import DelayInput, parse_delay
from mqns.models.epr import Entanglement
from mqns.models.error import PerfectErrorModel
from mqns.models.error.input import ErrorModelInputBasic, parse_error
from mqns.network.consumer.consumer import Consumer
from mqns.network.ll import QubitConsumeEvent
from mqns.simulator import func_to_event


class TClassConsumerInitKwargs(TypedDict, total=False):
    correction_delay: DelayInput
    """Pauli correction delay model, default is zero."""
    correction_error: ErrorModelInputBasic
    """Pauli correction error model, default is perfect."""


class TClassConsumer(Consumer):
    """
    Deterministic (T Class) consumer application.

    The entangled pair must be physically corrected before use.
    The Pauli correction is applied by the end node at the ``dst`` side of the end-to-end entanglement,
    taking ``correction_delay`` and incurring ``correction_error``.
    Memory decay continues during the correction.
    If the qubit decoheres before the correction completes, the entanglement is not consumed.
    """

    def __init__(self, **kwargs: Unpack[TClassConsumerInitKwargs]):
        super().__init__()
        self.correction_delay = parse_delay(kwargs.get("correction_delay", 0))
        """Pauli correction delay model."""
        self.correction_error = parse_error(kwargs.get("correction_error"), PerfectErrorModel, -1)
        """Pauli correction error model."""

    @override
    def on_consume(self, event: QubitConsumeEvent) -> None:
        assert event.qubit is not None, "TClassConsumer does not measure early"
        if event.epr.dst is not self.node:
            self.consume(event.qubit, event.epr, event.req_id)
            return

        finish_time = event.t + self.correction_delay.calculate()
        if finish_time > event.t:
            self.log_debug("correction start for request %s, finish-time=%s: %s", event.req_id, finish_time, event.epr)
            self.simulator.sched(
                func_to_event(finish_time, self._finish_correction, event.qubit, event.epr, event.req_id, event.qubit.key)
            )
            return
        self._corrected_consume(event.qubit, event.epr, event.req_id)

    def _finish_correction(self, qubit: MemoryQubit, epr: Entanglement, req_id: int, key: str | None) -> None:
        if qubit.state is not QubitState.CONSUME or qubit.key != key:
            # Qubit decohered and was released by the forwarder during correction.
            self.log_debug("correction lost for request %s: %s", req_id, epr)
            return
        self._corrected_consume(qubit, epr, req_id)

    def _corrected_consume(self, qubit: MemoryQubit, epr: Entanglement, req_id: int) -> None:
        epr.apply_error(self.correction_error)
        self.consume(qubit, epr, req_id)
