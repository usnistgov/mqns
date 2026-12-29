from typing import ClassVar, override

from mqns.network.consumer.consumer import Consumer
from mqns.network.ll import QubitConsumeEvent


class BClassConsumer(Consumer):
    """
    Post-Selected (B Class) consumer application.

    Each end node measures its qubit as soon as the qubit no longer needs to be held in memory, i.e., once
    the link-level entanglement and any purification on it are complete, without waiting for swap heralding.
    The memory qubit is released immediately, and memory decay stops on that side.
    When swap heralding arrives, a successful end-to-end entanglement is counted;
    a failed, expired, or discarded one is dropped by post-selection.

    Early measurement is not possible when a longer segment that includes this end node requires purification,
    or when the forwarder has no FIB path for the qubit (``MuxSchemeStatistical`` without path selection).
    In these cases, the qubit is measured upon end-to-end heralding, similar to ``CClassConsumer``.
    """

    measure_early: ClassVar[bool] = True

    @override
    def on_consume(self, event: QubitConsumeEvent) -> None:
        self.consume(event.qubit, event.epr, event.req_id)
