from typing import override

from mqns.network.consumer.consumer import Consumer
from mqns.network.ll import QubitConsumeEvent


class CClassConsumer(Consumer):
    """
    Reactive Correction (C Class) consumer application.

    The qubit is used as soon as entanglement success is heralded.
    Pauli corrections are tracked in a classical frame and not physically applied.
    """

    @override
    def on_consume(self, event: QubitConsumeEvent) -> None:
        self.consume(event.qubit, event.epr, event.req_id)
