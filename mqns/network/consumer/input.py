import copy
from collections.abc import Callable
from typing import Literal

from mqns.network.consumer.b_class import BClassConsumer
from mqns.network.consumer.c_class import CClassConsumer
from mqns.network.consumer.consumer import Consumer
from mqns.network.consumer.t_class import TClassConsumer

type ConsumerInput = Consumer | Callable[[], Consumer] | Literal["B", "C", "T"] | None
"""
Input to ``parse_consumer``.

Acceptable types:

* ``None``: ``TClassConsumer`` with default parameters.
* ``"B"``, ``"C"``, or ``"T"``: consumer of this application class with default parameters.
* ``Consumer`` instance: cloned, so that it can be installed onto multiple nodes.
* Callable, such as a ``Consumer`` subclass or a lambda: invoked to construct a ``Consumer``.
"""


def parse_consumer(input: ConsumerInput) -> Consumer:
    """Parse consumer input, returning a new ``Consumer`` instance."""
    match input:
        case None | "T":
            return TClassConsumer()
        case "B":
            return BClassConsumer()
        case "C":
            return CClassConsumer()
        case Consumer():
            return copy.deepcopy(input)
        case _ if callable(input):
            return input()
    raise ValueError(f"unrecognized ConsumerInput: {input!r}")
