"""
Consumer Applications
=====================

This package provides consumer applications, which consume end-to-end entanglements delivered by the
:py:class:`~mqns.network.fw.Forwarder` via :py:class:`~mqns.network.ll.QubitConsumeEvent`.
Each end node consumes its own qubit, and the consumption is recorded in :py:class:`RequestCounters`.

Application Classes
-------------------

The application class describes when an end node may consume its qubit of an end-to-end entanglement.
See `Optimizing Timing of High-Success-Probability Quantum Repeaters <https://arxiv.org/abs/1701.04586>`_
and `A Quantum Network Architecture <https://datatracker.ietf.org/doc/draft-van-meter-qirg-quantum-network-architecture/>`_.

* :py:class:`TClassConsumer` (Deterministic, e.g. full teleportation):
  the entangled pair must be physically corrected before use.
  This is the default consumer.
* :py:class:`CClassConsumer` (Reactive Correction, e.g. cluster state generation, stabilizer-based computation):
  the qubit is used as soon as entanglement success is heralded,
  while Pauli corrections are tracked in a classical frame and not applied.
* :py:class:`BClassConsumer` (Post-Selected, e.g. QKD, entanglement verification):
  each end node measures its qubit without waiting for swap heralding, releasing the memory qubit early;
  failed attempts are discarded by post-selection when heralding arrives.

:py:class:`Consumer` is the base class of all consumer applications and cannot be constructed directly.
"""

from mqns.network.consumer.b_class import BClassConsumer
from mqns.network.consumer.c_class import CClassConsumer
from mqns.network.consumer.consumer import Consumer, RequestCounters, RequestLike
from mqns.network.consumer.input import ConsumerInput, parse_consumer
from mqns.network.consumer.t_class import TClassConsumer, TClassConsumerInitKwargs

__all__ = [
    "BClassConsumer",
    "CClassConsumer",
    "Consumer",
    "ConsumerInput",
    "parse_consumer",
    "RequestCounters",
    "RequestLike",
    "TClassConsumer",
    "TClassConsumerInitKwargs",
]

for name in __all__:
    if name in ("ConsumerInput",):
        continue
    globals()[name].__module__ = __name__
