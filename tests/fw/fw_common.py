import functools
import itertools
from collections.abc import Callable, Iterable
from typing import Literal, NamedTuple

from mqns.entity.memory import QubitState
from mqns.entity.node import Application, QNode
from mqns.entity.qchannel import LinkArchAlways, LinkArchDimBk
from mqns.models.epr import Entanglement
from mqns.network.builder import NetworkBuilder
from mqns.network.fw import Forwarder
from mqns.network.fw.fw_swap import ForwarderSwapProc
from mqns.network.ll import LinkLayer, LLActivateEvent, QubitEntangledEvent, QubitReleasedEvent
from mqns.network.network import QuantumNetwork, TimingPhase, sync_phase_handler
from mqns.network.protocol.consumer import Consumer
from mqns.simulator import Simulator, Time, event_handler, func_to_event
from mqns.utils import AutoIncrementIdentifier, log, rng, unwrap


class QubitReleaseRecord(NamedTuple):
    t: Time
    addr: int
    ch_peer: str


class MinLinkLayer(Application[QNode]):
    """
    Minimal LinkLayer application with these features:

    * Save ``ll.OnAttemptSuccess`` callback for use in ``provide_entanglements``.
    * In SYNC timing, clear memory upon exiting INTERNAL phase.
    * When a qubit is released, it is reset to RAW state.
    """

    def __init__(self):
        super().__init__()
        self.last_gid_by_peer: dict[str, int] = {}
        """Group identifier in the last LLActivateEvent keyed by peer node name."""
        self.on_attempt_success_by_peer: dict[str, Callable[[Entanglement], None]] = {}
        """LinkLayer OnAttemptSuccess callback keyed by peer node name."""
        self.release_history: list[QubitReleaseRecord] = []
        """Qubit address and release time."""

    @sync_phase_handler(TimingPhase.INTERNAL, False)
    def sync_internal_exit(self) -> None:
        self.node.memory.clear()

    @event_handler
    def handle_ll_activate(self, event: LLActivateEvent) -> None:
        self.last_gid_by_peer[event.peer.name] = event.gid
        if event.is_primary:
            self.on_attempt_success_by_peer[event.peer.name] = functools.partial(
                event.on_attempt_success,
                event.ch,
                event.peer,
                event.gid,
            )

    @event_handler
    def handle_qubit_released(self, event: QubitReleasedEvent) -> None:
        mq = event.qubit
        self.release_history.append(QubitReleaseRecord(event.t, mq.addr, unwrap(mq.partner).ch_peer))
        self.log_debug("RELEASE %s", event.qubit)
        event.qubit.state = QubitState.RAW

    @property
    def last_release_t(self) -> Time:
        """Retrieve the timestamp of last release event."""
        if not self.release_history:
            return Time.SENTINEL
        return self.release_history[-1].t


LA_ALWAYS = LinkArchAlways(LinkArchDimBk())


def make_network(
    b: NetworkBuilder,
    *,
    swap_table_leak_tol=0,
    end_time=10.0,
) -> tuple[QuantumNetwork, Simulator]:
    """
    Finish building a network for unit testing.

    Args:
        b: NetworkBuilder with topology defined and applications installed.
        swap_table_leak_tol: ForwarderSwapProc memory leak tolerance.
        end_time: Simulation end time in seconds.
    """
    rng.reseed("env")
    ForwarderSwapProc.table_leak_tol = swap_table_leak_tol

    net = b.make_network()

    for node in net.nodes:
        if not node.get_apps(LinkLayer):
            node.add_apps(MinLinkLayer())

    simulator = Simulator(0.0, end_time, install_to=(log, net))
    return net, simulator


def print_node_counters(net: QuantumNetwork):
    for node in net.nodes:
        fw = node.get_app(Forwarder)
        cons = node.get_app(Consumer)
        print(f"{node.name} {fw.cnt}")
        for req_id, pcnt in cons.cnt.items():
            print(f"    #{req_id}: {pcnt}")


def check_fw_counters(net: QuantumNetwork, **kwargs: Iterable[int | Iterable[int]]) -> None:
    __tracebackhide__ = True
    errors: list[str] = []
    cnts = [(node.name, node.get_app(Forwarder).cnt) for node in net.nodes]
    for key, expected_vec in kwargs.items():
        for expected, (node, cnt) in zip(expected_vec, cnts, strict=True):
            actual = getattr(cnt, key)
            if isinstance(actual, list):
                actual = sum(actual)
            if actual != expected and (not isinstance(expected, Iterable) or actual not in expected):
                errors.append(f"{node}.{key} = {actual} != {expected}")
    assert not errors, "\n".join(errors)


_provide_entanglements_autoid = AutoIncrementIdentifier("Tpe_")


def provide_entanglements(
    *etgs: tuple[float | Iterable[float], Forwarder, Forwarder] | tuple[Iterable[float], Iterable[Forwarder]],
    gid: int | Literal["last"] = "last",
    transform_t: Callable[[float], float] = lambda t: t,
    fidelity=0.99,
) -> None:
    """
    Provide elementary entanglement(s) to the forwarders.

    Args:
        etgs: Entanglement creation time, forwarder on left side, forwarder on right side;
              or, list of times, linear chain of forwarders.
        transform_t: Transform timestamp from input unit to seconds; default is identity function i.e. input unit is seconds.
        fidelity: Initial fidelity.
    """

    def make_entangle(src: Forwarder, dst: Forwarder) -> None:
        nonlocal gid
        simulator = src.simulator
        t_creation = simulator.tc
        ch = src.node.get_qchannel(dst.node)
        la = ch.link_arch

        la.set(
            time_accuracy=simulator.accuracy,
            ch=ch,
            reset_time=0,
            tau_0=0,
            epr_type=src.network.epr_type,
        )

        ll_key = _provide_entanglements_autoid()
        epr = src.network.epr_type(
            decohere_time=t_creation + min(src.memory.t_cohere, dst.memory.t_cohere),
            fidelity_time=t_creation,
            src=src.node,
            dst=dst.node,
            mem_keys=(ll_key, ll_key),
            store_decays=(src.memory.time_decay, dst.memory.time_decay),
        )
        epr.fidelity = fidelity

        ll_gid = gid if type(gid) is int else -1
        if src_mll := src.node.get_apps(MinLinkLayer):
            on_attempt_success = src_mll[0].on_attempt_success_by_peer.get(dst.node.name)
            if on_attempt_success:
                on_attempt_success(epr)

            if gid == "last":
                ll_gid = src_mll[0].last_gid_by_peer[dst.node.name]

        for node, peer, d_notify in (src, dst, la.d_notify_pri), (dst, src, la.d_notify_2nd):
            q, _ = next(node.memory.find(lambda _, v: v is None), (None, None))
            assert q is not None, f"insufficient qubits assigned to {ch}"
            q._state = QubitState.RESERVED
            q.key = ll_key
            node.memory.write(q.addr, epr)
            simulator.sched(QubitEntangledEvent(node.node, peer.node, ll_gid, q, t=t_creation + d_notify))

    def sched_entangle(t: float, src: Forwarder, dst: Forwarder) -> None:
        if t < 0:
            return
        simulator = src.simulator
        simulator.sched(func_to_event(simulator.time(sec=transform_t(t)), make_entangle, src, dst))

    for etg in etgs:
        if len(etg) == 3:
            times, src, dst = etg
            if isinstance(times, int | float):
                sched_entangle(times, src, dst)
            else:
                for t in times:
                    sched_entangle(t, src, dst)
        else:
            times, fws = etg
            for t, (src, dst) in zip(times, itertools.pairwise(fws), strict=True):
                sched_entangle(t, src, dst)
