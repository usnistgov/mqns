from abc import abstractmethod
from collections.abc import MutableMapping
from typing import TYPE_CHECKING, Any, Final, Literal, NamedTuple, override

from mqns.entity.cchannel import ClassicPacket
from mqns.entity.memory import MemoryQubit, QubitState
from mqns.entity.node import QNode
from mqns.entity.qchannel import QuantumChannel
from mqns.models.epr import Entanglement
from mqns.network.ll.event import LLActivateEvent, QubitReleasedEvent
from mqns.simulator import Event, EventHandleSlot, Simulator, Time, func_to_event
from mqns.utils import LogSelfMixin, unwrap_cast

if TYPE_CHECKING:
    from mqns.network.ll.linklayer import LinkLayer


class ReserveMsg(NamedTuple):
    """
    Message between LinkLayers to request and accept qubit reservation for entanglement generation.
    """

    cmd: Literal["RESERVE_REQ", "RESERVE_ABORT", "RESERVE_RES"]
    """
    * RESERVE_REQ -- pri-to-2nd, request entanglement generation.
    * RESERVE_ABORT -- pri-to-2nd, cancel the reservation and abort entanglement generation.
    * RESERVE_RES -- 2nd-to-pri, accept entanglement generation.
    """
    gid: int
    """
    Group identifier.
    """
    key: str
    """
    Reservation key that uniquely identifies this reservation and the resulting entanglement.
    """

    def __repr__(self) -> str:
        return f"{self.cmd}({self.gid}, {self.key})"


class LLEntangleProc[G: LLGroup[Any]](LogSelfMixin):
    """
    Entanglement generation procedure of one quantum channel.
    """

    simulator: Final[Simulator]
    ll: Final["LinkLayer"]
    ch: Final[QuantumChannel]
    node: Final[QNode]
    peer: Final[QNode]
    _ch_repr: Final[str]  # pri-2nd

    groups_active: Final[MutableMapping[int, G]]
    """
    Groups that could initiate entanglements.
    """

    groups_draining: Final[MutableMapping[int, G]]
    """
    Groups that are pending deletion.
    """

    def __init__(self, ll: "LinkLayer", event: LLActivateEvent, *, ch_repr_attrs: tuple[Literal["node", "peer"], ...]):
        self.simulator = ll.simulator
        self.ll = ll
        self.ch = event.ch
        self.node = ll.node
        self.peer = event.peer
        self._ch_repr = "-".join(getattr(self, attr).name for attr in ch_repr_attrs)
        self.groups_active = {}
        self.groups_draining = {}

    def __repr__(self) -> str:
        return f"<{type(self).__name__} {self._ch_repr}>"

    def send_msg(self, msg: ReserveMsg) -> None:
        """Send a message to the peer node."""
        self.node.send_cpacket(self.peer, ClassicPacket(msg._asdict(), src=self.node, dest=self.peer))

    def group_activate(self, event: LLActivateEvent) -> None:
        """Activate a group within the channel."""
        gid = event.gid
        grp = self.groups_draining.pop(gid, None) or self.groups_active.get(gid)
        if grp:
            grp.delete_event.cancel()
        else:
            grp = self._group_create(event)

        grp.q_target = event.q_target
        grp.log_debug(
            "GROUP_ACTIVATE q_target=%s q_deficit=%s all-addrs=%s", grp.q_target, grp.q_deficit, list(grp.qubits.keys())
        )
        self._group_alloc_qubits(grp)

        self.groups_active[gid] = grp
        if self.node.timing.is_async():
            grp.sync_external_enter()

    @abstractmethod
    def _group_create(self, event: LLActivateEvent) -> G: ...

    def _group_alloc_qubits(self, grp: "LLGroup") -> None:
        if (n := grp.q_deficit) <= 0:
            return

        qubits = list(self.node.memory.find(lambda q, _: q.addr not in self.ll.group_by_mq))
        if len(qubits) < n:
            raise RuntimeError(f"{grp} has insufficient qubit allocation")

        for mq, _ in qubits[:n]:
            grp.q_alloc(mq)

    def group_deactivate(self, gid: int) -> None:
        """Deactivate a group within the channel."""
        try:
            grp = self.groups_active.pop(gid)
        except LookupError:
            raise ValueError(f"{self} does not have active group {gid}") from None
        self.groups_draining[gid] = grp
        grp.q_target = 0

        t_delete = grp.drain()
        self.simulator.sched(delete_event := func_to_event(t_delete, self._group_delete, gid))
        grp.delete_event.set(delete_event)
        grp.log_debug(
            "GROUP_DEACTIVATE t_delete=%s q_target=%s q_deficit=%s all-addrs=%s",
            t_delete,
            grp.q_target,
            grp.q_deficit,
            list(grp.qubits.keys()),
        )

        mq_raw = [mq for mq in grp.qubits.values() if mq.state is QubitState.RAW]
        for mq in mq_raw:
            grp.q_dealloc(mq)

    def _group_delete(self, gid: int) -> None:
        """Delete a group, scheduled when its draining is complete."""
        try:
            grp = self.groups_draining.pop(gid)
        except LookupError:
            raise ValueError(f"{self} does not have draining group {gid}") from None

        grp.delete_event.cancel()
        assert grp.q_target == 0
        assert len(grp.qubits) == 0, f"{grp}.qubits = {list(grp.qubits.values())}"
        grp.assert_is_drained()

        if len(self.groups_active) + len(self.groups_draining) == 0:
            self.ll.channel_delete(self)


class LLGroup[P: LLEntangleProc[Any]](LogSelfMixin):
    """
    A group of memory qubits allocated to generate elementary entanglements that serve a single purpose.
    """

    proc: Final[P]
    """Channel entangle procedure."""

    gid: Final[int]
    """Group identifier."""

    delete_event: Final[EventHandleSlot]
    """Delayed deletion event."""

    q_target: int
    """Desired quantity of qubits."""

    qubits: Final[MutableMapping[int, MemoryQubit]]
    """Allocated qubits, keyed by :py:attr:`.MemoryQubit.addr`."""

    def __init__(self, proc: P, gid: int):
        self.proc = proc
        self.gid = gid
        self.delete_event = EventHandleSlot()
        self.qubits = {}

    def __repr__(self) -> str:
        return f"<{type(self).__name__} {self.proc._ch_repr}, {self.gid}>"

    @property
    def q_deficit(self) -> int:
        """
        Desired quantity of qubits minus allocated quantity of qubits.
        If positive, more qubits should be allocated to this group.
        If negative, qubits reaching RELEASE should be deallocated from this group.
        """
        return self.q_target - len(self.qubits)

    def q_alloc(self, mq: MemoryQubit) -> None:
        """Allocate a qubit to the group."""
        self.qubits[mq.addr] = mq
        self.log_debug(
            "Q_ALLOC addr=%s q_target=%s q_deficit=%s all-addrs=%s",
            mq.addr,
            self.q_target,
            self.q_deficit,
            list(self.qubits.keys()),
        )
        self.proc.ll.group_by_mq[mq.addr] = self

    def q_dealloc(self, mq: MemoryQubit, *, if_excess=False) -> bool:
        """
        Deallocate a qubit from the group.

        Args:
            if_excess: If True, only deallocate when :py:attr:`.q_deficit` is negative.

        Returns:
            Whether deallocated.
        """
        if if_excess and self.q_deficit >= 0:
            return False

        del self.qubits[mq.addr]
        self.log_debug(
            "Q_DEALLOC addr=%s q_target=%s q_deficit=%s all-addrs=%s",
            mq.addr,
            self.q_target,
            self.q_deficit,
            list(self.qubits.keys()),
        )
        mq_grp = self.proc.ll.group_by_mq.pop(mq.addr)
        assert mq_grp is self, f"qubit {mq.addr} is prematurely reallocated to {mq_grp}"
        return True

    @abstractmethod
    def drain(self) -> Time:
        """
        Start draining the group during deactivation.

        Returns:
            When would draining be complete so the group can be deleted.
        """

    def _drain_time(self, since: Time) -> Time:
        # Drain duration is currently set to t_cohere.
        # This could be shortened as the procedure improves.
        return since + self.proc.node.memory.t_cohere

    @abstractmethod
    def assert_is_drained(self) -> None:
        """Verify that the group has been drained and can be deleted."""

    @abstractmethod
    def sync_external_enter(self) -> None:
        """
        Invoked in SYNC timing upon entering EXTERNAL phase,
        and in ASYNC timing when the group is added.
        """

    @abstractmethod
    def sync_external_exit(self) -> None:
        """
        Invoked in SYNC timing upon exiting EXTERNAL phase.
        """

    @abstractmethod
    def handle_release(self, event: QubitReleasedEvent) -> None: ...


class LLNotifyEvent(Event):
    def __init__(self, t: Time, node: QNode, peer: QNode, gid: int, key: str, epr: Entanglement):
        assert epr.decohere_time > t
        super().__init__(t, f"{unwrap_cast(epr.src).name}-{unwrap_cast(epr.dst).name}, gid={gid}, key={key}, epr={epr.name}")
        self.node = node
        self.peer = peer
        self.gid = gid
        self.key = key
        self.epr = epr

    @override
    def invoke(self) -> None:
        self.node.handle(self)
