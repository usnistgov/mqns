import itertools
from abc import abstractmethod
from collections.abc import Iterable, MutableMapping
from typing import TYPE_CHECKING, Any, Final, Literal, NamedTuple, override

from mqns.entity.cchannel import ClassicPacket
from mqns.entity.memory import MemoryQubit, QubitState
from mqns.entity.node import QNode
from mqns.entity.qchannel import QuantumChannel
from mqns.models.epr import Entanglement
from mqns.network.ll.event import LLActivateEvent, QubitReleasedEvent
from mqns.simulator import Event, Simulator, Time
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
    groups: Final[MutableMapping[int, G]]

    def __init__(self, ll: "LinkLayer", event: LLActivateEvent, *, ch_repr_attrs: tuple[Literal["node", "peer"], ...]):
        self.simulator = ll.simulator
        self.ll = ll
        self.ch = event.ch
        self.node = ll.node
        self.peer = event.peer
        self._ch_repr = "-".join(getattr(self, attr).name for attr in ch_repr_attrs)
        self.groups = {}

    def __repr__(self) -> str:
        return f"<{type(self).__name__} {self._ch_repr}>"

    def send_msg(self, msg: ReserveMsg) -> None:
        """Send a message to the peer node."""
        self.node.send_cpacket(self.peer, ClassicPacket(msg._asdict(), src=self.node, dest=self.peer))

    def group_activate(self, event: LLActivateEvent) -> None:
        """Activate a group within the channel."""
        gid = event.gid
        grp = self.groups.get(gid)
        if grp is None:
            grp = self._group_create(event)
            self.groups[gid] = grp

        grp.q_target = event.q_target
        deficit = grp.q_deficit
        grp.log_debug("GROUP_ACTIVATE q_target=%s q_deficit=%s all-addrs=%s", grp.q_target, deficit, list(grp.qubits.keys()))
        if deficit < 0:
            grp.q_dealloc("auto")
        elif deficit > 0:
            grp.q_alloc("auto")
            if len(grp.qubits) != grp.q_target:
                raise RuntimeError(f"{grp} has insufficient qubit allocation")

        if self.node.timing.is_async():
            grp.sync_external_enter()

    @abstractmethod
    def _group_create(self, event: LLActivateEvent) -> G: ...

    def group_deactivate(self, gid: int) -> None:
        """Deactivate a group within the channel."""
        try:
            grp = self.groups[gid]
        except LookupError:
            raise ValueError(f"{self} does not have group {gid}") from None

        grp.q_target = 0
        grp.log_debug(
            "GROUP_DEACTIVATE q_target=%s q_deficit=%s all-addrs=%s", grp.q_target, grp.q_deficit, list(grp.qubits.keys())
        )
        grp.drain()
        grp.q_dealloc("auto")

    def group_delete_if_empty(self, grp: "LLGroup") -> None:
        """Delete the group if it is empty."""
        if grp.q_target > 0 or len(grp.qubits) > 0:
            return

        grp.assert_is_drained()
        del self.groups[grp.gid]

        if len(self.groups) == 0:
            self.ll.channel_delete(self)


class LLGroup[P: LLEntangleProc[Any]](LogSelfMixin):
    """
    A group of memory qubits allocated to generate elementary entanglements that serve a single purpose.
    """

    proc: Final[P]
    """Channel entangle procedure."""

    gid: Final[int]
    """Group identifier."""

    q_target: int
    """Desired quantity of qubits."""

    qubits: Final[MutableMapping[int, MemoryQubit]]
    """Allocated qubits, keyed by :py:attr:`.MemoryQubit.addr`."""

    def __init__(self, proc: P, gid: int):
        self.proc = proc
        self.gid = gid
        self.qubits = {}

    def __repr__(self) -> str:
        return f"<{type(self).__name__} {self.proc._ch_repr}, {self.gid}>"

    @property
    def q_deficit(self) -> int:
        """
        Desired quantity of qubits minus allocated quantity of qubits.
        If positive, more qubits should be allocated to this group.
        If negative, released qubits should be deallocated from this group.
        """
        return self.q_target - len(self.qubits)

    def q_alloc(self, qubits: Iterable[MemoryQubit] | Literal["auto"]) -> int:
        """
        Allocate qubit(s) to the group as long as :py:attr:`.q_deficit` is positive.

        Args:
            qubits: Qubits not allocated to any group.
                    "auto" means all unallocated qubits.

        Returns:
            How many qubits allocated.
        """
        proc = self.proc
        deficit = self.q_deficit
        if deficit <= 0:
            return 0

        if qubits == "auto":
            qubits = (mq for mq, _ in proc.node.memory.find(lambda q, _: q.addr not in proc.ll.group_by_mq))
        qubits = itertools.islice(qubits, deficit)
        addrs: list[int] = []
        for mq in qubits:
            addrs.append(mq.addr)
            self.qubits[mq.addr] = mq
            proc.ll.group_by_mq[mq.addr] = self

        self.log_debug(
            "Q_ALLOC addrs=%s q_target=%s q_deficit=%s all-addrs=%s",
            addrs,
            self.q_target,
            self.q_deficit,
            list(self.qubits.keys()),
        )
        return len(addrs)

    def q_dealloc(self, qubits: Iterable[MemoryQubit] | Literal["auto"]) -> int:
        """
        Deallocate qubit(s) from the group as long as :py:attr:`.q_deficit` is negative.
        If the group is being deactivated (:py:attr:`.q_target` is zero),
        deallocating the last qubit deletes the group.

        Args:
            qubits: Qubits allocated to this group in RAW state.
                    "auto" means all allocated qubits in RAW state.

        Returns:
            How many qubits deallocated.
        """
        proc = self.proc
        excess = -self.q_deficit
        if excess <= 0:
            proc.group_delete_if_empty(self)
            return 0

        if qubits == "auto":
            qubits = (mq for mq in self.qubits.values() if mq.state is QubitState.RAW)
        addrs = [mq.addr for mq in itertools.islice(qubits, excess)]
        for addr in addrs:
            del self.qubits[addr]
            mq_grp = proc.ll.group_by_mq.pop(addr)
            assert mq_grp is self, f"qubit {addr} is prematurely reallocated to {mq_grp}"

        self.log_debug(
            "Q_DEALLOC addrs=%s q_target=%s q_deficit=%s all-addrs=%s",
            addrs,
            self.q_target,
            self.q_deficit,
            list(self.qubits.keys()),
        )
        proc.group_delete_if_empty(self)
        return len(addrs)

    @abstractmethod
    def drain(self) -> None:
        """Start group deactivation by canceling any tasks that are cancelable."""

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
