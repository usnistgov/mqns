from collections.abc import Callable
from typing import TYPE_CHECKING, Any, Protocol

from mqns.entity.cchannel import ClassicCommandModule, ClassicPacket, classic_cmd_decoder, classic_cmd_handler
from mqns.entity.memory import QuantumMemory
from mqns.entity.node import Application, Node, QNode
from mqns.models.epr import Entanglement
from mqns.network.fw.fib import Fib, FibPath
from mqns.network.network import QuantumNetwork
from mqns.simulator import Simulator
from mqns.utils import LogSelfMixin, unwrap

if TYPE_CHECKING:
    from mqns.network.fw.forwarder import Forwarder, ForwarderCounters

type _HandlerSelf = "Forwarder|ForwarderModule"


def fw_control_cmd_handler[T: ClassicPacket.CommandModel](cmd: str, model: type[T]):
    """
    Method decorator for a control message handler in Forwarder.

    ``handle_message(self, msg: T) -> Any``
    """

    def decorator(f: Callable[[Any, T], Any]):
        @classic_cmd_decoder(model)
        def fw_control_cmd_handler_wrapper(self: _HandlerSelf, pkt: ClassicPacket, msg: T):
            self.log_debug("RECV_%s from=%s | %s", cmd, pkt.src.name, pkt.json)
            f(self, msg)

        return classic_cmd_handler(cmd)(fw_control_cmd_handler_wrapper)

    return decorator


class _SignalingCommandModel(ClassicPacket.CommandModel, Protocol):
    @property
    def path_id(self) -> int: ...


def fw_signaling_cmd_handler[T: _SignalingCommandModel](cmd: str, model: type[T]):
    """
    Method decorator for a signaling message handler in Forwarder.

    ``handle_message(self, msg: T, fp: FibPath) -> Any``
    """

    def decorator(f: Callable[[Any, T, FibPath], Any]):
        @classic_cmd_decoder(model)
        def fw_signaling_cmd_handler_wrapper(self: _HandlerSelf, pkt: ClassicPacket, msg: T):
            src_name = pkt.src.name
            dest_name = pkt.dest.name
            try:
                fp = self.fib.get_path(msg.path_id)
            except LookupError:
                self.log_debug("DROP_%s from=%s reason=no-fib-path | %s", cmd, src_name, pkt.json)
                return

            if pkt.dest is self.node:
                self.log_debug("RECV_%s from=%s | %s", cmd, src_name, pkt.json)
                f(self, msg, fp)
            else:
                next_hop, via_str = _find_next_hop(self.network, fp, dest_name)
                self.log_debug("FORW_%s from=%s %sto=%s path=%s | %s", cmd, src_name, via_str, dest_name, msg.path_id, pkt.json)
                self.node.send_cpacket(next_hop, pkt)

        return classic_cmd_handler(cmd)(fw_signaling_cmd_handler_wrapper)

    return decorator


def _find_next_hop(net: QuantumNetwork, fp: FibPath, dest_name: str) -> tuple[Node, str]:
    dest_idx = fp.route.index(dest_name)
    nh_idx = fp.own_idx + 1 if dest_idx > fp.own_idx else fp.own_idx - 1
    nh_name = fp.route[nh_idx]
    return net.get_node(nh_name), "" if nh_idx == dest_idx else f"via={nh_name} "


class ForwarderModule(LogSelfMixin, ClassicCommandModule):
    """
    Base class of a module within the forwarder.
    """

    fw: "Forwarder"
    simulator: Simulator
    epr_type: type[Entanglement]
    network: QuantumNetwork
    node: QNode
    memory: QuantumMemory
    fib: Fib
    fw_cnt: "ForwarderCounters"

    def install(self, fw: "Forwarder") -> None:
        self.fw = fw
        self.simulator = fw.simulator
        self.epr_type = fw.epr_type
        self.network = fw.network
        self.node = fw.node
        self.memory = fw.memory
        self.fib = fw.fib
        self.fw_cnt = fw.cnt

    def __repr__(self):
        return Application.__repr__(self)

    def send_ctrl(self, msg: ClassicPacket.Msg) -> None:
        """
        Send a control message to the network controller.
        """
        ctrl = unwrap(self.network.controller)
        pkt = ClassicPacket(msg, src=self.node, dest=ctrl)
        self.log_debug("SEND_%s to=%s | %s", pkt.cmd, ctrl.name, pkt.json)
        self.node.send_cpacket(ctrl, pkt)

    def send_msg(self, dest: Node, msg: ClassicPacket.Msg, fp: FibPath) -> None:
        """
        Send a signaling message along the path specified in FIB path entry.
        """
        next_hop, via_str = _find_next_hop(self.network, fp, dest.name)
        pkt = ClassicPacket(msg, src=self.node, dest=dest)
        self.log_debug("SEND_%s %sto=%s path=%s | %s", pkt.cmd, via_str, dest.name, fp.path_id, pkt.json)
        self.node.send_cpacket(next_hop, pkt)
