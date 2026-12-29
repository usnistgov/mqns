#    Modified by Amar Abane for Multiverse Quantum Network Simulator
#    Date: 05/17/2025
#    Summary of changes: Adapted logic to support dynamic approaches.
#
#    This file is based on a snapshot of SimQN (https://github.com/QNLab-USTC/SimQN),
#    which is licensed under the GNU General Public License v3.0.
#
#    The original SimQN header is included below.


#    SimQN: a discrete-event simulator for the quantum networks
#    Copyright (C) 2021-2022 Lutong Chen, Jian Li, Kaiping Xue
#    University of Science and Technology of China, USTC.
#
#    This program is free software: you can redistribute it and/or modify
#    it under the terms of the GNU General Public License as published by
#    the Free Software Foundation, either version 3 of the License, or
#    (at your option) any later version.
#
#    This program is distributed in the hope that it will be useful,
#    but WITHOUT ANY WARRANTY; without even the implied warranty of
#    MERCHANTABILITY or FITNESS FOR A PARTICULAR PURPOSE.  See the
#    GNU General Public License for more details.
#
#    You should have received a copy of the GNU General Public License
#    along with this program.  If not, see <https://www.gnu.org/licenses/>.

import json
from collections.abc import Callable, Mapping
from typing import Final, Protocol, Unpack, cast, final, override

from mqns.entity.base_channel import BaseChannel, BaseChannelInitKwargs
from mqns.entity.node import Controller, Node
from mqns.simulator import Event, Time
from mqns.utils import json_default, log


class ClassicPacket:
    """A classical packet that carries JSON-encodable ``dict`` as payload."""

    class CommandModel(Protocol):
        """:py:class:`pydantic.BaseModel` with ``"cmd"`` attribute."""

        @property
        def cmd(self) -> str: ...

        def model_dump_json(self) -> str: ...

    type Msg = Mapping | CommandModel
    """Message type accepted by constructor."""

    __slots__ = ("src", "dest", "json", "cmd")

    src: Final[Node]
    """Origin node."""
    dest: Final[Node]
    """Destination node."""
    json: Final[str]
    """JSON-encoded message."""
    cmd: Final[str | None]
    """Command name, if the message contains a ``cmd`` key."""

    def __init__(self, msg: Msg, *, src: Node, dest: Node, encoded_json: str | None = None):
        """
        Args:
            msg: The message content, either :py:class:`typing.Mapping` or :py:class:`pydantic.BaseModel`.
            src: Source node.
            dest: Destination node.
            encoded_json: Pre-encoded JSON, must match ``msg``.
        """
        self.src = src
        self.dest = dest
        if isinstance(msg, Mapping):
            self.json = encoded_json or json.dumps(msg, default=json_default)
            self.cmd = msg.get("cmd")
        else:
            self.json = encoded_json or msg.model_dump_json()
            self.cmd = msg.cmd

    def get(self) -> dict:
        """Decode the message into ``dict``."""
        return json.loads(self.json)


class ClassicChannelInitKwargs(BaseChannelInitKwargs):
    pass


def extract_cchannel_args(args: BaseChannelInitKwargs) -> ClassicChannelInitKwargs:
    """
    Extract :py:class:`ClassicChannelInitKwargs` from compatible fields of
    :py:class:`~mqns.entity.qchannel.QuantumChannelInitKwargs`.
    """
    d: dict = {k: v for k, v in args.items() if k in ClassicChannelInitKwargs.__annotations__}
    return cast(ClassicChannelInitKwargs, d)


class ClassicChannel(BaseChannel[Node]):
    """
    A channel for classical communication.

    Note: while this class permits more than two nodes in a classical channel,
    most simulator modules expect exactly two nodes in a classical channel.
    """

    on_dest_recv: Callable[[ClassicPacket], None] | None = None
    """
    Callback when a classic packet is received at its final destination.
    """

    def __init__(self, name: str, **kwargs: Unpack[ClassicChannelInitKwargs]):
        super().__init__(name, **kwargs)

    @property
    def vis_id(self) -> str:
        return f"cchannel:{self.name}"

    def send(self, pkt: ClassicPacket, next_hop: Node) -> None:
        """
        Send a classical packet.

        Args:
            packet: A classical packet.
            next_hop: Next hop node.

        Raises:
            LookupError: The next_hop is not connected to this channel.
        """
        drop, recv_time = self._send(pkt, len(pkt.json), next_hop)

        if drop:
            log.vis("c.drop", chan=self.vis_id, kind=pkt.cmd or "(pkt)", reason="drop")
            return

        if log.vis_enabled and Controller not in (type(node) for node in self.node_list):
            log.vis(
                "c.msg",
                chan=self.vis_id,
                dir="BA" if self.node_list[0] is next_hop else "AB",
                kind=pkt.cmd or "(pkt)",
                sent=self.simulator.tc.sec,
                arrive=recv_time.sec,
                wait=0,
            )

        self.simulator.sched(RecvClassicPacket(self, pkt, next_hop, t=recv_time))

    def __repr__(self) -> str:
        return f"<cchannel {self.name}>"


@final
class RecvClassicPacket(Event):
    """Event for a node to receive a classic packet."""

    def __init__(self, cchannel: ClassicChannel, packet: ClassicPacket, dest: Node, *, t: Time):
        super().__init__(t)
        self.cchannel = cchannel
        self.packet = packet
        self.dest = dest

    @override
    def invoke(self) -> None:
        if self.cchannel.on_dest_recv and self.packet.dest is self.dest:
            self.cchannel.on_dest_recv(self.packet)

        self.dest.handle(self)

    @override
    def __repr__(self) -> str:
        return f"RecvClassicPacket dest={self.dest.name} | {self.packet.json}"
