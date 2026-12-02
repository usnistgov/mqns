from collections import defaultdict
from collections.abc import Iterable
from typing import Literal

from mqns.entity.cchannel.cchannel import ClassicChannel, ClassicPacket


class ClassicPacketCounters:
    """
    Network-wide classical communication packet counters.
    """

    def __init__(self, channels: Iterable[ClassicChannel]):
        self.d = defaultdict[tuple[str, str, str | None], int](int)

        for ch in channels:
            ch.on_dest_recv = self._on_dest_recv

    def _on_dest_recv(self, pkt: ClassicPacket) -> None:
        self.d[pkt.src.name, pkt.dest.name, pkt.cmd] += 1

    def query(
        self,
        *,
        src: str | Literal["*"] = "*",
        dest: str | Literal["*"] = "*",
        cmd: str | None | Literal["*"] = "*",
    ) -> int:
        """
        Query the counter for packets sent/received by a node with a command type.
        """
        if "*" not in (src, dest, cmd):
            return self.d.get((src, dest, cmd), 0)

        n = 0
        for (s, d, c), v in self.d.items():
            if src in ("*", s) and dest in ("*", d) and cmd in ("*", c):
                n += v
        return n
