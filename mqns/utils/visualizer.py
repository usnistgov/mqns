import json
import os
from collections.abc import Generator, Iterable
from contextlib import contextmanager
from io import TextIOBase
from typing import TYPE_CHECKING, Any, Literal, Protocol, overload

from mqns.utils.types import unwrap


class Visualizable(Protocol):
    def visualize(self) -> Any: ...


class QnetVisualizerMixin:
    """
    Log emitter for QNET Visualizer.

    Methods on this class can be accessed through :py:const:`mqns.utils.log`.
    """

    _simulator: Any

    if TYPE_CHECKING:

        @property
        def _now(self) -> float: ...

    @contextmanager
    def vis_to(
        self, file: str | os.PathLike | TextIOBase, *, app="mqns", seed: int, args="", initial: Iterable[Visualizable] = []
    ) -> Generator[None]:
        """
        Enable visualization through QNET Visualizer.

        Args:
            file: File descriptor or path. If this is an empty string, visualization remains disabled.
            app: Application or simulation scenario name.
            seed: Random seed.
            args: Application arguments.
            initial: Objects to write to visualization stream during initialization, such as the network topology.

        Returns:
            A context manager when the visualization stream remains open.
            Exiting the context or raising an exception ends the visualization stream.
        """
        self._vis_seq = 0
        self._vis_fp_owned = False
        if isinstance(file, TextIOBase):
            self._vis_fp = file
        elif file != "":
            self._vis_fp = open(file, "w", buffering=1)
            self._vis_fp_owned = True
        try:
            self.vis("hello", proto="fw-vis", v=1, app=app, seed=seed, args=args)
            for entity in initial:
                entity.visualize()
            yield
            self.vis("bye", reason="done")
        except Exception as e:
            self.vis("bye", reason=f"EXCEPTION {e}")
            raise
        finally:
            if self._vis_fp_owned:
                unwrap(self._vis_fp).close()
            self._vis_fp = None

    _vis_seq: int = 0
    _vis_fp_owned: bool = False
    _vis_fp: TextIOBase | None = None

    @property
    def vis_enabled(self) -> bool:
        """Determine whether visualization stream is enabled."""
        return self._simulator is not None and self._vis_fp is not None

    @overload
    def vis(
        self, act: Literal["hello"], *, proto: Literal["fw-vis"], v: Literal[1], app: str, seed: int, args: str
    ) -> None: ...

    @overload
    def vis(self, act: Literal["bye"], *, reason: str) -> None: ...

    @overload
    def vis(
        self,
        act: Literal["q.node"],
        *,
        id: str,
        role: Literal["end", "router", "station", "channel"],
        label: str | None = None,
        pos: list[float] | None = None,
    ) -> None: ...

    @overload
    def vis(self, act: Literal["q.link"], *, a: str, b: str, km: float) -> None: ...

    @overload
    def vis(
        self, act: Literal["c.msg"], *, chan: str, dir: Literal["AB", "BA"], kind: str, sent: float, arrive: float, wait: float
    ) -> None: ...

    @overload
    def vis(self, act: Literal["c.drop", "c.lost"], *, chan: str, kind: str, reason: str) -> None: ...

    @overload
    def vis(self, act: Literal["q.link_herald"], *, link: str, tau_A: float, tau_B: float) -> None: ...

    @overload
    def vis(self, act: Literal["q.mem_store"], *, node: str, link: str, pair_id: str) -> None: ...

    @overload
    def vis(
        self,
        act: Literal["q.release"],
        *,
        node: str,
        link: str,
        pair_id: str,
        why: Literal["swap", "deliver", "cutoff", "expire", "timeout"],
    ) -> None: ...

    @overload
    def vis(self, act: Literal["q.swap_start"], *, node: str) -> None: ...

    @overload
    def vis(self, act: Literal["q.swap"], *, node: str, ok: bool) -> None: ...

    @overload
    def vis(self, act: Literal["q.deliver"], *, node: str) -> None: ...

    @overload
    def vis(self, act: Literal["q.ent_add"], *, id: str, a: str, b: str) -> None: ...

    @overload
    def vis(self, act: Literal["q.ent_del"], *, id: str) -> None: ...

    @overload
    def vis(self, act: Literal["q.pair_fidelity"], *, node: str, fidelity: float) -> None: ...

    def vis(self, act: str, **kwargs: Any) -> None:
        """
        Emit a log entry in QNET Visualizer stream.
        """
        if self._simulator is None or self._vis_fp is None:
            return
        self._vis_seq += 1
        d = kwargs | {"seq": self._vis_seq, "t": self._now, "type": act}
        json.dump(d, self._vis_fp)
        self._vis_fp.write("\n")
