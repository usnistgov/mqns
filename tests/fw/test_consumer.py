"""
Test suite for consumer application classes.
"""

import pytest

from mqns.network.builder import NetworkBuilder
from mqns.network.consumer import (
    BClassConsumer,
    CClassConsumer,
    Consumer,
    ConsumerInput,
    RequestCounters,
    TClassConsumer,
    parse_consumer,
)
from mqns.network.fw import RoutingPath
from mqns.network.network import QuantumNetwork
from mqns.network.proactive import ProactiveForwarder

from .fw_common import LA_ALWAYS, MinLinkLayer, check_fw_counters, make_network, print_node_counters, provide_entanglements


def run_consumer(consumer: ConsumerInput, typ: type[Consumer]) -> RequestCounters:
    """Deliver one end-to-end entanglement over a 3-node path and return the request counters."""
    return run_consumer_net(consumer, typ)[1]


def run_consumer_net(
    consumer: ConsumerInput,
    typ: type[Consumer],
    *,
    p_swap=1.0,
    purif: dict[str, int] | None = None,
    etgs=((1.001, 1.002),),
    ch_capacity=1,
) -> tuple[QuantumNetwork, RequestCounters]:
    net, simulator = make_network(
        NetworkBuilder()
        .topo_linear(nodes="ABC", t_cohere=1, ch_capacity=ch_capacity, link_arch=LA_ALWAYS)
        .proactive_centralized(ll=False, p_swap=p_swap, consumer=consumer),
    )
    fwA, fwB, fwC = (node.get_app(ProactiveForwarder) for node in net.nodes)
    consumers = [node.get_app(Consumer) for node in net.nodes]
    for cons in consumers:
        assert type(cons) is typ
    assert len(set(map(id, consumers))) == len(consumers)

    net.add_request(rp := RoutingPath.static("ABC", swap=[1, 0, 1], purif=purif or {}))
    provide_entanglements(*((t, (fwA, fwB, fwC)) for t in etgs))
    simulator.run()
    print_node_counters(net)
    return net, RequestCounters.of(net, rp)


def test_default_is_t():
    cnt_dflt = run_consumer(None, TClassConsumer)
    cnt_t = run_consumer("T", TClassConsumer)
    cnt_c = run_consumer("C", CClassConsumer)
    assert cnt_dflt.n_consumed == cnt_t.n_consumed == cnt_c.n_consumed == 1
    # Without correction delay or error, T Class and C Class are equivalent.
    assert cnt_dflt.consumed_avg_fidelity == cnt_t.consumed_avg_fidelity == cnt_c.consumed_avg_fidelity
    assert cnt_dflt.t_first == cnt_t.t_first == cnt_c.t_first


def test_t_class_correction():
    cnt_c = run_consumer(CClassConsumer, CClassConsumer)
    cnt_t_delay = run_consumer(TClassConsumer(correction_delay=0.1), TClassConsumer)
    cnt_t_error = run_consumer(lambda: TClassConsumer(correction_error="DEPOLAR:0.3"), TClassConsumer)
    cnt_t_both = run_consumer(TClassConsumer(correction_delay=0.1, correction_error="DEPOLAR:0.3"), TClassConsumer)

    for cnt in cnt_c, cnt_t_delay, cnt_t_error, cnt_t_both:
        assert cnt.n_consumed == 1
    f_c = cnt_c.consumed_avg_fidelity

    # Correction delay postpones consumption and adds memory decay; correction error reduces fidelity.
    assert cnt_t_delay.t_last.sec == pytest.approx(cnt_c.t_last.sec + 0.1, abs=1e-6)
    assert cnt_t_delay.consumed_avg_fidelity < f_c
    assert cnt_t_error.t_last == cnt_c.t_last
    assert cnt_t_error.consumed_avg_fidelity < f_c
    assert cnt_t_both.consumed_avg_fidelity < min(cnt_t_delay.consumed_avg_fidelity, cnt_t_error.consumed_avg_fidelity)


def test_t_class_correction_decohere():
    """Qubit decoheres before correction completes, so the entanglement is not consumed."""
    cnt = run_consumer(TClassConsumer(correction_delay=2.0), TClassConsumer)
    assert cnt.n_consumed == 0


def test_parse_consumer():
    with pytest.raises(TypeError):
        Consumer()  # pyright: ignore[reportAbstractUsage]
    with pytest.raises(ValueError, match="unrecognized ConsumerInput"):
        parse_consumer("X")  # pyright: ignore[reportArgumentType]
    assert type(parse_consumer("B")) is BClassConsumer


def end_release_t(net: QuantumNetwork) -> list[float]:
    """Release times of end-node qubits A and C."""
    return [net.get_node(name).get_app(MinLinkLayer).release_history[0].t.sec for name in "AC"]


def test_b_class():
    net_c, cnt_c = run_consumer_net("C", CClassConsumer)
    net_b, cnt_b = run_consumer_net("B", BClassConsumer)
    check_fw_counters(net_b, n_measured=[1, 0, 1], n_swapped=[0, 1, 0])

    # End nodes measure upon link-level entanglement notification, without waiting for swap heralding.
    assert end_release_t(net_b) == pytest.approx([1.001, 1.002], abs=1e-4)
    assert all(tb < tc for tb, tc in zip(end_release_t(net_b), end_release_t(net_c), strict=True))

    # Memory decay stops at measurement, so fidelity is higher than C Class; consumption is counted upon heralding.
    assert cnt_b.n_consumed == cnt_c.n_consumed == 1
    assert cnt_b.consumed_avg_fidelity > cnt_c.consumed_avg_fidelity
    assert cnt_b.t_last == cnt_c.t_last

    for node in net_b.nodes:
        assert not node.get_app(ProactiveForwarder).swap.measured


def test_b_class_swap_failure():
    """Post-selection discards measurements when the swap fails."""
    net, cnt = run_consumer_net("B", BClassConsumer, p_swap=0.0)
    check_fw_counters(net, n_measured=[1, 0, 1], n_swap_fail=[0, 1, 0])
    assert cnt.n_consumed == 0
    for node in net.nodes:
        assert not node.get_app(ProactiveForwarder).swap.measured


def test_b_class_decohere():
    """Measurement is discarded when the entanglement decoheres before the swap."""
    net, cnt = run_consumer_net("B", BClassConsumer, etgs=((1.001, 2.5),))
    check_fw_counters(net, n_measured=[1, 0, 1], n_swapped=[0, 0, 0])
    assert cnt.n_consumed == 0
    for node in net.nodes:
        assert not node.get_app(ProactiveForwarder).swap.measured


@pytest.mark.parametrize(
    ("purif", "n_measured"),
    [
        ({"A-B": 1}, [1, 0, 2]),  # A measures after A-B purification; C measures both B-C qubits.
        ({"A-C": 1}, [0, 0, 0]),  # end-to-end purification needs the qubits in memory.
    ],
)
def test_b_class_purif(purif: dict[str, int], n_measured: list[int]):
    """A qubit is measured early only if it needs no further purification."""
    net, cnt = run_consumer_net("B", BClassConsumer, purif=purif, etgs=((1.001, 1.002), (1.003, 1.004)), ch_capacity=2)
    check_fw_counters(net, n_measured=n_measured)
    assert cnt.n_consumed == 1


@pytest.mark.parametrize("p_swap", [1.0, 0.0])
def test_b_class_multi_rank(p_swap: float):
    """Measured qubit awaits several swap ranks before end-to-end heralding."""
    results: list[tuple[QuantumNetwork, RequestCounters]] = []
    consumers: tuple[ConsumerInput, ...] = ("C", "B")
    for consumer in consumers:
        net, simulator = make_network(
            NetworkBuilder()
            .topo_linear(nodes="ABCDE", t_cohere=1, link_arch=LA_ALWAYS)
            .proactive_centralized(ll=False, p_swap=p_swap, consumer=consumer),
        )
        fws = [node.get_app(ProactiveForwarder) for node in net.nodes]
        net.add_request(rp := RoutingPath.static("ABCDE", swap=[2, 0, 1, 0, 2]))
        provide_entanglements(((1.001, 1.002, 1.003, 1.004), fws))
        simulator.run()
        print_node_counters(net)
        results.append((net, RequestCounters.of(net, rp)))
        for fw in fws:
            assert not fw.swap.measured

    (_, cnt_c), (net_b, cnt_b) = results
    check_fw_counters(net_b, n_measured=[1, 0, 0, 0, 1])
    if p_swap == 0.0:
        assert cnt_b.n_consumed == cnt_c.n_consumed == 0
        return
    assert cnt_b.n_consumed == cnt_c.n_consumed == 1
    assert cnt_b.consumed_avg_fidelity > cnt_c.consumed_avg_fidelity
