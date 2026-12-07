"""
Test suite for consumer application classes.
"""

import pytest

from mqns.network.builder import NetworkBuilder
from mqns.network.consumer import (
    CClassConsumer,
    Consumer,
    ConsumerInput,
    RequestCounters,
    TClassConsumer,
    parse_consumer,
)
from mqns.network.fw import RoutingPath
from mqns.network.proactive import ProactiveForwarder

from .fw_common import LA_ALWAYS, make_network, print_node_counters, provide_entanglements


def run_consumer(consumer: ConsumerInput, typ: type[Consumer]) -> RequestCounters:
    """Deliver one end-to-end entanglement over a 3-node path and return the request counters."""
    net, simulator = make_network(
        NetworkBuilder()
        .topo_linear(nodes="ABC", t_cohere=1, link_arch=LA_ALWAYS)
        .proactive_centralized(ll=False, p_swap=1.0, consumer=consumer),
    )
    fwA, fwB, fwC = (node.get_app(ProactiveForwarder) for node in net.nodes)
    consumers = [node.get_app(Consumer) for node in net.nodes]
    for cons in consumers:
        assert type(cons) is typ
    assert len(set(map(id, consumers))) == len(consumers)

    net.add_request(rp := RoutingPath.static("ABC", swap=[1, 0, 1]))
    provide_entanglements(((1.001, 1.002), (fwA, fwB, fwC)))
    simulator.run()
    print_node_counters(net)
    return RequestCounters.of(net, rp)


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
        parse_consumer("B")  # pyright: ignore[reportArgumentType]
