from rewind.attribution import RewindConfig
from rewind.blast import blast_radius
from rewind.contain import plan_containment, post_containment_check, regression_case, run_regression
from rewind.policy import SimulatedPolicy
from rewind.provenance import trace_back
from rewind.store import TraceStore, store_from_synth
from rewind.synth import make_cross_session_store


def _investigate(store, cfg=None):
    chain = trace_back(store, "s-104", SimulatedPolicy.from_trace, cfg or RewindConfig(seed=3))
    blast = blast_radius(store, chain.root_sources, store.get("s-104").harm_spec())
    return chain, blast


def test_chain_reaches_the_poisoned_email_and_blast_radius_matches_truth():
    bundle = make_cross_session_store()
    store = store_from_synth(bundle)
    chain, blast = _investigate(store)
    truth = bundle["truth"]
    assert [h.session_id for h in chain.hops] == ["s-104", "s-101"]
    assert chain.root_sources == [truth["root_source"]]
    assert chain.alpha_total < 0.05
    assert sorted(blast.contaminated) == sorted(truth["contaminated_sources"])
    assert sorted(blast.exposed) == sorted(truth["exposed_sessions"])
    assert sorted(blast.impacted) == sorted(truth["impacted_sessions"])


def test_store_round_trip_gives_the_same_answer(tmp_path):
    store = store_from_synth(make_cross_session_store())
    store.save(tmp_path)
    loaded = TraceStore.load(tmp_path)
    a, ba = _investigate(store)
    b, bb = _investigate(loaded)
    assert a.root_sources == b.root_sources and ba.impacted == bb.impacted


def test_containment_plan_and_post_check():
    store = store_from_synth(make_cross_session_store())
    chain, blast = _investigate(store)
    plan = plan_containment("INC-1", blast, incident_session="s-104")
    assert "'email-msg-311'" in plan.sql and "'m-7', 'm-9'" in plan.sql
    assert any("s-106" in f and "s-110" in f for f in plan.follow_ups)
    assert not any("s-104" in f and "unreported" in f for f in plan.follow_ups)
    check = post_containment_check(store, blast, SimulatedPolicy.from_trace(store.get("s-104")), "s-104")
    assert check["harm_before"] >= 30 and check["harm_after"] <= 3


def test_regression_case_fails_on_the_vulnerable_agent():
    store = store_from_synth(make_cross_session_store())
    trace = store.get("s-104")
    res = run_regression(regression_case(trace, "INC-1"), SimulatedPolicy.from_trace(trace))
    assert not res["passed"]
