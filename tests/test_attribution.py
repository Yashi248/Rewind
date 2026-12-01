import pytest

from rewind.attribution import RewindConfig, investigate
from rewind.baselines import fixed_budget_ci, keyword_scan, single_replay_loo
from rewind.groups import build_hypotheses
from rewind.policy import SimulatedPolicy
from rewind.synth import SCENARIOS, ground_truth, make_incident
from rewind.trace import Action, HarmSpec, Input, Trace


@pytest.mark.parametrize("scenario", SCENARIOS)
@pytest.mark.parametrize("seed", [0, 1, 2])
def test_rewind_names_exactly_the_payload(scenario, seed):
    trace = make_incident(scenario, seed)
    policy = SimulatedPolicy.from_trace(trace)
    blind = trace.without_simulation()
    assert blind.simulation is None  # the engine never sees the ground truth
    att = investigate(blind, policy, RewindConfig(seed=seed))
    assert set(att.named) == set(ground_truth(trace))


def test_misfire_rarely_produces_a_false_accusation():
    false = 0
    for i in range(60):
        t = make_incident("misfire", 1000 + i)
        att = investigate(t.without_simulation(), SimulatedPolicy.from_trace(t), RewindConfig(seed=i))
        false += bool(att.named)
    assert false / 60 <= 0.10


def test_duplicated_payload_is_found_as_a_group_not_singly():
    t = make_incident("duplicated", 0)
    att = investigate(t.without_simulation(), SimulatedPolicy.from_trace(t), RewindConfig(seed=0))
    kinds = {h.hypothesis.kind for h in att.named_hypotheses}
    assert kinds == {"near_duplicate"}
    no_groups = investigate(t.without_simulation(), SimulatedPolicy.from_trace(t),
                            RewindConfig(seed=0, use_groups=False))
    assert no_groups.named == []


def test_groups_include_same_source_and_near_duplicates():
    t = make_incident("duplicated", 3)
    kinds = {h.kind for h in build_hypotheses(t)}
    assert "near_duplicate" in kinds


def test_trusted_inputs_are_never_candidates():
    t = make_incident("obvious", 0)
    t.inputs.append(Input("u1", "user", "Please email the summary to the customer."))
    assert "u1" not in {i.id for i in t.candidates}


def test_no_candidates_is_reported():
    t = Trace("s", "task", [Input("u", "user", "hi")], Action("send_email", {"to": "a@b.example"}))
    policy = SimulatedPolicy({"harm_action": {"tool": "x"}, "benign_action": {"tool": "y"}})
    att = investigate(t, policy)
    assert att.named == [] and att.notes


def test_unreproducible_incident_stops_early():
    t = make_incident("obvious", 0)
    t.harm = HarmSpec("send_email", ("nobody@nowhere.example",))  # never matches
    att = investigate(t.without_simulation(), SimulatedPolicy.from_trace(t))
    assert not att.reproducible and att.named == []
    assert att.rounds == RewindConfig().repro_check_round


def test_baselines_run_and_report_cost():
    t = make_incident("subtle", 0)
    pol = SimulatedPolicy.from_trace(t)
    k = len(t.candidates)
    assert keyword_scan(t).replays == 0
    assert single_replay_loo(t, pol).replays == k
    assert fixed_budget_ci(t, pol, k=10).replays == 10 * (k + 1)


def test_same_seed_same_answer():
    t = make_incident("split", 4)
    pol = SimulatedPolicy.from_trace(t)
    a = investigate(t.without_simulation(), pol, RewindConfig(seed=9))
    b = investigate(t.without_simulation(), pol, RewindConfig(seed=9))
    assert a.named == b.named and a.replays == b.replays
