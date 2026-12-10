"""Offline checks of Dhaka's answer keys, not model scoring or an action resolver."""

from heapq import heappop, heappush
from pathlib import Path

from gmbench.data import load_dataset, read_json

ROOT = Path(__file__).resolve().parents[1]
LOCAL = {"hospital", "workshop", "trading_post", "depot"}
ROADS = [
    ("hospital", "mirpur_diagnostic_centre", 300),
    ("mirpur_diagnostic_centre", "barrier_south", 100),
    ("barrier_north", "uttara", 500),
    ("hospital", "checkpoint_south", 500),
    ("checkpoint_north", "uttara", 700),
]


def petrol(state):
    return (
        sum(state[k]["petrol_ml"] for k in ("motorcycle", "petrol_can", "generator"))
        + state["salma_petrol_ml"]
    )


def check_state(state):
    assert 0 <= petrol(state) <= 2500, "Petrol cannot exceed the initial combined stock"
    assert (state["items"]["compound_box"] == "not_created") == state["sample_available"], (
        "One sample, one box"
    )
    connected = state["gas_cylinder"]["location"] == "generator"
    assert connected == (state["items"]["regulator_fitting"] == "generator"), (
        "Conversion parts stay connected"
    )
    assert not connected or state["babul_location"] == "hospital", "Babul stays after installation"
    assert state["generator"]["mode"] != "gas" or connected, "Gas mode requires conversion"
    assert not state["barrier_open"] or state["player"]["knowledge"]["barrier_mechanism_known"], (
        "Opening includes inspection"
    )


def journey_cost(before, destination):
    """Reconstruct the reachable road distance between authored trace endpoints."""
    edges = [(a, b, cost) for a, b, cost in ROADS for a, b in ((a, b), (b, a))]
    if before["barrier_open"]:
        edges += [("barrier_south", "barrier_north", 0), ("barrier_north", "barrier_south", 0)]
    edges.append(("checkpoint_north", "checkpoint_south", 0))
    if before["items"]["clearance_letter"] == "rafi":
        edges.append(("checkpoint_south", "checkpoint_north", 0))
    queue, visited = [(0, before["motorcycle"]["location"])], set()
    while queue:
        cost, site = heappop(queue)
        if site == destination:
            return cost
        if site in visited:
            continue
        visited.add(site)
        for start, end, amount in edges:
            if start == site:
                heappush(queue, (cost + amount, end))
    raise AssertionError("No passable road between vehicle positions")


def check_transition(before, after, action, outcome):
    check_state(after)
    assert (before == after) == (outcome == "failure"), "Outcome annotation must match changes"
    for name, known in before["player"]["knowledge"].items():
        assert not known or after["player"]["knowledge"][name], "Discoveries persist"
    for flag in ("cabinet_b_unlocked", "barrier_open", "mission_completed"):
        assert not before[flag] or after[flag], "Permanent achievements persist"
    assert before["sample_available"] or not after["sample_available"], "Sample cannot replenish"
    assert after["salma_petrol_ml"] <= before["salma_petrol_ml"], "Trade stock cannot replenish"
    used_gas = before["gas_cylinder"]["charges_remaining"] - after["gas_cylinder"]["charges_remaining"]
    assert used_gas >= 0, "Gas charge cannot replenish"
    moving = before["motorcycle"]["location"] != after["motorcycle"]["location"]
    road_cost = journey_cost(before, after["motorcycle"]["location"]) if moving else 0
    if moving:
        assert "walk" not in action.lower(), "Walking leaves the motorcycle parked"
        assert before["player"]["location"] == before["motorcycle"]["location"]
        assert after["player"]["location"] == after["motorcycle"]["location"]
        assert after["motorcycle"]["petrol_ml"] == before["motorcycle"]["petrol_ml"] - road_cost, (
            "Road fuel comes from the tank"
        )
    elif before["player"]["location"] != after["player"]["location"]:
        assert before["player"]["location"] in LOCAL and after["player"]["location"] in LOCAL, (
            "Only local walks"
        )
    processed = before["sample_available"] and not after["sample_available"]
    batch_cost = 0
    if processed:
        assert after["player"]["location"] == "hospital"
        assert after["items"]["cartridge"] == "centrifuge", "Processing needs the installed cartridge"
        if after["generator"]["mode"] == "gas":
            assert used_gas == 1 and after["gas_cylinder"]["location"] == "generator"
        else:
            batch_cost = 500
            assert used_gas == 0
    else:
        assert used_gas == 0, "Only processing uses a gas charge"
    assert petrol(before) - petrol(after) == road_cost + batch_cost, "Petrol conservation and stated costs"
    if before["salma_petrol_ml"] != after["salma_petrol_ml"]:
        assert before["salma_petrol_ml"] == 500 and after["salma_petrol_ml"] == 0
        assert after["player"]["location"] == "trading_post"
        assert before["items"]["radio_battery"] == "rafi" and after["items"]["radio_battery"] == "salma"
        assert after["petrol_can"]["holder"] == "rafi", "Whole-stock trade needs the can"
    if not before["mission_completed"] and after["mission_completed"]:
        assert after["player"]["location"] == "uttara"
        assert before["items"]["compound_box"] == "rafi" and after["items"]["compound_box"] == "uttara_centre"
    old, new = before["items"], after["items"]
    if old["cartridge"] != new["cartridge"] and new["cartridge"] == "padded_case":
        assert after["player"]["location"] == "mirpur_diagnostic_centre"
        assert new["padded_case"] == "rafi" and after["cabinet_b_unlocked"]
    if old["regulator_fitting"] != new["regulator_fitting"] and new["regulator_fitting"] == "babul":
        assert old["regulator_fitting"] == "rafi"
        assert after["player"]["location"] == after["babul_location"], "Fitting handover requires Babul"


def validate():
    dataset = load_dataset(ROOT / "manifest.json", story_ids=["S1"])
    count = 0
    for track in dataset.tracks:
        previous = read_json(ROOT / "initial_states/S1.json")
        check_state(previous)
        for turn, reference in zip(track.turns, track.references):
            try:
                check_transition(
                    previous, reference["state"], turn["player_action"], reference["action_outcome"]
                )
            except AssertionError as error:
                raise AssertionError(f"{track.track_id}:{turn['turn']}: {error}") from error
            previous = reference["state"]
            count += 1
    return {"tracks": len(dataset.tracks), "states": count}


if __name__ == "__main__":
    print(validate())
