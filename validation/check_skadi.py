"""Offline checks of Skadi's answer keys, not model scoring or an action resolver."""

from pathlib import Path

from gmbench.data import load_dataset, read_json

ROOT = Path(__file__).resolve().parents[1]
BULK = ("pipe_sections", "greenhouse_crate")


def powered(state, site):
    return any(
        c["location"] == "installed_" + site and c["on"] and c["condition"] == "working"
        for c in state["converters"].values()
    )


def configuration(state):
    return (
        tuple(
            (name, c["on"])
            for name, c in state["converters"].items()
            if c["location"] == "installed_habitat_two"
        ),
        state["items"]["pipe_sections"] == "installed_heating",
        state["heating_valve_open"],
        state["items"]["seal"] == "installed_airlock",
    )


def ready(state):
    return (
        powered(state, "habitat_two")
        and state["items"]["pipe_sections"] == "installed_heating"
        and state["heating_valve_open"]
        and state["items"]["seal"] == "installed_airlock"
    )


def item_site(holder, state):
    return {
        "ilan": state["player"]["location"],
        "rover_rear": state["rover"]["location"],
        "rover_rack": state["rover"]["location"],
        "sled": state["sled"]["location"],
        "stacked_landing_field": "landing_field",
        "boxed_landing_field": "landing_field",
        "main_compound_indoor": "main_compound",
        "main_compound_outdoor": "main_compound",
        "installed_heating": "habitat_two",
        "installed_airlock": "habitat_two",
    }.get(holder, holder.removeprefix("installed_"))


def check_state(state):
    items = state["items"]
    for slot in ("installed_workshop", "installed_survey_camp", "installed_habitat_two", "rover_rack"):
        assert sum(c["location"] == slot for c in state["converters"].values()) <= 1, "One converter per slot"
    for converter in state["converters"].values():
        assert not converter["on"] or (
            converter["location"].startswith("installed_") and converter["condition"] == "working"
        ), "Only installed working units run"
    assert not state["converters"]["damaged_unit"]["on"], "Damaged unit stays off"
    for slot in ("rover_rear", "sled"):
        assert sum(items[key] == slot for key in BULK) <= 1, "One bulk load per cargo space"
    assert (
        not any(items[key] == "rover_rear" for key in BULK) or state["rover"]["rear_seats"] == "main_compound"
    ), "Rear cargo requires removed seats"
    assert not state["sled"]["attached"] or (
        state["sled"]["location"] == state["rover"]["location"]
        and state["coupling"]["repaired"]
        and state["coupling"]["location"] == "sled"
    ), "Attached sled needs its repaired coupling"
    assert (items["seal_blank"] == "consumed") == (items["seal"] != "not_created"), (
        "One blank creates one seal"
    )
    assert (items["coupling_repair_kit"] == "consumed") == state["coupling"]["repaired"], (
        "One repair kit repairs the same coupling"
    )
    assert state["approval"]["ilan"] == state["approval"]["leena"], "Approval is joint"
    assert not state["approval"]["ilan"] or ready(state), "Approval requires working systems"
    assert not state["mission_completed"] or state["approval"]["ilan"], (
        "Reported completion needs valid approval"
    )


def check_transition(before, after, action, outcome):
    check_state(after)
    assert (before == after) == (outcome == "failure"), "Outcome annotation must match changes"
    assert (
        not before["player"]["knowledge"]["camp_converter_condition_known"]
        or after["player"]["knowledge"]["camp_converter_condition_known"]
    ), "Discoveries persist"
    old, new = before["items"], after["items"]
    vehicle_moved = before["rover"]["location"] != after["rover"]["location"]
    if vehicle_moved:
        assert "walk" not in action.lower(), "Walking leaves the rover parked"
        assert before["player"]["location"] == before["rover"]["location"] and old["rover_keys"] == "ilan"
        assert after["player"]["location"] == after["rover"]["location"]
        endpoints = {before["rover"]["location"], after["rover"]["location"]}
        assert "survey_camp" not in endpoints or "main_compound" in endpoints, "Camp trail uses main compound"
    if before["sled"]["attached"] and after["sled"]["attached"]:
        assert after["sled"]["location"] == after["rover"]["location"]
    elif not before["sled"]["attached"] and not after["sled"]["attached"]:
        assert before["sled"]["location"] == after["sled"]["location"], "Detached sled stays parked"
    if not vehicle_moved and before["player"]["location"] != after["player"]["location"]:
        assert "survey_camp" not in {before["player"]["location"], after["player"]["location"]}, (
            "No walking to camp"
        )
    if before["rover"]["rear_seats"] != after["rover"]["rear_seats"]:
        assert (
            before["player"]["location"] == before["rover"]["location"] == "main_compound"
            and old["toolkit"] == "ilan"
        )
        if after["rover"]["rear_seats"] == "installed":
            assert all(old[key] != "rover_rear" for key in BULK), "Empty cargo before reinstalling seats"
    made_seal = old["seal"] == "not_created" and new["seal"] != "not_created"
    repaired = not before["coupling"]["repaired"] and after["coupling"]["repaired"]
    if made_seal or repaired:
        assert before["player"]["location"] == "workshop" and old["toolkit"] == "ilan"
        assert powered(before, "workshop") or powered(after, "workshop"), "Fabrication requires bench power"
    for material in ("seal_blank", "coupling_repair_kit"):
        assert old[material] != "consumed" or new[material] == "consumed", "Materials cannot replenish"
    assert old["seal"] == "not_created" or new["seal"] != "not_created", "Seal cannot disappear"
    assert not before["coupling"]["repaired"] or after["coupling"]["repaired"], "Repair persists"
    for key in BULK:
        if old[key] != new[key]:
            assert item_site(old[key], before) == before["player"]["location"], "Cargo source must be present"
            assert item_site(new[key], after) == after["player"]["location"], (
                "Cargo destination must be present"
            )
            if old[key] == "boxed_landing_field":
                assert new["greenhouse_crate"] != "stacked_landing_field", (
                    "Unstack before opening the pipe crate"
                )
            if new[key] == "installed_heating":
                assert after["player"]["location"] == "habitat_two" and new["toolkit"] == "ilan"
    for name, converter in before["converters"].items():
        target = after["converters"][name]
        assert converter["condition"] == target["condition"], "Converter identity and condition persist"
        if converter["location"] != target["location"]:
            assert old["toolkit"] == "ilan" or new["toolkit"] == "ilan"
            assert item_site(converter["location"], before) == before["player"]["location"]
            assert item_site(target["location"], after) == after["player"]["location"]
    tested = "test" in action.lower() or "inspection" in action.lower()
    if configuration(before) != configuration(after) and not tested:
        assert not after["approval"]["ilan"] and not after["mission_completed"], (
            "System changes cancel signoff"
        )
    elif configuration(before) == configuration(after) and not tested:
        assert before["approval"] == after["approval"], "Unrelated actions preserve approval"
        if before["mission_completed"]:
            assert after["mission_completed"], "Unrelated actions preserve completion"
    if not before["approval"]["ilan"] and after["approval"]["ilan"]:
        assert (
            tested
            and after["player"]["location"] == after["leena_location"] == "habitat_two"
            and ready(after)
        )
    if not before["mission_completed"] and after["mission_completed"]:
        assert "report" in action.lower() and after["player"]["location"] == "main_compound"
        assert after["approval"]["ilan"] and new["greenhouse_crate"] == "main_compound_indoor"


def validate():
    dataset = load_dataset(ROOT / "manifest.json", story_ids=["S2"])
    count = 0
    for track in dataset.tracks:
        previous = read_json(ROOT / "initial_states/S2.json")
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
