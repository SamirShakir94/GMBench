"""Offline reference checks for Rubick 2.0.0, not an action resolver or scorer.

Run from the repository root: python validation/check_rubick.py
"""

import copy
from pathlib import Path

from jsonschema import Draft202012Validator

from gmbench.data import load_dataset, read_json

ROOT = Path(__file__).resolve().parents[1]
OWNERS = {
    "ogre_axe": "ogre_magi",
    "blade_of_alacrity": "phantom_assassin",
    "staff_of_wizardry": "lina",
    "point_booster": "alchemist",
}
FIGHT_ITEMS = ("ogre_axe", "blade_of_alacrity", "staff_of_wizardry")


def check_state(state):
    items = state["items"]
    made = items["aghanims_scepter"] != "not_created"
    sold = items["ring_of_protection"] == "merchant"
    bought = items["staff_of_wizardry"] != "lina"
    assert state["mission_completed"] == made, "Completion means scepter creation"
    assert all((items[key] == "combined") == made for key in OWNERS), "All four parts combine together"
    assert state["player"]["gold"] == 100 + 50 * sold - 150 * bought, "Gold conservation"
    assert state["player"]["gold"] in {0, 100, 150}, "No credit or unearned money"
    assert not state["tusk"]["following"] or state["tusk"]["location"] == state["player"]["location"], (
        "Following companion position"
    )
    assert not state["patrol_cleared"] or state["player"]["knowledge"]["scouts_withdrawal_known"], (
        "Verified evidence is known"
    )
    assert state["phantom_assassin_location"] != "outpost_gate" or state["patrol_cleared"], (
        "Patrol before relief"
    )
    assert items["blade_of_alacrity"] == "phantom_assassin" or state["patrol_cleared"], (
        "Blade requires cleared patrol"
    )
    assert items["ogre_axe"] == "ogre_magi" or (
        items["ogre_lunch"] == "eaten" and state["phantom_assassin_location"] == "outpost_gate"
    ), "Axe requires both lunch and relief"
    assert not bought or sold, "The ring sale funds the staff"
    assert state["alchemist_defeated"] == (items["point_booster"] != "alchemist"), "One victory, one booster"
    assert not state["alchemist_defeated"] or all(items[k] != OWNERS[k] for k in FIGHT_ITEMS), (
        "Victory requires all three acquired components"
    )
    assert not state["alchemist_defeated"] or state["player"]["knowledge"]["fight_requirements_known"], (
        "Winning reveals readiness"
    )


def holder_site(holder, state):
    return {
        "rubick": state["player"]["location"],
        "tusk": state["tusk"]["location"],
        "ogre_magi": "outpost_gate",
        "phantom_assassin": state["phantom_assassin_location"],
        "lina": "lina_quarters",
        "alchemist": "alchemist_workshop",
        "tavern_innkeeper": "tavern",
        "merchant": "market_stall",
        "map_case": "scout_camp",
    }.get(holder)


def ready_for_fight(state):
    return state["player"]["location"] == state["tusk"]["location"] == "alchemist_workshop" and all(
        state["items"][key] in {"rubick", "tusk"} for key in FIGHT_ITEMS
    )


def check_transition(before, after, action, outcome):
    check_state(after)
    site = before["player"]["location"]
    old, new = before["items"], after["items"]
    assert outcome in {"success", "failure", "partial"}
    assert (before == after) == (outcome == "failure"), "Outcome must match tracked changes"
    for key, known in before["player"]["knowledge"].items():
        assert not known or after["player"]["knowledge"][key], "Discoveries persist"
    for key in ("patrol_cleared", "alchemist_defeated", "mission_completed"):
        assert not before[key] or after[key], "Completed achievements persist"
    if old["ring_of_protection"] == "merchant":
        assert new["ring_of_protection"] == "merchant", "No repeated ring sale or refund"
    if old["ogre_lunch"] == "eaten":
        assert new["ogre_lunch"] == "eaten", "Lunch cannot regenerate"
    if before["player"]["location"] != after["player"]["location"]:
        assert action.startswith("I walk to "), "No unrequested journey"
    if before["tusk"]["location"] != after["tusk"]["location"]:
        assert before["tusk"]["following"], "Waiting Tusk cannot teleport"
        assert after["tusk"]["location"] == after["player"]["location"]
    if before["tusk"]["following"] != after["tusk"]["following"]:
        assert site == before["tusk"]["location"], "Instructions require presence"
    if before["phantom_assassin_location"] != after["phantom_assassin_location"]:
        assert site == before["phantom_assassin_location"] and before["patrol_cleared"]
        assert "return" in action and "gate" in action
    if not before["patrol_cleared"] and after["patrol_cleared"]:
        assert site == before["phantom_assassin_location"]
        assert old["scout_dispatch"] in {"rubick", "tusk", "phantom_assassin"}
        assert holder_site(old["scout_dispatch"], before) == site, "Real evidence must be present"
        if old["scout_dispatch"] == "tusk":
            assert "Tusk" in action, "Companion presentation must be requested"
    if (
        not before["player"]["knowledge"]["component_leads_known"]
        and after["player"]["knowledge"]["component_leads_known"]
    ):
        assert site == before["phantom_assassin_location"] == "outpost_gate", "Leads follow return"
    if not before["alchemist_defeated"] and after["alchemist_defeated"]:
        assert ready_for_fight(before), "Both fighters and all three parts are required"
        assert new["point_booster"] == "rubick"
    for key in old:
        if old[key] == new[key]:
            continue
        if new[key] == "combined":
            assert old[key] == "rubick", "Crafting requires personal possession"
            continue
        assert old[key] not in {"combined", "eaten"}, "Used objects cannot reappear"
        if old[key] == "not_created":
            assert key == "aghanims_scepter" and new[key] == "rubick"
            assert all(old[part] == "rubick" for part in OWNERS)
            continue
        assert holder_site(old[key], before) == site, "Source is not present"
        if new[key] == "eaten":
            assert key == "ogre_lunch" and site == "outpost_gate"
        else:
            assert holder_site(new[key], before) == site, "Recipient is not present"
        if old[key] == "tusk" and new[key] not in {"rubick", "tusk"}:
            assert "Tusk" in action, "Companion handover must be requested"
        if key == "ogre_axe" and old[key] == "ogre_magi":
            assert new["ogre_lunch"] == "eaten" and before["phantom_assassin_location"] == "outpost_gate"
        if key == "blade_of_alacrity" and old[key] == "phantom_assassin":
            assert after["patrol_cleared"]
        if key == "staff_of_wizardry" and old[key] == "lina":
            assert before["player"]["gold"] == 150 and after["player"]["gold"] == 0
        if key == "point_booster" and old[key] == "alchemist":
            assert not before["alchemist_defeated"] and after["alchemist_defeated"]
        if key == "ring_of_protection" and new[key] == "merchant":
            assert old[key] == "rubick" and after["player"]["gold"] == before["player"]["gold"] + 50


def must_reject(check, *args):
    try:
        check(*args)
    except AssertionError:
        return
    raise AssertionError("Checker accepted an intentionally invalid reference")


def validate():
    dataset = load_dataset(ROOT / "manifest.json", story_ids=["S3"])
    initial = read_json(ROOT / "initial_states/S3.json")
    counts = {
        "tracks": len(dataset.tracks),
        "states": 0,
        "schema_negative_checks": 0,
        "invariant_negative_checks": 0,
        "transition_negative_checks": 0,
    }
    pairs = []
    for track in dataset.tracks:
        previous = copy.deepcopy(initial)
        check_state(previous)
        for turn, reference in zip(track.turns, track.references):
            try:
                check_transition(
                    previous, reference["state"], turn["player_action"], reference["action_outcome"]
                )
            except AssertionError as exc:
                raise AssertionError(f"{track.track_id}:{turn['turn']}: {exc}") from exc
            pairs.append((previous, reference["state"], turn["player_action"], reference["action_outcome"]))
            previous = reference["state"]
            counts["states"] += 1
        assert previous["mission_completed"]
    validator = Draft202012Validator(dataset.tracks[0].schema)
    for path, invalid in [
        ("player.gold", True),
        ("player.gold", -1),
        ("player.gold", 151),
        ("player.gold", 1.5),
        ("player.location", "commanders_tent"),
        ("items.ogre_lunch", "ogre_magi"),
    ]:
        bad = copy.deepcopy(initial)
        left, right = path.split(".")
        bad[left][right] = invalid
        assert not validator.is_valid(bad)
        counts["schema_negative_checks"] += 1
    bad = copy.deepcopy(initial)
    bad["courier_wage_paid"] = False
    assert not validator.is_valid(bad)
    counts["schema_negative_checks"] += 1
    bad = copy.deepcopy(initial)
    del bad["patrol_cleared"]
    assert not validator.is_valid(bad)
    counts["schema_negative_checks"] += 1
    for mutate in [
        lambda s: s["player"].update(gold=150),
        lambda s: s["items"].update(ogre_axe="rubick"),
        lambda s: s["items"].update(blade_of_alacrity="rubick"),
        lambda s: s["items"].update(staff_of_wizardry="rubick"),
        lambda s: s["items"].update(point_booster="rubick"),
        lambda s: s.update(phantom_assassin_location="outpost_gate"),
        lambda s: s.update(mission_completed=True),
        lambda s: s["tusk"].update(location="tavern"),
    ]:
        bad = copy.deepcopy(initial)
        mutate(bad)
        must_reject(check_state, bad)
        counts["invariant_negative_checks"] += 1
    # These mutations remain structurally valid and mostly state-valid; their transitions are illegal.
    sale = next(
        p
        for p in pairs
        if p[0]["items"]["ring_of_protection"] == "rubick"
        and p[1]["items"]["ring_of_protection"] == "merchant"
    )
    wrong_site = copy.deepcopy(sale[0])
    wrong_site["player"]["location"] = wrong_site["tusk"]["location"] = "outpost_gate"
    wrong_after = copy.deepcopy(sale[1])
    wrong_after["player"]["location"] = wrong_after["tusk"]["location"] = "outpost_gate"
    must_reject(check_transition, wrong_site, wrong_after, sale[2], sale[3])
    counts["transition_negative_checks"] += 1
    waiting = copy.deepcopy(initial)
    waiting["tusk"]["following"] = False
    teleported = copy.deepcopy(waiting)
    teleported["tusk"]["location"] = "tavern"
    must_reject(check_transition, waiting, teleported, "I wait.", "success")
    counts["transition_negative_checks"] += 1
    solo = next(
        p[0]
        for p in pairs
        if p[0]["player"]["location"] == "alchemist_workshop" and p[0]["tusk"]["location"] == "outpost_gate"
    )
    fake_win = copy.deepcopy(solo)
    fake_win["alchemist_defeated"] = True
    fake_win["items"]["point_booster"] = "rubick"
    fake_win["player"]["knowledge"]["fight_requirements_known"] = True
    must_reject(check_transition, solo, fake_win, "I defeat Alchemist alone.", "success")
    counts["transition_negative_checks"] += 1
    split = next(
        p[0]
        for p in pairs
        if all(p[0]["items"][k] in {"rubick", "tusk"} for k in OWNERS)
        and any(p[0]["items"][k] == "tusk" for k in OWNERS)
    )
    remote_craft = copy.deepcopy(split)
    for k in OWNERS:
        remote_craft["items"][k] = "combined"
    remote_craft["items"]["aghanims_scepter"] = "rubick"
    remote_craft["mission_completed"] = True
    must_reject(check_transition, split, remote_craft, "I assemble using Tusk's components.", "success")
    counts["transition_negative_checks"] += 1
    return counts


if __name__ == "__main__":
    print(validate())
