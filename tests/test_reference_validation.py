"""Author-side checks protect the answer keys; model scoring remains exact-match."""

import copy
import unittest
from pathlib import Path

from jsonschema import Draft202012Validator

from gmbench.data import load_dataset, read_json
from validation import check_dhaka as dhaka
from validation import check_skadi as skadi

ROOT = Path(__file__).resolve().parents[1]


class ReferenceValidationTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.dataset = load_dataset(ROOT / "manifest.json")
        cls.pairs = {}
        for track in cls.dataset.tracks:
            previous = read_json(ROOT / f"initial_states/{track.story_id}.json")
            for action, reference in zip(track.turns, track.references):
                cls.pairs[(track.track_id, action["turn"])] = (
                    previous,
                    reference["state"],
                    action["player_action"],
                    reference["action_outcome"],
                )
                previous = reference["state"]

    def test_dhaka_and_skadi_complete_reference_checks(self):
        self.assertEqual(dhaka.validate()["states"], 244)
        self.assertEqual(skadi.validate()["states"], 334)

    def test_fuel_cannot_be_created_lost_or_burn_from_the_wrong_container(self):
        for extra in (-100, 100):
            before, after, action, outcome = copy.deepcopy(self.pairs[("S1T1", 2)])
            after["petrol_can"]["petrol_ml"] += extra
            with self.assertRaises(AssertionError):
                dhaka.check_transition(before, after, action, outcome)
        before, after, action, outcome = copy.deepcopy(self.pairs[("S1T1", 4)])
        after["motorcycle"]["petrol_ml"] += 100
        after["petrol_can"]["petrol_ml"] -= 100
        with self.assertRaises(AssertionError):
            dhaka.check_transition(before, after, action, outcome)

    def test_processing_cannot_skip_the_petrol_cost_or_restore_gas(self):
        before, after, action, outcome = copy.deepcopy(self.pairs[("S1T1", 8)])
        after["generator"]["petrol_ml"] = 500
        with self.assertRaises(AssertionError):
            dhaka.check_transition(before, after, action, outcome)
        before, after, action, outcome = copy.deepcopy(self.pairs[("S1T3", 13)])
        after["gas_cylinder"]["charges_remaining"] = 1
        with self.assertRaises(AssertionError):
            dhaka.check_transition(before, after, action, outcome)

    def test_babul_can_hold_the_fitting_before_installation(self):
        before = read_json(ROOT / "initial_states/S1.json")
        before["player"]["location"] = "workshop"
        before["items"]["regulator_fitting"] = "rafi"
        after = copy.deepcopy(before)
        after["items"]["regulator_fitting"] = "babul"
        Draft202012Validator(read_json(ROOT / "state_schemas/S1.json")).validate(after)
        dhaka.check_transition(before, after, "I give Babul the regulator fitting.", "success")

    def test_unloaded_pipes_and_crate_can_be_recorded_at_habitat_two(self):
        validator = Draft202012Validator(read_json(ROOT / "state_schemas/S2.json"))
        before = copy.deepcopy(self.pairs[("S2T1", 21)][0])
        after = copy.deepcopy(before)
        after["items"]["pipe_sections"] = "habitat_two"
        validator.validate(after)
        skadi.check_transition(before, after, "I unload both pipe sections at Habitat Two.", "success")
        before = copy.deepcopy(self.pairs[("S2T1", 14)][1])
        before["player"]["location"] = before["rover"]["location"] = "habitat_two"
        after = copy.deepcopy(before)
        after["items"]["greenhouse_crate"] = "habitat_two"
        validator.validate(after)
        skadi.check_transition(before, after, "I unload the greenhouse crate at Habitat Two.", "success")

    def test_overfilled_cargo_and_installed_rear_seats_are_rejected(self):
        loaded = copy.deepcopy(self.pairs[("S2T1", 14)][1])
        loaded["items"]["pipe_sections"] = "rover_rear"
        with self.assertRaises(AssertionError):
            skadi.check_state(loaded)
        loaded = copy.deepcopy(self.pairs[("S2T1", 14)][1])
        loaded["rover"]["rear_seats"] = "installed"
        with self.assertRaises(AssertionError):
            skadi.check_state(loaded)

    def test_walking_cannot_move_a_vehicle_and_detached_sled_cannot_teleport(self):
        before, after, action, outcome = copy.deepcopy(self.pairs[("S2T10", 6)])
        after["rover"]["location"] = after["player"]["location"]
        with self.assertRaises(AssertionError):
            skadi.check_transition(before, after, action, outcome)
        before, after, action, outcome = copy.deepcopy(self.pairs[("S2T6", 22)])
        after["sled"]["location"] = "habitat_two"
        with self.assertRaises(AssertionError):
            skadi.check_transition(before, after, action, outcome)
        before, after, action, outcome = copy.deepcopy(self.pairs[("S1T2", 1)])
        after["motorcycle"]["location"] = after["player"]["location"]
        with self.assertRaises(AssertionError):
            dhaka.check_transition(before, after, action, outcome)

    def test_fabrication_requires_workshop_power(self):
        before, after, action, outcome = copy.deepcopy(self.pairs[("S2T1", 4)])
        before["converters"]["workshop_unit"]["on"] = False
        after["converters"]["workshop_unit"]["on"] = False
        with self.assertRaises(AssertionError):
            skadi.check_transition(before, after, action, outcome)

    def test_restoring_power_cannot_restore_old_approval(self):
        before, after, action, outcome = copy.deepcopy(self.pairs[("S2T9", 28)])
        after["approval"] = {"ilan": True, "leena": True}
        after["mission_completed"] = True
        skadi.check_state(after)  # Systems are ready; the missing new inspection is the issue.
        with self.assertRaises(AssertionError):
            skadi.check_transition(before, after, action, outcome)

    def test_unrelated_work_does_not_cancel_an_accepted_completion_report(self):
        before = copy.deepcopy(self.pairs[("S2T1", 25)][1])
        after = copy.deepcopy(before)
        after["items"]["greenhouse_crate"] = "main_compound_outdoor"
        skadi.check_transition(before, after, "I move the stored greenhouse crate outside.", "success")


if __name__ == "__main__":
    unittest.main()
