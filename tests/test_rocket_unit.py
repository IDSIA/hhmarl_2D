import unittest

from simulator.cmano_simulator import CmanoSimulator, Position, Unit
from simulator.rocket_unit import Rocket


class RocketFriendlyCheckTest(unittest.TestCase):
    def check_collision(self, source_id, target_id, nearby_id, expected_id,
                        teams=(2, 2), friendly_check=True, removed_id=None):
        sim = CmanoSimulator(num_units=teams[0], num_opp_units=teams[1])
        for i in range(1, sum(teams) + 1):
            sim.add_unit(Unit("aircraft", Position(0, i, 1000), 0, 0))

        rocket = Rocket(sim.get_unit(nearby_id).position.copy(), 0, sim.utc_time,
                        sim.get_unit(target_id), sim.get_unit(source_id), friendly_check)
        sim.add_unit(rocket)
        if removed_id is not None:
            sim.remove_unit(removed_id)

        before = set(sim.active_units)
        events = rocket.update(1, sim)
        if expected_id is None:
            self.assertEqual(events, [])
            self.assertEqual(set(sim.active_units), before)
        else:
            self.assertEqual([e.unit_destroyed.id for e in events], [expected_id])
            self.assertEqual(set(sim.active_units), before - {rocket.id, expected_id})

    def test_each_team_can_hit_its_own_teammate(self):
        self.check_collision(1, 3, 2, 2)
        self.check_collision(3, 1, 4, 4)

    def test_unrelated_opponent_is_not_a_teammate(self):
        self.check_collision(3, 1, 2, None)

    def test_unequal_teams_skip_removed_teammates(self):
        self.check_collision(2, 1, 4, 4, teams=(1, 3), removed_id=3)

    def test_source_is_excluded(self):
        self.check_collision(3, 1, 3, None)

    def test_disabled_friendly_check_still_allows_target_hits(self):
        self.check_collision(3, 1, 4, None, friendly_check=False)
        self.check_collision(3, 1, 1, 1, friendly_check=False)
