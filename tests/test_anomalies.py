"""Ground traffic, identification, tracking and reporting of anomalies."""

from __future__ import annotations

from dataclasses import fields

import numpy as np
import pytest

from swarm_env.anomalies import NO_TAG, AnomalyConfig
from swarm_env.baselines import get_baseline
from swarm_env.observations import ANOMALY_FEATURES, BASE_FEATURES, ObservationBuilder
from swarm_env.rollout import config_from_dict, config_to_dict
from swarm_env.tracking_quality import TrackingQuality
from swarm_env.world import RewardWeights, SwarmConfig, SwarmWorld

NO_REWARD = {f.name: 0.0 for f in fields(RewardWeights)}
SCAN = 120.0  # top of the camera band: widest footprint, radius 120
BASE = np.array([250.0, 250.0, 50.0])  # spawn point of the clean map


def only(**weights: float) -> RewardWeights:
    return RewardWeights(**{**NO_REWARD, **weights})


def still_world(
    n_drones: int = 1,
    rewards: RewardWeights | None = None,
    handoff: bool = True,
    confirm: int = 0,
    **changes,
) -> SwarmWorld:
    """Clean map, one frozen intruder (walker 0) and one frozen authorized walker
    (walker 1), both parked off the map's centre until a test places them.
    Handoffs happen on the first tick in view unless ``confirm`` says otherwise."""
    anomalies = AnomalyConfig(
        n_intruders=1, n_authorized=1, walk_speed=0.0, handoff=handoff, handoff_confirm=confirm
    )
    config = SwarmConfig(
        map="clean",
        n_drones=n_drones,
        anomalies=anomalies,
        rewards=rewards or only(),
        random_building_heights=False,
    ).with_(**changes)
    world = SwarmWorld(config)
    world.reset(seed=0)
    tracker = world.anomalies
    tracker.arrival[0] = 10**9  # never arrives on its own
    tracker.active[:] = False
    return world


def place(world: SwarmWorld, walker: int, xy) -> None:
    tracker = world.anomalies
    tracker.positions[walker] = xy
    tracker.targets[walker] = xy
    tracker.active[walker] = True
    tracker.arrival[walker] = min(int(tracker.arrival[walker]), world.tick_count)
    tracker.departure[walker] = 10**9


def hover(world: SwarmWorld) -> np.ndarray:
    return np.zeros((world.n_drones, 3))


def two_intruder_world(n_drones: int = 1, rewards: RewardWeights | None = None, **anomaly_changes):
    """Clean map with two frozen intruders (walkers 0 and 1) and nobody else."""
    anomalies = AnomalyConfig(
        n_intruders=2, n_authorized=0, walk_speed=0.0, handoff_confirm=0, **anomaly_changes
    )
    world = SwarmWorld(
        SwarmConfig(
            map="clean",
            n_drones=n_drones,
            anomalies=anomalies,
            rewards=rewards or only(),
            random_building_heights=False,
        )
    )
    world.reset(seed=0)
    world.anomalies.arrival[:] = 10**9
    world.anomalies.active[:] = False
    return world


def hands_over_once(confirm: int = 0, rewards: RewardWeights | None = None) -> SwarmWorld:
    """Drone 0 tracks the intruder, then drone 1 comes and stays in view."""
    world = still_world(n_drones=2, confirm=confirm, rewards=rewards)
    world.positions[0] = [100.0, 250.0, SCAN]
    world.positions[1] = [450.0, 250.0, SCAN]
    place(world, 0, (215.0, 250.0))
    for _ in range(world.anomalies.config.handoff_cooldown):
        world.step(hover(world))
    world.positions[1] = [320.0, 250.0, SCAN]
    return world


class TestConfig:
    def test_rejects_nonsense(self):
        with pytest.raises(ValueError):
            AnomalyConfig(n_intruders=-1)
        with pytest.raises(ValueError):
            AnomalyConfig(intruder_lifetime=(300, 100))
        with pytest.raises(ValueError):
            AnomalyConfig(unknown_tag_share=1.5)

    def test_round_trips_through_json(self):
        config = SwarmConfig(anomalies=AnomalyConfig(n_intruders=5, intruder_lifetime=(80, 90)))
        assert config_from_dict(config_to_dict(config)) == config

    def test_runs_saved_before_anomalies_load_without_them(self):
        data = config_to_dict(SwarmConfig())
        del data["anomalies"]
        assert config_from_dict(data).anomalies is None

    def test_runs_saved_before_handoffs_load_without_them(self):
        data = config_to_dict(SwarmConfig())
        del data["anomalies"]["handoff"]
        assert config_from_dict(data).anomalies.handoff is False

    def test_runs_saved_before_confirmation_and_keep_load_without_them(self):
        data = config_to_dict(SwarmConfig())
        del data["anomalies"]["handoff_confirm"]
        del data["rewards"]["anomaly_keep"]
        del data["rewards"]["anomaly_release"]
        config = config_from_dict(data)
        assert config.anomalies.handoff_confirm == 0
        assert config.rewards.anomaly_keep == 0.0
        assert config.rewards.anomaly_release == 0.0
        # New runs get them.
        assert SwarmConfig().anomalies.handoff_confirm > 0
        assert SwarmConfig().rewards.anomaly_keep > 0.0


class TestIdentification:
    def test_missing_and_unregistered_identifiers_are_anomalies(self):
        for share in (0.0, 1.0):
            anomalies = AnomalyConfig(n_intruders=4, unknown_tag_share=share)
            world = SwarmWorld(SwarmConfig(map="clean", anomalies=anomalies))
            world.reset(seed=1)
            tracker = world.anomalies
            intruder_tags = tracker.tags[:4]
            if share == 0.0:
                assert np.all(intruder_tags == NO_TAG)
            else:
                assert all(int(tag) not in tracker.registry for tag in intruder_tags)
                assert np.all(intruder_tags != NO_TAG)
            assert tracker.anomalous[:4].all()
            assert not tracker.anomalous[4:].any()
            assert all(int(tag) in tracker.registry for tag in tracker.tags[4:])

    def test_an_authorized_walker_is_identified_and_never_reported(self):
        world = still_world(rewards=only(anomaly_detection=1.0, anomaly_tracking=1.0))
        world.positions[0] = [250.0, 250.0, SCAN]
        place(world, 1, (250.0, 250.0))

        rewards, metrics = world.step(hover(world))

        assert metrics["authorized_identified"] == 1
        assert metrics["anomalies_detected"] == 0
        assert not np.isfinite(world.anomalies.known_age[0, 1])
        assert rewards[0] == 0.0


class TestDetectionAndTracking:
    def test_first_sighting_pays_once_and_watching_pays_every_tick(self):
        world = still_world(rewards=only(anomaly_detection=10.0, anomaly_tracking=1.0))
        world.positions[0] = [100.0, 100.0, SCAN]
        place(world, 0, (150.0, 100.0))

        first, _ = world.step(hover(world))
        second, metrics = world.step(hover(world))

        assert first[0] == pytest.approx(11.0)
        assert second[0] == pytest.approx(1.0)
        assert world.anomalies.first_seen[0] == 1
        assert metrics["watched_anomalies"] == 1

    def test_without_handoff_two_watchers_split_the_credit(self):
        world = still_world(n_drones=2, rewards=only(anomaly_tracking=1.0), handoff=False)
        world.positions[0] = [100.0, 100.0, SCAN]
        world.positions[1] = [140.0, 100.0, SCAN]
        place(world, 0, (120.0, 100.0))

        rewards, _ = world.step(hover(world))
        assert rewards == pytest.approx([0.5, 0.5])

    def test_nothing_is_seen_outside_the_scanning_band(self):
        world = still_world(rewards=only(anomaly_detection=1.0))
        world.positions[0] = [100.0, 100.0, 150.0]
        place(world, 0, (100.0, 100.0))

        rewards, metrics = world.step(hover(world))
        assert rewards[0] == 0.0
        assert metrics["anomalies_detected"] == 0

    def test_walkers_stay_on_open_ground_and_intruders_come_and_go(self):
        world = SwarmWorld(SwarmConfig(map="city", max_ticks=600))
        world.reset(seed=3)
        tracker = world.anomalies
        intruders = range(tracker.config.n_intruders)

        for _ in range(600):
            world.step(hover(world))
            tick = world.tick_count
            for k in np.nonzero(tracker.active)[0]:
                x, y = tracker.positions[k]
                assert not world.map.is_blocked((x, y, 0.0))
            for k in intruders:
                expected = tracker.arrival[k] <= tick < tracker.departure[k]
                assert tracker.active[k] == expected


class TestReporting:
    def test_reports_hop_to_the_base_and_the_acknowledgement_hops_back(self):
        world = still_world(n_drones=2, rewards=only(anomaly_report=1.0))
        # Drone 0 is out of the base's range but within radio range of drone 1.
        world.positions[0] = [450.0, 250.0, SCAN]
        world.positions[1] = [330.0, 250.0, SCAN]
        assert np.linalg.norm(world.positions[0] - BASE) > world.anomalies.base_range
        assert np.linalg.norm(world.positions[1] - BASE) <= world.anomalies.base_range
        place(world, 0, (500.0, 250.0))

        world.step(hover(world))  # drone 0 sees it, drone 1 hears about it
        assert world.anomalies.reported_at[0] == -1
        assert world.pending_report(0)

        rewards, metrics = world.step(hover(world))  # drone 1 tells the base
        assert world.anomalies.reported_at[0] == 2
        assert metrics["anomalies_reported"] == 1
        assert rewards == pytest.approx([0.0, 1.0])
        assert not world.pending_report(1)
        assert world.pending_report(0)

        world.step(hover(world))  # the acknowledgement reaches drone 0
        assert not world.pending_report(0)

    def test_a_drone_next_to_the_base_reports_what_it_sees_at_once(self):
        world = still_world(rewards=only(anomaly_report=1.0))
        world.positions[0] = [250.0, 250.0, SCAN]
        place(world, 0, (300.0, 250.0))

        rewards, _ = world.step(hover(world))
        assert world.anomalies.reported_at[0] == 1
        assert rewards[0] == pytest.approx(1.0)

    def test_without_radio_nothing_reaches_the_base(self):
        world = still_world(communication=False)
        world.positions[0] = [250.0, 250.0, SCAN]
        place(world, 0, (300.0, 250.0))

        for _ in range(5):
            world.step(hover(world))
        assert world.anomalies.first_seen[0] == 1
        assert world.anomalies.reported_at[0] == -1

    def test_old_news_is_forgotten(self):
        world = still_world(anomalies=AnomalyConfig(n_intruders=1, n_authorized=0, memory=5.0))
        world.anomalies.active[:] = False
        world.positions[0] = [100.0, 100.0, SCAN]
        place(world, 0, (100.0, 100.0))
        world.step(hover(world))
        world.anomalies.active[0] = False  # it leaves

        for _ in range(5):
            world.step(hover(world))
        assert len(world.known_anomalies(0)[1]) == 1
        world.step(hover(world))
        assert len(world.known_anomalies(0)[1]) == 0

    def test_summary_measures_delays_and_tracking(self):
        world = still_world()
        world.positions[0] = [250.0, 250.0, SCAN]
        for _ in range(3):
            world.step(hover(world))
        place(world, 0, (260.0, 250.0))
        world.anomalies.arrival[0] = 2
        for _ in range(4):
            world.step(hover(world))

        summary = world.anomalies.summary()
        assert summary["detection_rate"] == 1.0
        assert summary["detection_delay"] == 2.0  # arrived at 2, seen at 4
        assert summary["report_delay"] == 0.0
        assert summary["tracking_share"] == 1.0


class TestObservation:
    def test_slots_point_at_known_anomalies_and_the_base(self):
        world = still_world(n_drones=2)
        world.positions[0] = [100.0, 100.0, SCAN]
        world.positions[1] = [450.0, 450.0, SCAN]
        place(world, 0, (160.0, 100.0))
        world.step(hover(world))

        builder = ObservationBuilder(world)
        obs = builder.build(0)
        first_slot = obs[builder.slice_of("anomalies")][: len(ANOMALY_FEATURES)]
        slot = dict(zip(ANOMALY_FEATURES, first_slot))
        assert slot["direction_x"] == pytest.approx(1.0)
        assert slot["direction_y"] == pytest.approx(0.0, abs=1e-6)
        assert slot["in_view"] == 1.0
        assert slot["responsible"] == 1.0
        assert slot["staleness"] == 0.0
        assert slot["present"] == 1.0

        base = dict(zip(BASE_FEATURES, obs[builder.slice_of("base")]))
        offset = BASE[:2] - world.positions[0, :2]
        toward_base = offset / np.linalg.norm(offset)
        assert [base["direction_x"], base["direction_y"]] == pytest.approx(toward_base, abs=1e-6)
        assert base["in_range"] == 0.0
        assert base["pending"] == 1.0

    def test_the_nearer_drone_is_the_responsible_one(self):
        world = still_world(n_drones=2)
        world.positions[0] = [100.0, 100.0, SCAN]
        world.positions[1] = [180.0, 100.0, SCAN]
        place(world, 0, (200.0, 100.0))
        world.step(hover(world))

        _, _, closest_for_0 = world.known_anomalies(0)
        _, _, closest_for_1 = world.known_anomalies(1)
        assert list(closest_for_0) == [False]
        assert list(closest_for_1) == [True]


class TestHandoff:
    def test_only_the_tracker_is_paid_for_watching(self):
        world = still_world(n_drones=2, rewards=only(anomaly_tracking=1.0))
        world.positions[0] = [100.0, 100.0, SCAN]
        world.positions[1] = [140.0, 100.0, SCAN]
        place(world, 0, (130.0, 100.0))

        rewards, _ = world.step(hover(world))
        assert world.anomalies.tracker[0] == 1  # the nearer of the two
        assert rewards == pytest.approx([0.0, 1.0])

    def test_the_tracker_hands_over_when_another_drone_also_sees_it(self):
        world = still_world(n_drones=2)
        world.positions[0] = [100.0, 250.0, SCAN]
        world.positions[1] = [450.0, 250.0, SCAN]  # camera radius 120 each
        place(world, 0, (215.0, 250.0))  # 115 from drone 0, 235 from drone 1

        cooldown = world.anomalies.config.handoff_cooldown
        for _ in range(cooldown):
            world.step(hover(world))
        assert world.anomalies.tracker[0] == 0  # drone 1 is too far to see it

        world.positions[1] = [320.0, 250.0, SCAN]  # 105 from the intruder: it sees it too
        _, metrics = world.step(hover(world))
        assert world.anomalies.tracker[0] == 1
        assert metrics["handoffs"] == 1
        assert list(world.known_anomalies(0)[2]) == [False]
        assert list(world.known_anomalies(1)[2]) == [True]

    def test_touching_views_alone_do_not_hand_over(self):
        world = still_world(n_drones=2)
        world.positions[0] = [100.0, 250.0, SCAN]
        world.positions[1] = [330.0, 250.0, SCAN]  # discs touch
        place(world, 0, (150.0, 250.0))  # but only drone 0 sees the intruder

        for _ in range(15):
            world.step(hover(world))
        assert world.anomalies.tracker[0] == 0
        assert world.anomalies.handoffs == 0

    def test_a_tracker_right_on_top_of_its_intruder_still_hands_over(self):
        world = still_world(n_drones=2)
        world.positions[0] = [215.0, 250.0, SCAN]  # straight above it
        world.positions[1] = [450.0, 250.0, SCAN]
        place(world, 0, (215.0, 250.0))
        cooldown = world.anomalies.config.handoff_cooldown
        for _ in range(cooldown):
            world.step(hover(world))

        world.positions[1] = [320.0, 250.0, SCAN]  # farther than drone 0, but sees it
        world.step(hover(world))
        assert world.anomalies.tracker[0] == 1

    def test_the_old_tracker_cannot_take_it_straight_back(self):
        world = still_world(n_drones=2)
        world.positions[0] = [100.0, 250.0, SCAN]
        world.positions[1] = [450.0, 250.0, SCAN]
        place(world, 0, (215.0, 250.0))
        config = world.anomalies.config
        for _ in range(config.handoff_cooldown):
            world.step(hover(world))
        world.positions[1] = [320.0, 250.0, SCAN]
        world.step(hover(world))
        assert world.anomalies.tracker[0] == 1

        # Drone 0 flies off and comes back: it is a newcomer again, but has to wait.
        world.positions[0] = [100.0, 450.0, SCAN]
        world.step(hover(world))
        world.positions[0] = [100.0, 250.0, SCAN]
        for _ in range(config.handback_after - 2):
            world.step(hover(world))
        assert world.anomalies.tracker[0] == 1
        world.step(hover(world))
        assert world.anomalies.tracker[0] == 0
        assert world.anomalies.handoffs == 2

    def test_drones_watching_together_do_not_pass_it_around(self):
        world = still_world(n_drones=2)
        world.positions[0] = [100.0, 100.0, SCAN]
        world.positions[1] = [140.0, 100.0, SCAN]
        place(world, 0, (130.0, 100.0))  # both see it from the first tick
        for _ in range(100):
            world.step(hover(world))
        assert world.anomalies.tracker[0] == 1  # the nearer one took it and keeps it
        assert world.anomalies.handoffs == 0

    def test_the_old_tracker_still_watching_does_not_take_it_back(self):
        world = still_world(n_drones=2)
        world.positions[0] = [100.0, 250.0, SCAN]
        world.positions[1] = [450.0, 250.0, SCAN]
        place(world, 0, (215.0, 250.0))
        for _ in range(world.anomalies.config.handoff_cooldown):
            world.step(hover(world))
        world.positions[1] = [320.0, 250.0, SCAN]
        for _ in range(100):
            world.step(hover(world))
        assert world.anomalies.tracker[0] == 1
        assert world.anomalies.handoffs == 1

    def test_a_tracker_that_loses_its_anomaly_lets_it_go(self):
        world = still_world(
            anomalies=AnomalyConfig(n_intruders=1, n_authorized=1, walk_speed=0.0, release_after=5)
        )
        world.anomalies.active[:] = False
        world.positions[0] = [100.0, 100.0, SCAN]
        place(world, 0, (100.0, 100.0))
        world.step(hover(world))
        assert world.anomalies.tracker[0] == 0

        world.positions[0] = [400.0, 400.0, SCAN]
        for _ in range(5):
            world.step(hover(world))
        assert world.anomalies.tracker[0] == 0
        world.step(hover(world))
        assert world.anomalies.tracker[0] == -1

    def test_handoffs_are_logged(self):
        world = hands_over_once()
        world.step(hover(world))
        tick = world.tick_count
        assert world.anomalies.handoff_log == [(tick, 0, 0, 1)]


class TestHandoffConfirmation:
    def test_a_drone_passing_by_does_not_take_over(self):
        world = hands_over_once(confirm=10)
        for _ in range(5):  # in view for 5 ticks, then gone
            world.step(hover(world))
        world.positions[1] = [450.0, 250.0, SCAN]
        for _ in range(20):
            world.step(hover(world))
        assert world.anomalies.tracker[0] == 0
        assert world.anomalies.handoffs == 0

    def test_a_drone_that_stays_takes_over_once_confirmed(self):
        world = hands_over_once(confirm=10)
        for _ in range(10):  # first tick in view plus 9 more
            world.step(hover(world))
        assert world.anomalies.tracker[0] == 0
        world.step(hover(world))
        assert world.anomalies.tracker[0] == 1
        assert world.anomalies.handoffs == 1

    def test_the_tracker_keeps_being_paid_while_the_receiver_confirms(self):
        world = hands_over_once(confirm=10, rewards=only(anomaly_tracking=1.0))
        rewards, _ = world.step(hover(world))
        assert rewards == pytest.approx([1.0, 0.0])


class TestKeepAndRelease:
    def test_keeping_one_in_view_pays_once_on_top_of_each_tracked_one(self):
        world = two_intruder_world(rewards=only(anomaly_tracking=1.0, anomaly_keep=1.0))
        world.positions[0] = [100.0, 100.0, SCAN]
        place(world, 0, (130.0, 100.0))
        place(world, 1, (70.0, 100.0))

        both, _ = world.step(hover(world))
        assert both[0] == pytest.approx(3.0)  # 2 tracked + 1 for keeping some

        place(world, 1, (400.0, 400.0))  # one walks out of view
        one, _ = world.step(hover(world))
        assert one[0] == pytest.approx(2.0)

        place(world, 0, (400.0, 100.0))  # and the other
        none, _ = world.step(hover(world))
        assert none[0] == pytest.approx(0.0)

    def test_dropping_a_lost_intruder_is_penalised_once(self):
        world = still_world(
            rewards=only(anomaly_release=1.0),
            anomalies=AnomalyConfig(n_intruders=1, n_authorized=1, walk_speed=0.0, release_after=5),
        )
        world.anomalies.active[:] = False
        world.positions[0] = [100.0, 100.0, SCAN]
        place(world, 0, (100.0, 100.0))
        world.step(hover(world))

        world.positions[0] = [400.0, 400.0, SCAN]
        rewards = [world.step(hover(world))[0][0] for _ in range(8)]
        assert rewards == pytest.approx([0, 0, 0, 0, 0, -1, 0, 0])
        assert world.anomalies.summary()["releases"] == 1.0

    def test_an_intruder_leaving_the_map_is_not_a_release(self):
        world = still_world(rewards=only(anomaly_release=1.0))
        world.positions[0] = [100.0, 100.0, SCAN]
        place(world, 0, (100.0, 100.0))
        world.step(hover(world))
        world.anomalies.departure[0] = world.tick_count + 1
        for _ in range(100):
            rewards, _ = world.step(hover(world))
            assert rewards[0] == 0.0
        assert world.anomalies.releases == 0


class TestRespondBaseline:
    def test_the_closest_drone_goes_after_the_anomaly(self):
        world = still_world(n_drones=2)
        world.positions[0] = [100.0, 100.0, SCAN]
        world.positions[1] = [100.0, 400.0, SCAN]
        place(world, 0, (200.0, 100.0))
        world.step(hover(world))

        policy = get_baseline("heatmap_respond")
        policy.reset(world, seed=0)
        start = np.linalg.norm(world.positions[:, :2] - [200.0, 100.0], axis=1)
        for _ in range(25):  # 100 units at 5 per tick, with room to spare
            world.step(policy.act(world, np.arange(2)))
        end = np.linalg.norm(world.positions[:, :2] - [200.0, 100.0], axis=1)

        assert end[0] < 5.0 < start[0]
        assert world.anomalies.watched_ticks[0] == world.anomalies.active_ticks[0]

    def test_responding_pays_more_than_only_patrolling(self):
        """The reward should rank the behaviour we want: same patrol, plus
        following the intruders, beats the patrol alone."""
        def run(policy_name: str, seed: int) -> tuple[float, float]:
            world = SwarmWorld(SwarmConfig(map="city", n_drones=4, max_ticks=600))
            world.reset(seed=seed)
            policy = get_baseline(policy_name)
            policy.reset(world, seed=seed)
            total = 0.0
            for _ in range(600):
                rewards, _ = world.step(policy.act(world, np.arange(4)))
                total += float(rewards.sum())
            return total, world.anomalies.summary()["tracking_share"]

        for seed in (0, 1):
            patrol_reward, patrol_tracking = run("heatmap_walk", seed)
            respond_reward, respond_tracking = run("heatmap_respond", seed)
            assert respond_tracking > patrol_tracking
            assert respond_reward > patrol_reward


class TestGroupBaseline:
    def fly(self, world: SwarmWorld, name: str, ticks: int, between=None) -> None:
        policy = get_baseline(name)
        policy.reset(world, seed=0)
        for _ in range(ticks):
            if between is not None:
                between(world)
            world.step(policy.act(world, np.arange(world.n_drones)))

    def test_two_intruders_that_fit_in_the_camera_are_both_kept_in_view(self):
        # 150 apart: one camera (radius 120) can hold both from the middle.
        for name, both_in_view in (("heatmap_group", True), ("heatmap_respond", False)):
            world = two_intruder_world()
            world.positions[0] = [275.0, 250.0, SCAN]
            place(world, 0, (200.0, 250.0))
            place(world, 1, (350.0, 250.0))
            self.fly(world, name, 40)
            assert bool(world.anomalies.seen[0, :2].all()) is both_in_view, name
        assert np.linalg.norm(world.positions[0, :2] - [275.0, 250.0]) > 50.0

    def test_when_one_gets_away_it_stays_with_the_other(self):
        world = two_intruder_world()
        world.positions[0] = [250.0, 250.0, SCAN]
        place(world, 0, (200.0, 250.0))
        place(world, 1, (300.0, 250.0))
        self.fly(world, "heatmap_group", 5)

        def walk_away(w: SwarmWorld) -> None:
            x = min(float(w.anomalies.positions[1, 0]) + 4.0, 495.0)
            place(w, 1, (x, 250.0))

        self.fly(world, "heatmap_group", 80, between=walk_away)
        assert world.anomalies.seen[0, 0]
        assert np.linalg.norm(world.positions[0, :2] - [200.0, 250.0]) < 10.0


class TestTrackingQuality:
    def test_a_clean_handoff_scores_full_marks(self):
        world = hands_over_once()
        quality = TrackingQuality(world)
        for _ in range(80):
            world.step(hover(world))
            quality.record()
        summary = quality.summary()
        assert summary["handoff_receiver_view"] == 1.0
        assert summary["handoff_continuous"] == 1.0
        assert summary["handoff_bounce"] == 0.0

    def test_a_drone_that_keeps_both_intruders_keeps_them_all(self):
        world = two_intruder_world()
        world.positions[0] = [100.0, 100.0, SCAN]
        place(world, 0, (130.0, 100.0))
        place(world, 1, (70.0, 100.0))
        quality = TrackingQuality(world)
        for _ in range(40):
            world.step(hover(world))
            quality.record()
        summary = quality.summary()
        assert summary["group_events"] == 1.0
        assert summary["group_keep_any"] == 1.0
        assert summary["group_keep_share"] == 1.0

    def test_losing_both_counts_as_keeping_none(self):
        world = two_intruder_world()
        world.positions[0] = [100.0, 100.0, SCAN]
        place(world, 0, (130.0, 100.0))
        place(world, 1, (70.0, 100.0))
        quality = TrackingQuality(world)
        for t in range(40):
            if t == 5:
                world.positions[0] = [400.0, 400.0, SCAN]
            world.step(hover(world))
            quality.record()
        summary = quality.summary()
        assert summary["group_keep_any"] == 0.0
        assert summary["group_keep_share"] == 0.0
