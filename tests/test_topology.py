from vlzsreid.core.config import TopologyConfig
from vlzsreid.core.types import CameraConfig
from vlzsreid.identity.topology import Topology


def _cameras():
    return [
        CameraConfig("cam_01", "synthetic:cam_01", location=(0.0, 0.0)),
        CameraConfig("cam_02", "synthetic:cam_02", location=(10.0, 0.0)),
        CameraConfig("cam_03", "synthetic:cam_03", location=(20.0, 0.0)),
    ]


def test_line_topology_direct_and_multihop():
    topology = Topology(_cameras(), TopologyConfig(enabled=True, auto_line=True))
    direct = topology.prior("cam_01", "cam_02")
    assert direct.known
    assert direct.distance_m == 10.0
    assert direct.min_time == -40.0
    assert direct.max_time == 40.0

    multi = topology.prior("cam_01", "cam_03")
    assert multi.known
    assert multi.distance_m == 20.0
    assert multi.min_time == -80.0
    assert multi.max_time == 80.0
    assert topology.distance("cam_01", "cam_03") == 20.0


def test_unknown_pair_degrades_gracefully():
    topology = Topology(_cameras(), TopologyConfig(enabled=False))
    prior = topology.prior("cam_01", "cam_03")
    assert not prior.known
    assert prior.max_time == 300.0
    # Coordinates are still available for spatial scoring.
    assert prior.distance_m == 20.0


def test_same_camera_prior():
    topology = Topology(_cameras(), TopologyConfig(enabled=True, auto_line=True))
    prior = topology.prior("cam_01", "cam_01")
    assert prior.known
    assert prior.distance_m == 0.0
    assert prior.min_time == 0.0
