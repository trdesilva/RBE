import numpy as np
import scipy.spatial as sp

import transmission.parts as parts
import transmission.geometry as geo
from transmission.parts import Shaft, CaseWall

MAX_NODES = 1000
STEP_SIZE = 0.5
SAMPLE_BOUND_X = (0, 350)
SAMPLE_BOUND_Y = (-150, 150)
SAMPLE_BOUND_Z = (0, 400)

class RRTNode:
    def __init__(self, position, orientation):
        self.position = position
        self.orientation = orientation
        self.edges = []

    def __array__(self):
        return np.array([*self.position, *self.orientation]).reshape(1, 7)

def rrt_star(shaft: Shaft, obstacles: list[Shaft|CaseWall], goal_region: geo.Box):
    root_node = RRTNode(shaft.origin, shaft.orientation)
    goal_node = RRTNode(goal_region.origin, goal_region.orientation)
    node_set = {root_node}
    kd_tree = sp.cKDTree(root_node)
    temp_shaft = shaft.copy()
    while kd_tree.size < MAX_NODES:
        q_next = _sample(goal_node)
        q_nearest = kd_tree.query(q_next)
        q_new = q_nearest
        temp_shaft.set_pose(q_nearest[0:3], q_nearest[3:])
        total_distance = parts.pose_distance(q_nearest, q_next)
        distance = 0
        while total_distance - distance > 0.1:
            temp_shaft.set_pose(parts.interpolate_pose(q_new, q_next, (distance + STEP_SIZE)/total_distance))
            valid = True
            for o in obstacles:
                if temp_shaft.collide(o):
                    valid = False
                    break

            if not valid:
                break

            q_new = temp_shaft.get_pose(as_np=True)
            distance = parts.pose_distance(q_new, q_next)
        if distance > 0:
            pass

_rng = np.random.default_rng()
_samples = np.empty((0,7))
_next_sample = 0
def _sample(q_goal: RRTNode):
    global _samples, _next_sample
    if _next_sample >= _samples.size:
        if _rng.integers(0, 1, 1, endpoint=True):
            return q_goal
        else:
            _next_sample = 0
            _samples = np.column_stack((_rng.uniform(*SAMPLE_BOUND_X, 100),
                                        _rng.uniform(*SAMPLE_BOUND_Y, 100),
                                        _rng.uniform(*SAMPLE_BOUND_Z, 100),
                                        _rng.uniform(-1, 1, 100), # quat_x
                                        _rng.uniform(-1, 1, 100), # quat_y
                                        _rng.uniform(-1, 1, 100), # quat_z
                                        _rng.uniform(-1, 1, 100))) # quat_w
            _samples = np.apply_along_axis(_normalize_sample_quat, 0, _samples)

    result = RRTNode(_samples[_next_sample, 0:3], _samples[_next_sample, 3:])
    _next_sample += 1
    return result


def _normalize_sample_quat(sample):
    return np.hstack([sample[0, 0:3], sample[0, 3:]/np.linalg.norm(sample[0, 3:])]).reshape(1,7)