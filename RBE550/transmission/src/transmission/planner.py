import functools

import numpy as np
import scipy.spatial as sp
from astar import AStar

import transmission.parts as parts
import transmission.geometry as geo
from transmission.parts import Shaft, CaseWall

MAX_NODES = 1000
STEP_SIZE = 0.5
REWIRE_THRESHOLD = 30.
SAMPLE_BOUND_X = (0, 350)
SAMPLE_BOUND_Y = (-150, 150)
SAMPLE_BOUND_Z = (0, 400)

class RRTNode(AStar):
    def __init__(self, position, orientation):
        self.position = position
        self.orientation = orientation
        self.edges = {}

    def heuristic_cost_estimate(self, current, goal) -> float:
        return parts.pose_distance((current.position, current.orientation),
                                   (goal.position, goal.orientation))

    def path_distance_between(self, n1, n2) -> float:
        return n1.data.edges[n2.data]

    def path_neighbors(self, node):
        return node.data.edges.keys()

    def is_goal_reached(self, current, goal) -> bool:
        return current.__hash__() == goal.__hash__() # if they hash the same, they occupy the same space in the node set anyway

    @functools.cache
    def __array__(self, copy=False, dtype=np.float64):
        return np.array([*self.position, *self.orientation], dtype=dtype).reshape(7)

    @functools.cache
    def __hash__(self) -> int:
        return hash(self.position, self.orientation)

def rrt_star(shaft: Shaft, obstacles: list[Shaft|CaseWall], goal_region: geo.Box):
    root_node = RRTNode(shaft.origin, shaft.orientation)
    goal_node = RRTNode(goal_region.origin, goal_region.orientation)
    node_set = {root_node: root_node}
    kd_tree = sp.KDTree(tuple(node_set))
    temp_shaft = shaft.copy()
    solution = None
    solution_cost = np.inf
    while kd_tree.size < MAX_NODES:
        q_next = _sample(goal_node)
        q_nearest = kd_tree.query(q_next)
        q_new = q_nearest
        temp_shaft.set_pose(q_nearest[0:3], q_nearest[3:])
        total_distance = parts.pose_distance(q_nearest, q_next)
        distance = 0
        while total_distance - distance > 0.1:
            # interpolate about 1 pose distance unit (approx. translation in mm + rotation in rad) toward q_next from q_nearest
            temp_shaft.set_pose(parts.interpolate_pose(q_nearest, q_next, (distance + STEP_SIZE)/total_distance))
            valid = True
            for o in obstacles:
                if temp_shaft.collide(o):
                    valid = False
                    break

            if not valid:
                break

            # save this pose if it isn't colliding so we don't have to get all the way to the sample to expand the tree
            q_new = temp_shaft.get_pose(as_np=True)
            distance = parts.pose_distance(q_new, q_next)

        if distance > 0:
            # we tried at least one valid pose on the way to q_next, so connect it to the tree
            new_node = RRTNode(*sample_to_pose(q_new))
            nearest_to_new = parts.pose_distance(sample_to_pose(q_new), sample_to_pose(q_nearest))
            nearest_node = node_set[RRTNode(*sample_to_pose(q_nearest))]
            best_path = root_node.astar(root_node, nearest_node)
            best_cost = path_cost(best_path) + nearest_to_new
            # find the shortest path to the new node and connect there
            for d, i in kd_tree.query(q_new, np.ceil(MAX_NODES/10)):
                if d > REWIRE_THRESHOLD:
                    break
                q_try = kd_tree.data[i]
                try_to_new = parts.pose_distance(sample_to_pose(q_new), sample_to_pose(q_try))
                try_node = node_set[RRTNode(*sample_to_pose(q_try))]
                try_path = root_node.astar(root_node, try_node)
                try_cost = path_cost(try_path) + try_to_new
                if try_cost < best_cost:
                    best_path = try_path
                    best_cost = try_cost
                    nearest_node = try_node
                    nearest_to_new = try_to_new

            node_set[nearest_node].edges[new_node] = nearest_to_new # we do a little hash abuse
            node_set[new_node] = new_node
            kd_tree = sp.KDTree(tuple(node_set))
            temp_shaft.set_pose(new_node.position, new_node.orientation)
            if temp_shaft.collide(goal_region):
                if best_cost < solution_cost:
                    solution = best_path
                    solution_cost = best_cost

    return solution, solution_cost

_rng = np.random.default_rng()
_samples = np.empty((0,7))
_next_sample = 0
def _sample(q_goal: RRTNode):
    global _samples, _next_sample
    if _next_sample >= _samples.size:
        if _rng.integers(0, 1, 1, endpoint=True):
            return q_goal.__array__()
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

    result = _samples[_next_sample]
    _next_sample += 1
    return result

def hash(position, orientation):
    return int(1009*position[0] + 1013*position[1] + 1019*position[2] +
               1021*orientation[0] + 1031*orientation[1] + 1033*orientation[2] + 1039*orientation[3])

def _normalize_sample_quat(sample):
    return np.hstack([sample[0:3], sample[3:]/np.linalg.norm(sample[3:])])

def sample_to_pose(sample):
    return sample[0:3], sample[3:]

def path_cost(path):
    if path is None or len(path) <= 1:
        return 0
    next = path[1]
    return path[0].edges[next] + path_cost(path[1:])