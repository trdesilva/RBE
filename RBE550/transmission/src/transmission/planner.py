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

    @functools.cache
    def __array__(self, copy=False, dtype=np.float64):
        return np.array([*self.position, *self.orientation], dtype=dtype).reshape(7)

    def __hash__(self) -> int:
        return q_hash(self.position, self.orientation)

    def __eq__(self, o: object) -> bool:
        if isinstance(o, RRTNode):
            return np.allclose(self.position, o.position) and np.allclose(self.orientation, o.orientation)
        elif isinstance(o, np.ndarray):
            return np.allclose(self.__array__(), o)
        elif hasattr(o, '__iter__'):
            return np.allclose(self.__array__(), np.array(o))
        return False

def rrt_star(shaft: Shaft, obstacles: list[Shaft|CaseWall], goal_region: geo.Box):
    root_node = RRTNode(shaft.origin, shaft.orientation)
    goal_orientation = parts.rotation_from_z_to_vector(goal_region.direction).as_quat()
    goal_node = RRTNode(goal_region.origin, goal_orientation)
    node_set = {root_node: root_node}
    kd_tree = sp.KDTree(tuple(node_set))
    temp_shaft = shaft.copy()
    solution = None
    solution_cost = np.inf
    while kd_tree.n < MAX_NODES:
        q_next = _sample(goal_node)
        _, kd_i = kd_tree.query(q_next)
        q_nearest = kd_tree.data[kd_i]
        q_new = q_nearest
        temp_shaft.set_pose(*sample_to_pose(q_nearest))
        total_distance = parts.pose_distance(sample_to_pose(q_nearest), sample_to_pose(q_next))
        distance = total_distance
        while distance > 0.1 and (total_distance - distance + STEP_SIZE)/total_distance < 1:
            # interpolate about 1 pose distance unit (approx. translation in mm + rotation in rad) toward q_next from q_nearest
            temp_shaft.set_pose(*parts.interpolate_pose(sample_to_pose(q_nearest), sample_to_pose(q_next),
                                                       (total_distance - distance + STEP_SIZE)/total_distance))
            valid = True
            for o in obstacles:
                if temp_shaft.collide(o):
                    valid = False
                    break

            if not valid:
                break

            # save this pose if it isn't colliding so we don't have to get all the way to the sample to expand the tree
            q_new = temp_shaft.get_pose(as_np=True)
            distance = parts.pose_distance(sample_to_pose(q_new), sample_to_pose(q_next))

        if distance < total_distance:
            # we tried at least one valid pose on the way to q_next, so connect it to the tree
            new_node = RRTNode(*sample_to_pose(q_new))
            nearest_to_new = parts.pose_distance(sample_to_pose(q_new), sample_to_pose(q_nearest))
            nearest_node = node_set[RRTNode(*sample_to_pose(q_nearest))]
            best_path = root_node.astar(root_node, nearest_node)
            best_cost = path_cost(best_path) + nearest_to_new
            # find the shortest path to the new node and connect there
            for d, i in zip(*kd_tree.query(q_new, np.ceil(MAX_NODES/10))):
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
            kd_tree = sp.KDTree(tuple(node_set.keys()))
            print(f'added node {kd_tree.n} at {q_new}')
            temp_shaft.set_pose(new_node.position, new_node.orientation)
            if temp_shaft.collide(goal_region):
                print(f'found solution with cost {best_cost} after {kd_tree.size} nodes added')
                if best_cost < solution_cost:
                    solution = best_path
                    solution_cost = best_cost

    return solution, solution_cost

_rng = np.random.default_rng()
_samples = np.empty((0,7))
_next_sample = 0
def _sample(q_goal: RRTNode):
    global _samples, _next_sample
    if _next_sample >= _samples.shape[0]:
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

def q_hash(position, orientation):
    return int(1009*position[0] + 1013*position[1] + 1019*position[2] +
               1021*orientation[0] + 1031*orientation[1] + 1033*orientation[2] + 1039*orientation[3])

def _normalize_sample_quat(sample):
    return np.hstack([sample[0:3], sample[3:]/np.linalg.norm(sample[3:])])

def sample_to_pose(sample):
    return sample[0:3], sample[3:]

def path_cost(path):
    if path is None:
        return 0
    path = list(path)
    if len(path) < 2:
        return 0
    next_node = path[1]
    return path[0].edges[next_node] + path_cost(path[1:])
