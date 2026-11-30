import functools
import matplotlib.pyplot as plt

import numpy as np
import scipy.spatial as sp
from astar import AStar

import transmission.parts as parts
import transmission.geometry as geo
from transmission.parts import Shaft, CaseWall

MAX_NODES = 1000
STEP_SIZE = 1
REWIRE_THRESHOLD = 30.
SAMPLE_BOUND_X = (0, 350)
SAMPLE_BOUND_Y = (-150, 200)
SAMPLE_BOUND_Z = (0, 400)

class RRTNode(AStar):
    def __init__(self, position, orientation, parent=None, cost=0.0):
        self.position = position
        self.orientation = orientation
        self.parent = parent
        self.cost = cost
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

def rrt_star(shaft: Shaft, obstacles: list[Shaft|CaseWall], goal_region: geo.Box, fig: plt.Figure | None = None):
    ax = None
    sample_artists = []
    if fig is not None:
        ax = fig if hasattr(fig, 'plot_surface') else (fig.axes[0] if fig.axes else fig.add_subplot(111, projection='3d'))

    root_node = RRTNode(shaft.origin, shaft.orientation)
    goal_orientation = parts.rotation_from_z_to_vector(goal_region.direction).as_quat()
    goal_node = RRTNode(goal_region.origin, goal_orientation)
    nodes = [root_node]
    node_coords = np.empty((MAX_NODES, 7), dtype=float)
    node_coords[0] = root_node.__array__()
    num_nodes = 1
    sample_count = 0
    kd_tree = sp.KDTree(node_coords[:1])
    kd_tree_size = 1
    kdtree_rebuild_interval = 32
    temp_shaft = shaft.copy()
    solution = None
    solution_cost = np.inf
    while num_nodes < MAX_NODES:
        q_next = _sample(goal_node)
        sample_count += 1
        if ax is not None and sample_count % 10 == 0 and shaft.bounding_cylinder is not None:
            for art in sample_artists:
                art.remove()
            colls_before = len(ax.collections)
            parts.transform_cylinder(shaft.bounding_cylinder, *sample_to_pose(q_next)).render(ax, alpha=0.1, color='magenta')
            sample_artists = list(ax.collections[colls_before:])
            plt.pause(0.001)

        _, kd_i = kd_tree.query(q_next)
        if kd_tree_size < num_nodes:
            tail_dists = np.linalg.norm(node_coords[kd_tree_size:num_nodes] - q_next, axis=1)
            tail_best = int(np.argmin(tail_dists))
            if tail_dists[tail_best] < np.linalg.norm(node_coords[kd_i] - q_next):
                kd_i = kd_tree_size + tail_best
        q_nearest = node_coords[kd_i]
        q_new = q_nearest
        temp_shaft.set_pose(*sample_to_pose(q_nearest))
        total_distance = parts.pose_distance(sample_to_pose(q_nearest), sample_to_pose(q_next))
        t_step = STEP_SIZE / total_distance if total_distance > 0 else 1.0
        t = t_step
        while t < 1 and total_distance * (1 - t + t_step) > 0.1:
            # interpolate about 1 pose distance unit (approx. translation in mm + rotation in rad) toward q_next from q_nearest
            temp_shaft.set_pose(*parts.interpolate_pose(sample_to_pose(q_nearest), sample_to_pose(q_next), t))
            valid = True
            for o in obstacles:
                if temp_shaft.collide(o):
                    valid = False
                    break

            if not valid:
                break

            # save this pose if it isn't colliding so we don't have to get all the way to the sample to expand the tree
            q_new = temp_shaft.get_pose(as_np=True)
            t += t_step

        if t > t_step:
            # we tried at least one valid pose on the way to q_next, so connect it to the tree
            nearest_to_new = parts.pose_distance(sample_to_pose(q_new), sample_to_pose(q_nearest))
            nearest_node = nodes[kd_i]
            best_cost = nearest_node.cost + nearest_to_new
            # find the shortest path to the new node and connect there
            for d, i in zip(*kd_tree.query(q_new, int(np.ceil(MAX_NODES/10)))):
                if d > REWIRE_THRESHOLD:
                    break
                q_try = node_coords[i]
                try_to_new = parts.pose_distance(sample_to_pose(q_new), sample_to_pose(q_try))
                try_node = nodes[i]
                try_cost = try_node.cost + try_to_new
                if try_cost < best_cost:
                    best_cost = try_cost
                    nearest_node = try_node
                    nearest_to_new = try_to_new
            for i in range(kd_tree_size, num_nodes):
                q_try = node_coords[i]
                if np.linalg.norm(q_try - q_new) > REWIRE_THRESHOLD:
                    continue
                try_to_new = parts.pose_distance(sample_to_pose(q_new), sample_to_pose(q_try))
                try_node = nodes[i]
                try_cost = try_node.cost + try_to_new
                if try_cost < best_cost:
                    best_cost = try_cost
                    nearest_node = try_node
                    nearest_to_new = try_to_new

            new_node = RRTNode(*sample_to_pose(q_new), parent=nearest_node, cost=best_cost)
            nearest_node.edges[new_node] = nearest_to_new
            nodes.append(new_node)
            node_coords[num_nodes] = q_new
            num_nodes += 1
            if ax is not None:
                ax.plot([nearest_node.position[0], new_node.position[0]],
                        [nearest_node.position[1], new_node.position[1]],
                        [nearest_node.position[2], new_node.position[2]],
                        color='blue', linewidth=1.0, alpha=0.7)
                if (num_nodes - 1) % 10 == 0 and shaft.bounding_cylinder is not None:
                    parts.transform_cylinder(shaft.bounding_cylinder, new_node.position, new_node.orientation).render(ax, alpha=0.1, color='cyan')
                    plt.pause(0.001)

            if num_nodes - kd_tree_size >= kdtree_rebuild_interval or num_nodes == MAX_NODES:
                kd_tree = sp.KDTree(node_coords[:num_nodes])
                kd_tree_size = num_nodes
            print(f'added node {num_nodes} at {q_new}')
            temp_shaft.set_pose(new_node.position, new_node.orientation)
            if temp_shaft.collide(goal_region):
                print(f'found solution with cost {best_cost} after {num_nodes} nodes added')
                if best_cost < solution_cost:
                    solution = []
                    curr = new_node
                    while curr is not None:
                        solution.append(curr)
                        curr = curr.parent
                    solution.reverse()
                    solution_cost = best_cost

    for art in sample_artists:
        art.remove()

    return solution, solution_cost

_rng = np.random.default_rng()
_samples = np.empty((0,7))
_next_sample = 0
def _sample(q_goal: RRTNode):
    global _samples, _next_sample
    if _next_sample >= _samples.shape[0]:
        if _rng.integers(0, 5, 1) == 0:
            return q_goal.__array__()
        else:
            _next_sample = 0
            _samples = np.column_stack((_rng.uniform(*SAMPLE_BOUND_X, 20),
                                        _rng.uniform(*SAMPLE_BOUND_Y, 20),
                                        _rng.uniform(*SAMPLE_BOUND_Z, 20),
                                        _rng.uniform(-1, 1, 20), # quat_x
                                        _rng.uniform(-1, 1, 20), # quat_y
                                        _rng.uniform(-1, 1, 20), # quat_z
                                        _rng.uniform(-1, 1, 20))) # quat_w
            _samples[:, 3:] /= np.linalg.norm(_samples[:, 3:], axis=1, keepdims=True)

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
