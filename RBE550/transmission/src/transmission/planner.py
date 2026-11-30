import functools
import matplotlib.pyplot as plt

import numpy as np
import scipy.spatial as sp
from astar import AStar

import transmission.parts as parts
import transmission.geometry as geo
from transmission.parts import Shaft, CaseWall

MAX_NODES = 1000
STEP_SIZE = 1.5
REWIRE_THRESHOLD = 30.
SAMPLE_BOUND_X = (0, 350)
SAMPLE_BOUND_Y = (-150, 225)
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

    def __repr__(self):
        return f'Node ({self.position}, {self.orientation}) -> {len(self.edges.keys())} edges'

def _edge_collision_free(temp_shaft: Shaft, obstacles, pose1, pose2, dist: float) -> bool:
    n_steps = max(1, int(np.ceil(dist / STEP_SIZE)))
    for s in range(1, n_steps):
        t = s / n_steps
        temp_shaft.set_pose(*parts.interpolate_pose(pose1, pose2, t))
        for o in obstacles:
            if temp_shaft.collide(o):
                return False
    return True

def rrt_star(shaft: Shaft, obstacles: list[Shaft|CaseWall], goal_region: geo.Box, fig: plt.Figure | None = None):
    ax = None
    sample_artists = []
    node_cyl_artists = []
    pending_edges = []
    complete_paths = []

    rendered_shortest_path = None
    rendered_median_path = None
    rendered_longest_path = None

    shortest_cyl_artists = []
    shortest_line_artists = []
    median_cyl_artists = []
    median_line_artists = []
    longest_cyl_artists = []
    longest_line_artists = []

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
        if ax is not None and sample_count % 10 == 0:
            for art in sample_artists:
                art.remove()
            s_pos, s_quat = sample_to_pose(q_next)
            colls_before = len(ax.collections)
            lines_before = len(ax.lines)
            if shaft.bounding_cylinder is not None:
                parts.transform_cylinder(shaft.bounding_cylinder, s_pos, s_quat).render(ax, alpha=0.1, color='magenta')
            ax.plot([s_pos[0]], [s_pos[1]], [s_pos[2]], marker='o', markersize=3, color='magenta')
            sample_artists = list(ax.collections[colls_before:]) + list(ax.lines[lines_before:])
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
            # interpolate about STEP_SIZE pose distance units toward q_next from q_nearest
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
            new_pose = sample_to_pose(q_new)
            nearest_to_new = parts.pose_distance(new_pose, sample_to_pose(q_nearest))
            nearest_node = nodes[kd_i]
            best_cost = nearest_node.cost + nearest_to_new
            # find the shortest collision-free path to the new node and connect there
            candidates = []
            for d, i in zip(*kd_tree.query(q_new, int(np.ceil(MAX_NODES/10)))):
                if d > REWIRE_THRESHOLD:
                    break
                q_try = node_coords[i]
                try_to_new = parts.pose_distance(new_pose, sample_to_pose(q_try))
                try_node = nodes[i]
                try_cost = try_node.cost + try_to_new
                if try_cost < best_cost:
                    candidates.append((try_cost, try_to_new, try_node))
            for i in range(kd_tree_size, num_nodes):
                q_try = node_coords[i]
                if np.linalg.norm(q_try - q_new) > REWIRE_THRESHOLD:
                    continue
                try_to_new = parts.pose_distance(new_pose, sample_to_pose(q_try))
                try_node = nodes[i]
                try_cost = try_node.cost + try_to_new
                if try_cost < best_cost:
                    candidates.append((try_cost, try_to_new, try_node))
            if candidates:
                candidates.sort(key=lambda c: c[0])
                for try_cost, try_to_new, try_node in candidates:
                    if _edge_collision_free(temp_shaft, obstacles, (try_node.position, try_node.orientation), new_pose, try_to_new):
                        best_cost = try_cost
                        nearest_node = try_node
                        nearest_to_new = try_to_new
                        break

            new_node = RRTNode(*new_pose, parent=nearest_node, cost=best_cost)
            nearest_node.edges[new_node] = nearest_to_new
            nodes.append(new_node)
            node_coords[num_nodes] = q_new
            num_nodes += 1
            if ax is not None:
                pending_edges.append((nearest_node.position, new_node.position))
                if (num_nodes - 1) % 10 == 0:
                    xs, ys, zs = [], [], []
                    for p1, p2 in pending_edges:
                        xs.extend([p1[0], p2[0], np.nan])
                        ys.extend([p1[1], p2[1], np.nan])
                        zs.extend([p1[2], p2[2], np.nan])
                    ax.plot(xs, ys, zs, color='blue', linewidth=1.0, alpha=0.7)
                    pending_edges.clear()

                    if solution is None and shaft.bounding_cylinder is not None:
                        colls_before = len(ax.collections)
                        parts.transform_cylinder(shaft.bounding_cylinder, new_node.position, new_node.orientation).render(ax, alpha=0.1, color='cyan')
                        node_cyl_artists.extend(ax.collections[colls_before:])
                    plt.pause(0.0001)

            if num_nodes - kd_tree_size >= kdtree_rebuild_interval or num_nodes == MAX_NODES:
                kd_tree = sp.KDTree(node_coords[:num_nodes])
                kd_tree_size = num_nodes
            print(f'added node {num_nodes} at {q_new}')
            temp_shaft.set_pose(new_node.position, new_node.orientation)
            if temp_shaft.collide(goal_region):
                print(f'found solution with cost {best_cost} after {num_nodes} nodes added')
                path = []
                curr = new_node
                while curr is not None:
                    path.append(curr)
                    curr = curr.parent
                path.reverse()
                complete_paths.append((best_cost, path))
                complete_paths.sort(key=lambda x: x[0])

                n_paths = len(complete_paths)
                idx_shortest = 0
                idx_longest = n_paths - 1
                idx_median = n_paths // 2

                target_shortest = complete_paths[idx_shortest][1]
                target_longest = complete_paths[idx_longest][1] if idx_longest != idx_shortest else None
                target_median = complete_paths[idx_median][1] if (idx_median != idx_shortest and idx_median != idx_longest) else None

                if ax is not None:
                    if solution is None:
                        for art in node_cyl_artists:
                            art.remove()
                        node_cyl_artists.clear()

                    changed = False

                    if target_longest is not rendered_longest_path:
                        changed = True
                        for art in longest_cyl_artists:
                            art.remove()
                        longest_cyl_artists.clear()
                        for art in longest_line_artists:
                            art.remove()
                        longest_line_artists.clear()

                        if target_longest is not None:
                            colls_before = len(ax.collections)
                            lines_before = len(ax.lines)
                            if shaft.bounding_cylinder is not None:
                                for n in target_longest[::4]:
                                    parts.transform_cylinder(shaft.bounding_cylinder, n.position, n.orientation).render(ax, alpha=0.1, color='red')
                            longest_cyl_artists = list(ax.collections[colls_before:])
                            sol_pts = np.array([n.position for n in target_longest])
                            ax.plot(sol_pts[:, 0], sol_pts[:, 1], sol_pts[:, 2],
                                    color='red', linewidth=2.0, label='Longest Path')
                            longest_line_artists = list(ax.lines[lines_before:])
                        rendered_longest_path = target_longest

                    if target_median is not rendered_median_path:
                        changed = True
                        for art in median_cyl_artists:
                            art.remove()
                        median_cyl_artists.clear()
                        for art in median_line_artists:
                            art.remove()
                        median_line_artists.clear()

                        if target_median is not None:
                            colls_before = len(ax.collections)
                            lines_before = len(ax.lines)
                            if shaft.bounding_cylinder is not None:
                                for n in target_median[::4]:
                                    parts.transform_cylinder(shaft.bounding_cylinder, n.position, n.orientation).render(ax, alpha=0.1, color='yellow')
                            median_cyl_artists = list(ax.collections[colls_before:])
                            sol_pts = np.array([n.position for n in target_median])
                            ax.plot(sol_pts[:, 0], sol_pts[:, 1], sol_pts[:, 2],
                                    color='yellow', linewidth=2.0, label='Median Path')
                            median_line_artists = list(ax.lines[lines_before:])
                        rendered_median_path = target_median

                    if target_shortest is not rendered_shortest_path:
                        changed = True
                        for art in shortest_cyl_artists:
                            art.remove()
                        shortest_cyl_artists.clear()
                        for art in shortest_line_artists:
                            art.remove()
                        shortest_line_artists.clear()

                        if target_shortest is not None:
                            colls_before = len(ax.collections)
                            lines_before = len(ax.lines)
                            if shaft.bounding_cylinder is not None:
                                for n in target_shortest[::4]:
                                    parts.transform_cylinder(shaft.bounding_cylinder, n.position, n.orientation).render(ax, alpha=0.1, color='green')
                            shortest_cyl_artists = list(ax.collections[colls_before:])
                            sol_pts = np.array([n.position for n in target_shortest])
                            ax.plot(sol_pts[:, 0], sol_pts[:, 1], sol_pts[:, 2],
                                    color='lime', linewidth=3.0, label='Solution Path')
                            shortest_line_artists = list(ax.lines[lines_before:])
                        rendered_shortest_path = target_shortest

                    if changed:
                        plt.pause(0.001)

                solution = target_shortest
                solution_cost = complete_paths[0][0]

    for art in sample_artists:
        art.remove()

    if ax is not None and pending_edges:
        xs, ys, zs = [], [], []
        for p1, p2 in pending_edges:
            xs.extend([p1[0], p2[0], np.nan])
            ys.extend([p1[1], p2[1], np.nan])
            zs.extend([p1[2], p2[2], np.nan])
        ax.plot(xs, ys, zs, color='blue', linewidth=1.0, alpha=0.7)
        pending_edges.clear()

    if solution is not None:
        for art in (shortest_cyl_artists + median_cyl_artists + longest_cyl_artists):
            art.remove()
        shortest_cyl_artists.clear()
        median_cyl_artists.clear()
        longest_cyl_artists.clear()
        if ax is not None:
            plt.pause(0.001)

    return solution, solution_cost

def animate_path(shaft: Shaft, path: list[RRTNode], fig: plt.Figure | None = None,
                 step_size: float = 2.0, delay: float = 0.01, color: str = 'steelblue',
                 alpha: float = 1.0, repeat: bool = False):
    """
    Animates the shaft following the given path of RRTNode waypoints.
    Interpolates poses between consecutive nodes for smooth motion.
    """
    if not path or fig is None:
        return

    ax = fig if hasattr(fig, 'plot_surface') else (fig.axes[0] if fig.axes else None)
    if ax is None:
        return

    # Generate interpolated poses along the path
    poses = []
    for i in range(len(path) - 1):
        n1 = path[i]
        n2 = path[i + 1]
        p1 = (n1.position, n1.orientation)
        p2 = (n2.position, n2.orientation)
        dist = parts.pose_distance(p1, p2)
        n_steps = max(1, int(np.ceil(dist / step_size)))
        for s in range(n_steps):
            t = s / n_steps
            pos_t, rot_t = parts.interpolate_pose(p1, p2, t)
            poses.append((pos_t, rot_t.as_quat()))
    poses.append((path[-1].position, path[-1].orientation))

    first_pass = True
    ax.view_init(elev=30, azim=35)
    while first_pass or repeat:
        first_pass = False
        for pos, rot in poses:
            shaft.clear_render()
            shaft.set_pose(pos, rot)
            shaft.render(ax, color=color, alpha=alpha)
            ax.azim += 1.5
            plt.pause(delay)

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
            _samples = np.column_stack((_rng.uniform(*SAMPLE_BOUND_X, 10),
                                        _rng.uniform(*SAMPLE_BOUND_Y, 10),
                                        _rng.uniform(*SAMPLE_BOUND_Z, 10),
                                        _rng.uniform(-1, 1, 10), # quat_x
                                        _rng.uniform(-1, 1, 10), # quat_y
                                        _rng.uniform(-1, 1, 10), # quat_z
                                        _rng.uniform(-1, 1, 10))) # quat_w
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
