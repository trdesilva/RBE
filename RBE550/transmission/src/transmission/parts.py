import geometry as geo
import collision as col
import numpy as np


def get_transform_matrix(origin, direction):
    """
    Constructs a 4x4 homogeneous transformation matrix that transforms coordinates
    from the local frame (origin at `origin`, z-axis aligned to `direction`) to the
    global coordinate frame.

    :param origin: Origin vector of the local frame in the global coordinate frame.
    :param direction: Global representation of the (0, 0, 1) direction vector of the local frame.
    :return: 4x4 homogeneous transformation matrix as a numpy array.
    """
    origin = np.asarray(origin, dtype=float)
    direction = np.asarray(direction, dtype=float)
    d_norm = np.linalg.norm(direction)
    d = direction / d_norm if d_norm > 0 else np.array([0.0, 0.0, 1.0])

    z_local = np.array([0.0, 0.0, 1.0])
    v = np.cross(z_local, d)
    c = np.dot(z_local, d)
    s = np.linalg.norm(v)

    if s < 1e-12:
        if c > 0:
            R = np.eye(3)
        else:
            R = np.array([
                [1.0, 0.0, 0.0],
                [0.0, -1.0, 0.0],
                [0.0, 0.0, -1.0]
            ])
    else:
        vx = np.array([
            [0.0, -v[2], v[1]],
            [v[2], 0.0, -v[0]],
            [-v[1], v[0], 0.0]
        ])
        R = np.eye(3) + vx + (vx @ vx) / (1.0 + c)

    T = np.eye(4)
    T[:3, :3] = R
    T[:3, 3] = origin
    return T


def transform_cylinder(cylinder: geo.Cylinder, origin, direction) -> geo.Cylinder:
    """
    Transform a Cylinder from the local coordinate frame to the global coordinate frame.

    :param cylinder: A Cylinder in the local coordinate frame.
    :param origin: The origin vector of the local frame in the global coordinate frame.
    :param direction: The global representation of the (0, 0, 1) direction vector of the local frame.
    :return: The corresponding global coordinate frame representation of the Cylinder.
    """
    T = get_transform_matrix(origin, direction)

    orig_h = np.append(cylinder.origin, 1.0)
    global_origin = (T @ orig_h)[:3]

    dir_h = np.append(cylinder.direction, 0.0)
    global_direction = (T @ dir_h)[:3]

    return geo.Cylinder(global_origin, cylinder.radius, cylinder.height, global_direction)


# Aliases for convenience and compatibility
transform_to_global = transform_cylinder
local_to_global = transform_cylinder
transform_cylinder_to_global = transform_cylinder
cylinder_to_global = transform_cylinder


def stack_cylinder_args(cylinder_args, offset, radius, height):
    last = cylinder_args[-1]
    last_height = last[0] + last[2] if len(cylinder_args) > 1 else 0  # ignore the axle everything is stacked on
    cylinder_args.append((last_height + offset, radius, height))
    return cylinder_args


class Shaft:
    def __init__(self, cylinder_args, origin, direction):
        """
        Construct a collection of cylinders representing an axle and gears mounted to it.
        :param cylinder_args: A tuple of (origin_z, radius, height) representing the axle and gears on this Shaft as
        concentric cylinders.
        :param origin: The point that should be used as the center of rotation in the global coordinate frame. The
        cylinders will be placed at the origin + (their origin_z * Shaft direction).
        :param direction: The direction of the cylinders' axes (positive z-axis in the Shaft coordinate frame).
        """
        self.cylinders = []
        for origin_z, radius, height in cylinder_args:
            self.cylinders.append(geo.Cylinder((0, 0, origin_z), radius, height, (0, 0, 1)))
        self.origin = origin
        d_norm = np.linalg.norm(direction)
        self.direction = np.array(direction, dtype=float) / d_norm if d_norm > 0 else np.array((0.0, 0.0, 1.0))
        direction_rot_axis = np.cross([0, 0, 1], self.direction)
        angle = np.asin(np.clip(np.linalg.norm(direction_rot_axis), -1.0, 1.0))
        self.pitch_axis = geo.rodrigues_rotate(np.array([0, 1, 0]), direction_rot_axis, angle)
        self.yaw_axis = geo.rodrigues_rotate(np.array([1, 0, 0]), direction_rot_axis, angle)

    def get_global_cylinders(self):
        return [transform_cylinder(c, self.origin, self.direction) for c in self.cylinders]

    def render(self, fig, **kwargs):
        """
        Renders the cylinders of the Shaft as 3D surfaces in the given matplotlib figure or axes.

        :param fig: A matplotlib Figure or Axes3D instance.
        :param kwargs: Additional keyword arguments passed to Cylinder.render (e.g., color, alpha).
        :return: The 3D axes (Axes3D) containing the rendered shaft.
        """
        if hasattr(fig, 'plot_surface'):
            ax = fig
        elif hasattr(fig, 'axes'):
            ax = None
            for a in fig.axes:
                if hasattr(a, 'plot_surface'):
                    ax = a
                    break
            if ax is None:
                ax = fig.add_subplot(111, projection='3d')
        else:
            raise TypeError(f"Expected a matplotlib Figure or Axes3D, got {type(fig)}")

        for cyl in self.get_global_cylinders():
            cyl.render(ax, **kwargs)
        return ax

    plot = render

    def collide(self, other):
        cylinders_self = self.get_global_cylinders()
        if isinstance(other, Shaft):
            cylinders_other = other.get_global_cylinders()
            for c1 in cylinders_self:
                for c2 in cylinders_other:
                    if col.check_cylinders(c1, c2):
                        return True
            return False

        elif isinstance(other, CaseWall):
            for cyl in cylinders_self:
                for face in other.body.faces.values():
                    if col.check_bounded_plane(cyl, face.verts):
                        in_hole = False
                        for hole in other.holes:
                            if isinstance(hole, geo.Cylinder) and col.check_hole(cyl, hole):
                                in_hole = True
                                break
                            elif isinstance(hole, geo.Box):
                                through_side = False
                                for hole_side in [hole.faces[i] for i in ((0, -1, 0),
                                                                          (0, 1, 0),
                                                                          (-1, 0, 0),
                                                                          (1, 0, 0))]:
                                    if col.check_bounded_plane(cyl, hole_side.verts):
                                        through_side = True
                                        break
                                if not through_side:
                                    if (col.check_bounded_plane(cyl, hole.faces[(0, 0, -1)].verts) or
                                        col.check_bounded_plane(cyl, hole.faces[(0, 0, 1)].verts)):
                                        in_hole = True
                                        break

                        if not in_hole:
                            return True

        return False

    def translate(self, vec):
        self.origin += vec

    def rot_pitch(self, angle):
        self.yaw_axis = geo.rodrigues_rotate(self.yaw_axis, self.pitch_axis, angle)
        self.direction = geo.rodrigues_rotate(self.direction, self.pitch_axis, angle)

    def rot_yaw(self, angle):
        self.pitch_axis = geo.rodrigues_rotate(self.pitch_axis, self.yaw_axis, angle)
        self.direction = geo.rodrigues_rotate(self.direction, self.yaw_axis, angle)


class CaseWall:
    """
    A wall of the transmission case, which is a rectangular prism that may have rectangular or cylindrical holes.
    """
    def __init__(self, origin, width, length, height, holes):
        self.body = geo.Box(origin, width, length, height, (0, 0, 1))
        self.holes = holes

    def render(self, fig, render_holes=True, **kwargs):
        """
        Renders the CaseWall body and its holes as 3D surfaces in the given matplotlib figure or axes.

        :param fig: A matplotlib Figure or Axes3D instance.
        :param render_holes: Whether to also render holes in the wall.
        :param kwargs: Keyword arguments passed to plot_surface for the wall body.
        :return: The 3D axes (Axes3D) containing the rendered wall.
        """
        if hasattr(fig, 'plot_surface'):
            ax = fig
        elif hasattr(fig, 'axes'):
            ax = None
            for a in fig.axes:
                if hasattr(a, 'plot_surface'):
                    ax = a
                    break
            if ax is None:
                ax = fig.add_subplot(111, projection='3d')
        else:
            raise TypeError(f"Expected a matplotlib Figure or Axes3D, got {type(fig)}")

        self.body.render(ax, **kwargs)
        if render_holes:
            hole_kwargs = kwargs.copy()
            hole_kwargs.setdefault('alpha', 0.4)
            if 'color' not in hole_kwargs and 'facecolor' not in hole_kwargs and 'facecolors' not in hole_kwargs:
                hole_kwargs['color'] = 'red'
            for hole in self.holes:
                if hasattr(hole, 'render'):
                    hole.render(ax, **hole_kwargs)
        return ax

    plot = render
