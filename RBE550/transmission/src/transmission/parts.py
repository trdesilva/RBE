import transmission.geometry as geo
import transmission.collision as col
import numpy as np
from scipy.spatial.transform import Rotation


def rotation_from_z_to_vector(vec):
    """
    Computes a scipy.spatial.transform.Rotation that maps the canonical z-axis
    (0, 0, 1) to the given direction vector.
    """
    d = np.asarray(vec, dtype=float)
    d_norm = np.linalg.norm(d)
    if d_norm == 0:
        return Rotation.identity()
    d = d / d_norm
    z_local = np.array([0.0, 0.0, 1.0])
    v = np.cross(z_local, d)
    c = float(np.dot(z_local, d))
    s = float(np.linalg.norm(v))
    if s < 1e-12:
        if c > 0:
            return Rotation.identity()
        else:
            return Rotation.from_rotvec(np.array([np.pi, 0.0, 0.0]))
    rotvec = (v / s) * np.arctan2(s, c)
    return Rotation.from_rotvec(rotvec)


def get_transform_matrix(origin, orientation_or_direction):
    """
    Constructs a 4x4 homogeneous transformation matrix that transforms coordinates
    from the local frame (origin at `origin`, orientation given by quaternion,
    scipy.spatial.transform.Rotation, or target (0, 0, 1) direction vector) to the
    global coordinate frame.

    :param origin: Origin vector of the local frame in the global coordinate frame.
    :param orientation_or_direction: 4-element quaternion [x, y, z, w], Rotation object,
                                    or 3-element direction vector.
    :return: 4x4 homogeneous transformation matrix as a numpy array.
    """
    origin = np.asarray(origin, dtype=float)
    if isinstance(orientation_or_direction, Rotation):
        R = orientation_or_direction.as_matrix()
    elif len(orientation_or_direction) == 4:
        R = Rotation.from_quat(orientation_or_direction).as_matrix()
    else:
        R = rotation_from_z_to_vector(orientation_or_direction).as_matrix()

    T = np.eye(4)
    T[:3, :3] = R
    T[:3, 3] = origin
    return T


def transform_cylinder(cylinder: geo.Cylinder, origin, orientation_or_direction) -> geo.Cylinder:
    """
    Transform a Cylinder from the local coordinate frame to the global coordinate frame.

    :param cylinder: A Cylinder in the local coordinate frame.
    :param origin: The origin vector of the local frame in the global coordinate frame.
    :param orientation_or_direction: 4-element quaternion [x, y, z, w], Rotation object,
                                    or 3-element direction vector.
    :return: The corresponding global coordinate frame representation of the Cylinder.
    """
    if isinstance(orientation_or_direction, Rotation):
        rot = orientation_or_direction
    elif len(orientation_or_direction) == 4:
        rot = Rotation.from_quat(orientation_or_direction)
    else:
        rot = rotation_from_z_to_vector(orientation_or_direction)

    origin = np.asarray(origin, dtype=float)
    global_origin = rot.apply(cylinder.origin) + origin
    global_direction = rot.apply(cylinder.direction)

    return geo.Cylinder(global_origin, cylinder.radius, cylinder.height, global_direction)


# Aliases for convenience and compatibility
transform_to_global = transform_cylinder
local_to_global = transform_cylinder
transform_cylinder_to_global = transform_cylinder
cylinder_to_global = transform_cylinder


def interpolate_pose(pose1, pose2, t):
    """
    Interpolates between pose1 and pose2 at parameter t in [0, 1] using Euclidean
    linear interpolation for position and spherical linear interpolation (Slerp)
    for orientation.

    :param pose1: (position, orientation) where orientation is a Rotation or [x, y, z, w] quaternion.
    :param pose2: (position, orientation) where orientation is a Rotation or [x, y, z, w] quaternion.
    :param t: float in [0, 1] or 1D array of floats.
    :return: (interpolated_pos, interpolated_rot)
    """
    p1, r1 = pose1
    p2, r2 = pose2
    p1 = np.asarray(p1, dtype=float)
    p2 = np.asarray(p2, dtype=float)
    if not isinstance(r1, Rotation):
        r1 = Rotation.from_quat(r1) if len(r1) == 4 else rotation_from_z_to_vector(r1)
    if not isinstance(r2, Rotation):
        r2 = Rotation.from_quat(r2) if len(r2) == 4 else rotation_from_z_to_vector(r2)

    r_rel = r1.inv() * r2
    t_arr = np.asarray(t, dtype=float)
    if t_arr.ndim == 0:
        pos_t = (1.0 - t_arr) * p1 + t_arr * p2
        rot_t = r1 * Rotation.from_rotvec(r_rel.as_rotvec() * t_arr)
    else:
        pos_t = (1.0 - t_arr[:, None]) * p1 + t_arr[:, None] * p2
        rot_t = r1 * Rotation.from_rotvec(np.outer(t_arr, r_rel.as_rotvec()))
    return pos_t, rot_t


def pose_distance(pose1, pose2, weight_rot=1.0):
    """
    Computes SE(3) distance between two poses:
    D = ||pos1 - pos2||_2 + weight_rot * angle(rot1, rot2).

    :param pose1: (position, orientation)
    :param pose2: (position, orientation)
    :param weight_rot: Weight assigned to angular distance (in radians).
    :return: Scalar distance.
    """
    p1, r1 = pose1
    p2, r2 = pose2
    p1 = np.asarray(p1, dtype=float)
    p2 = np.asarray(p2, dtype=float)
    dist_pos = float(np.linalg.norm(p1 - p2))

    if not isinstance(r1, Rotation):
        r1 = Rotation.from_quat(r1) if len(r1) == 4 else rotation_from_z_to_vector(r1)
    if not isinstance(r2, Rotation):
        r2 = Rotation.from_quat(r2) if len(r2) == 4 else rotation_from_z_to_vector(r2)

    dist_rot = float((r1.inv() * r2).magnitude())
    return dist_pos + weight_rot * dist_rot


def stack_cylinder_args(cylinder_args, offset, radius, height):
    last = cylinder_args[-1]
    last_height = last[0] + last[2] if len(cylinder_args) > 1 else cylinder_args[0][0]
    cylinder_args.append((last_height + offset, radius, height))
    return cylinder_args


class Shaft:
    def __init__(self, cylinder_args, origin, orientation=None, direction=None):
        """
        Construct a collection of cylinders representing an axle and gears mounted to it,
        with full 6 degrees of freedom (3D position and unit quaternion orientation).

        :param cylinder_args: A tuple/list of (origin_z, radius, height) representing the axle
                              and gears on this Shaft as concentric cylinders along the local z-axis.
        :param origin: The 3D position vector of the local frame origin in the global frame.
        :param orientation: 3D orientation as a scipy.spatial.transform.Rotation, a 4-element
                            quaternion [x, y, z, w], or a 3-element direction vector.
        :param direction: Alternative parameter name for passing a 3-element direction vector
                          for backward compatibility.
        """
        # Shaft uses the centroid of the first Cylinder (midpoint along its axis) as its origin
        midpoint_z = cylinder_args[0][0] + cylinder_args[0][2] / 2.0 if len(cylinder_args) > 0 else 0.0
        self.cylinders = []
        for origin_z, radius, height in cylinder_args:
            self.cylinders.append(geo.Cylinder((0, 0, origin_z - midpoint_z), radius, height, (0, 0, 1)))
        self.origin = np.asarray(origin, dtype=float)

        orient_arg = orientation if orientation is not None else direction
        if orient_arg is None:
            self.rotation = Rotation.identity()
        elif isinstance(orient_arg, Rotation):
            self.rotation = orient_arg
        elif len(orient_arg) == 4:
            self.rotation = Rotation.from_quat(orient_arg)
        elif len(orient_arg) == 3:
            self.rotation = rotation_from_z_to_vector(orient_arg)
        else:
            raise ValueError(f"Invalid orientation/direction: {orient_arg}")

    @property
    def orientation(self) -> np.ndarray:
        """Quaternion representation [x, y, z, w]."""
        return self.rotation.as_quat()

    @orientation.setter
    def orientation(self, value):
        if isinstance(value, Rotation):
            self.rotation = value
        elif len(value) == 4:
            self.rotation = Rotation.from_quat(value)
        elif len(value) == 3:
            self.rotation = rotation_from_z_to_vector(value)
        else:
            raise ValueError(f"Invalid orientation format: {value}")

    @property
    def direction(self) -> np.ndarray:
        """Global representation of the local (0, 0, 1) direction vector."""
        return self.rotation.apply(np.array([0.0, 0.0, 1.0]))

    @direction.setter
    def direction(self, value):
        self.rotation = rotation_from_z_to_vector(value)

    @property
    def pitch_axis(self) -> np.ndarray:
        """Global representation of the local (0, 1, 0) pitch axis."""
        return self.rotation.apply(np.array([0.0, 1.0, 0.0]))

    @property
    def yaw_axis(self) -> np.ndarray:
        """Global representation of the local (1, 0, 0) yaw axis."""
        return self.rotation.apply(np.array([1.0, 0.0, 0.0]))

    @property
    def rotation_matrix(self) -> np.ndarray:
        """3x3 orthonormal rotation matrix corresponding to current orientation."""
        return self.rotation.as_matrix()

    def translate(self, vec):
        """Translates shaft origin by vec in global coordinates."""
        self.origin = self.origin + np.asarray(vec, dtype=float)

    def rot_roll(self, angle):
        """Rotate around the shaft's longitudinal direction (6th DOF) by angle in radians."""
        r_rot = Rotation.from_rotvec(self.direction * angle)
        self.rotation = r_rot * self.rotation

    def rot_pitch(self, angle):
        """Rotate around the shaft's pitch axis by angle in radians."""
        r_rot = Rotation.from_rotvec(self.pitch_axis * angle)
        self.rotation = r_rot * self.rotation

    def rot_yaw(self, angle):
        """Rotate around the shaft's yaw axis by angle in radians."""
        r_rot = Rotation.from_rotvec(self.yaw_axis * angle)
        self.rotation = r_rot * self.rotation

    def rotate(self, rotation_or_rotvec):
        """Apply an arbitrary rotation (Rotation, quaternion, or 3D rotation vector)."""
        if isinstance(rotation_or_rotvec, Rotation):
            r_rot = rotation_or_rotvec
        elif len(rotation_or_rotvec) == 4:
            r_rot = Rotation.from_quat(rotation_or_rotvec)
        elif len(rotation_or_rotvec) == 3:
            r_rot = Rotation.from_rotvec(rotation_or_rotvec)
        else:
            raise ValueError(f"Invalid rotation input: {rotation_or_rotvec}")
        self.rotation = r_rot * self.rotation

    def set_pose(self, origin=None, orientation=None):
        """Directly set position and/or orientation."""
        if origin is not None:
            self.origin = np.asarray(origin, dtype=float)
        if orientation is not None:
            self.orientation = orientation

    def get_pose(self, as_np = False) -> tuple[np.ndarray, np.ndarray]|np.ndarray:
        """Returns (origin, quaternion [x, y, z, w])."""
        return (self.origin.copy(), self.orientation.copy()) if not as_np else np.hstack([self.origin, self.orientation])

    def copy(self) -> "Shaft":
        """Returns an independent copy of this Shaft."""
        s = Shaft([], self.origin.copy(), orientation=self.rotation)
        s.cylinders = list(self.cylinders)
        return s

    def get_global_cylinders(self):
        rot = self.rotation
        orig = self.origin
        res = []
        for c in self.cylinders:
            go = rot.apply(c.origin) + orig
            gd = rot.apply(c.direction)
            res.append(geo.Cylinder(go, c.radius, c.height, gd))
        return res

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
