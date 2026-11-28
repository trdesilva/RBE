import geometry as geo
import collision as col
import numpy as np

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
        self.direction = np.array(direction) / d_norm if d_norm > 0 else np.array((0, 0, 1))
        direction_rot_axis = np.cross([0, 0, 1], self.direction)
        angle = np.asin(np.linalg.norm(direction_rot_axis))
        self.pitch_axis = geo.rodrigues_rotate(np.array([0, 1, 0]), direction_rot_axis, angle)
        self.yaw_axis = geo.rodrigues_rotate(np.array([1, 0, 0]), direction_rot_axis, angle)

    def collide(self, other):
        # TODO transform cylinders to world coordinate frame before checks
        if isinstance(other, Shaft):
            for c1 in self.cylinders:
                for c2 in other.cylinders:
                    if col.check_cylinders(c1, c2):
                        return True
            return False

        elif isinstance(other, CaseWall):
            for cyl in self.cylinders:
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