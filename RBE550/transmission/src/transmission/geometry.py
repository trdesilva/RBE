import numpy as np
import matplotlib.pyplot as plt


def rodrigues_rotate(vectors, axis, angle):
    vectors = np.asarray(vectors, dtype=float)
    axis = np.asarray(axis, dtype=float)
    axis_norm = np.linalg.norm(axis)
    if axis_norm == 0 or angle == 0:
        return vectors.copy()
    axis = axis / axis_norm
    if len(vectors.shape) > 1 and vectors.shape[1] > 1:
        return np.apply_along_axis(lambda v: rodrigues_rotate(v, axis, angle), 1, vectors)
    else:
        cross = np.cross(axis, vectors)
        return (axis * np.dot(axis, vectors) +
                np.cross(np.cos(angle) * cross, axis) +
                np.sin(angle) * cross)


class Cylinder:
    def __init__(self, origin, radius, height, direction):
        self.origin = np.array(origin, dtype=float)
        self.height = height
        self.radius = radius
        d_norm = np.linalg.norm(direction)
        self.direction = np.array(direction, dtype=float)/d_norm if d_norm > 0 else np.array((0.0, 0.0, 1.0))

    def __repr__(self):
        return f'{self.radius}r x {self.height}h @ {self.origin}, {self.direction}'

    def render(self, fig, resolution=20, caps=True, **kwargs):
        """
        Renders the Cylinder as a 3D surface in the given matplotlib figure or axes.

        :param fig: A matplotlib Figure or Axes3D instance.
        :param resolution: Number of points along the circumference.
        :param caps: Whether to render the end caps of the cylinder.
        :param kwargs: Additional keyword arguments passed to plot_surface (e.g., color, alpha).
        :return: The 3D axes (Axes3D) containing the rendered cylinder.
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

        d = self.direction
        # Choose a reference vector not parallel to d to construct an orthonormal basis
        ref = np.array([1.0, 0.0, 0.0]) if abs(d[0]) < 0.9 else np.array([0.0, 1.0, 0.0])
        u = np.cross(d, ref)
        u /= np.linalg.norm(u)
        v = np.cross(d, u)

        theta = np.linspace(0, 2 * np.pi, resolution)
        z = np.linspace(0, self.height, 10)
        theta_grid, z_grid = np.meshgrid(theta, z)

        # Lateral surface
        x = self.origin[0] + z_grid * d[0] + self.radius * (np.cos(theta_grid) * u[0] + np.sin(theta_grid) * v[0])
        y = self.origin[1] + z_grid * d[1] + self.radius * (np.cos(theta_grid) * u[1] + np.sin(theta_grid) * v[1])
        z_coords = self.origin[2] + z_grid * d[2] + self.radius * (np.cos(theta_grid) * u[2] + np.sin(theta_grid) * v[2])

        surf = ax.plot_surface(x, y, z_coords, **kwargs)

        if caps:
            cap_kwargs = kwargs.copy()
            if 'color' not in cap_kwargs and 'facecolor' not in cap_kwargs and 'facecolors' not in cap_kwargs:
                fc = surf.get_facecolor()
                if len(fc) > 0:
                    cap_kwargs['color'] = fc[0]

            r_vals = np.linspace(0, self.radius, 10)
            r_grid, theta_cap = np.meshgrid(r_vals, theta)

            # Bottom cap at origin
            x_bot = self.origin[0] + r_grid * (np.cos(theta_cap) * u[0] + np.sin(theta_cap) * v[0])
            y_bot = self.origin[1] + r_grid * (np.cos(theta_cap) * u[1] + np.sin(theta_cap) * v[1])
            z_bot = self.origin[2] + r_grid * (np.cos(theta_cap) * u[2] + np.sin(theta_cap) * v[2])
            ax.plot_surface(x_bot, y_bot, z_bot, **cap_kwargs)

            # Top cap at origin + height * direction
            top_origin = self.origin + self.height * d
            x_top = top_origin[0] + r_grid * (np.cos(theta_cap) * u[0] + np.sin(theta_cap) * v[0])
            y_top = top_origin[1] + r_grid * (np.cos(theta_cap) * u[1] + np.sin(theta_cap) * v[1])
            z_top = top_origin[2] + r_grid * (np.cos(theta_cap) * u[2] + np.sin(theta_cap) * v[2])
            ax.plot_surface(x_top, y_top, z_top, **cap_kwargs)

        return ax

    plot = render


class Rectangle:
    def __init__(self, center, width, height, direction, verts=None):
        self.center = np.asarray(center, dtype=float)
        self.direction = np.asarray(direction, dtype=float)
        d_norm = np.linalg.norm(self.direction)
        self.direction = self.direction / d_norm if d_norm > 0 else np.array([0.0, 0.0, 1.0])
        self.width = width
        self.height = height

        if verts is not None:
            self.verts = np.asarray(verts, dtype=float)
        else:
            relative_verts = np.array([[-width/2., -height/2., 0.0],
                                       [ width/2., -height/2., 0.0],
                                       [ width/2.,  height/2., 0.0],
                                       [-width/2.,  height/2., 0.0]])
            direction_rot_axis = np.cross([0, 0, 1], self.direction)
            axis_norm = np.linalg.norm(direction_rot_axis)
            if axis_norm > 1e-12:
                angle = np.asin(np.clip(axis_norm, -1.0, 1.0))
                if self.direction[2] < 0:
                    angle = np.pi - angle
                rot_verts = rodrigues_rotate(relative_verts, direction_rot_axis, angle)
            elif self.direction[2] < 0:
                rot_verts = rodrigues_rotate(relative_verts, np.array([1.0, 0.0, 0.0]), np.pi)
            else:
                rot_verts = relative_verts.copy()
            self.verts = self.center + rot_verts

    def render(self, fig, **kwargs):
        """
        Renders the Rectangle as a 3D surface in the given matplotlib figure or axes.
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

        verts = self.verts
        X = np.array([[verts[0, 0], verts[1, 0]], [verts[3, 0], verts[2, 0]]])
        Y = np.array([[verts[0, 1], verts[1, 1]], [verts[3, 1], verts[2, 1]]])
        Z = np.array([[verts[0, 2], verts[1, 2]], [verts[3, 2], verts[2, 2]]])
        ax.plot_surface(X, Y, Z, **kwargs)
        return ax

    plot = render


class Box:
    def __init__(self, origin, width, length, height, direction):
        self.origin = np.asarray(origin, dtype=float)
        self.direction = np.asarray(direction, dtype=float)
        d_norm = np.linalg.norm(self.direction)
        self.direction = self.direction / d_norm if d_norm > 0 else np.array([0.0, 0.0, 1.0])
        self.width = width
        self.length = length
        self.height = height
        self.faces = {}
        # face_dir: normal unit vector pointing out in Box coordinate frame
        # dims: face width, face height
        # center_offset: center of face in Box coordinate frame (note: origin is in center of bottom face)
        direction_rot_axis = np.cross([0, 0, 1], self.direction)
        axis_norm = np.linalg.norm(direction_rot_axis)
        if axis_norm > 1e-12:
            angle = np.asin(np.clip(axis_norm, -1.0, 1.0))
            if self.direction[2] < 0:
                angle = np.pi - angle
            rot_axis = direction_rot_axis
        elif self.direction[2] < 0:
            rot_axis = np.array([1.0, 0.0, 0.0])
            angle = np.pi
        else:
            rot_axis = np.array([0.0, 0.0, 1.0])
            angle = 0.0

        for face_dir, dims, center_offset, local_verts in (
            ((0, 0, -1), (width, length), (0, 0, 0),
             np.array([[-width/2., length/2., 0.0], [width/2., length/2., 0.0], [width/2., -length/2., 0.0], [-width/2., -length/2., 0.0]])),
            ((0, 0, 1), (width, length), (0, 0, height),
             np.array([[-width/2., -length/2., height], [width/2., -length/2., height], [width/2., length/2., height], [-width/2., length/2., height]])),
            ((0, -1, 0), (width, height), (0, -length/2., height/2.),
             np.array([[-width/2., -length/2., 0.0], [width/2., -length/2., 0.0], [width/2., -length/2., height], [-width/2., -length/2., height]])),
            ((0, 1, 0), (width, height), (0., length/2., height/2.),
             np.array([[width/2., length/2., 0.0], [-width/2., length/2., 0.0], [-width/2., length/2., height], [width/2., length/2., height]])),
            ((-1, 0, 0), (length, height), (-width/2., 0., height/2.),
             np.array([[-width/2., length/2., 0.0], [-width/2., -length/2., 0.0], [-width/2., -length/2., height], [-width/2., length/2., height]])),
            ((1, 0, 0), (length, height), (width/2., 0., height/2.),
             np.array([[width/2., -length/2., 0.0], [width/2., length/2., 0.0], [width/2., length/2., height], [width/2., -length/2., height]]))
        ):
            center_offset = rodrigues_rotate(center_offset, rot_axis, angle)
            rotated_dir = rodrigues_rotate(face_dir, rot_axis, angle)
            rotated_verts = rodrigues_rotate(local_verts, rot_axis, angle) + self.origin
            self.faces[face_dir] = Rectangle(self.origin + center_offset, *dims, rotated_dir, verts=rotated_verts)

    def render(self, fig, **kwargs):
        """
        Renders all faces of the Box as 3D surfaces in the given matplotlib figure or axes.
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

        for face in self.faces.values():
            face.render(ax, **kwargs)
        return ax

    plot = render
