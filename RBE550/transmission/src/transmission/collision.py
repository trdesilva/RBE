import numpy as np
import matplotlib.pyplot as plt
import mpl_toolkits.mplot3d as plt3
from mpl_toolkits.mplot3d.art3d import Poly3DCollection
from transmission.geometry import Cylinder

def check_cylinders(c1: Cylinder, c2: Cylinder, fig: plt.Figure|None = None):
    """
    Implementation of method from "COLLISION DETECTION OF CYLINDRICAL RIGID BODIES USING LINE GEOMETRY" by John S.
    Ketchel and Pierre M. Larochelle. DOI: 10.1109/ROBOT.2006.1641925
    (No-paywall early draft, but it's missing the _tp2_search section:
    http://larochelle.sdsmt.edu/publications/2005-2009/Collision%20Detection%20of%20Cylindrical%20Rigid%20Bodies%20Using%20Line%20Geometry.pdf )
    :param c1:
    :param c2:
    :return: True if c1 collides with c2, False otherwise
    """
    ax = None
    try:
        if fig is not None:
            ax = c1.render(fig, alpha=0.8)
            c2.render(ax, alpha=0.8)
        s = c1.height*c1.direction # axis of c1
        w = c2.height*c2.direction # axis of c2
        n = np.cross(s, w) # common normal of c1 and c2
        if np.linalg.norm(n) == 0:
            # c1 and c2 are parallel
            return np.linalg.norm(c2.origin - c1.origin) <= c1.radius + c2.radius
        t1 = np.dot(np.cross((c2.origin - c1.origin), w), n)/np.dot(n, n) # distance parameter along s for where n meets
        t2 = np.dot(np.cross((c2.origin - c1.origin), s), n)/np.dot(n, n) # distance parameter along w for where n meets
        p = c1.origin + t1*s # point where n meets s
        q = c2.origin + t2*w # point where n meets w
        if np.linalg.norm(p - q) > c1.radius + c2.radius:
            # the axes never get close enough to collide regardless of cylinder length
            return False

        if ax is not None:
            _plot_vectors(np.column_stack((t1*s, t2*w, n)), np.column_stack((c1.origin, c2.origin, p)), ax)
        if 0 <= t1 <= 1 and 0 <= t2 <= 1:
            # common normal intersects both cylinders
            return np.linalg.norm(p - q) <= c1.radius + c2.radius
        elif 0 <= t1 <= 1 or 0 <= t2 <= 1:
            # common normal intersects one cylinder
            return _on_test(c1, s, c2, w, t2) if 0 <= t1 <= 1 else _on_test(c2, w, c1, s, t1)
        else:
            # common normal intersects neither cylinder
            return _off_test(c1, s, c2, w)
    finally:
        if ax is not None:
            ax.set_aspect('equal')

def _on_test(c1, s, c2, w, t2):
    tp2 = c2.origin if t2 <= 0.5 else c2.origin + w # closest point on c2's axis to the common normal
    p1 = c1.origin - np.dot(c1.origin - tp2, c1.direction)*c1.direction # closest point on c1's axis to tp2
    if np.linalg.norm(tp2 - p1) <= c1.radius + c2.radius:
        t3 = np.dot(p1 - c1.origin, c1.direction) # distance param along s from c1.origin to p1
        if t3 < 0 or 1 < t3:
            tp1 = c1.origin if t3 <= 0 else c1.origin + s # closest point on c1's axis to tp2
            if np.linalg.norm(tp1 - p1) > c2.radius:
                return False

        tp2_prime, p1_prime, t3_prime = _tp2_search(c1, c2, tp2)
        if 0 <= t3_prime <= 1:
            # tp2 is between the top and bottom of c1
            return np.linalg.norm(tp2_prime - p1_prime) <= c1.radius
        if 0 <= t3 <= 1:
            tp1 = c1.origin if t3_prime <= 0.5 else c1.origin + s
            return _end_test(c1, s, tp1, c2, w, tp2_prime)
        return False
    else:
        # normal distance is greater than sum of radii, so no collision possible
        return False

def _tp2_search(c1, c2, tp2):
    theta = 0
    inc = np.pi/2
    p1_prime = c1.origin
    t3_prime = 0
    # use Rodrigues' rotation formula to test different points around the edge of c2
    n = np.cross(c1.direction, c2.direction)
    tp2_delta = c2.radius*n/np.linalg.norm(n) # center to edge of c2 face along common normal with c1
    delta_ax_cross = np.cross(c2.direction, tp2_delta)
    result = (tp2 + tp2_delta, p1_prime, t3_prime)
    while inc > 0.01:
        d_min = np.inf
        counter = 0
        while True:
            tp2_prime = tp2 + (c2.direction * np.dot(c2.direction, tp2_delta) + # rotate tp2_delta by theta
                               np.cross(np.cos(theta) * delta_ax_cross, c2.direction) +
                               np.sin(theta) * delta_ax_cross)
            p1_prime = c1.origin - (np.dot((c1.origin - tp2_prime), c1.direction) * c1.direction)
            d = np.linalg.norm(p1_prime - tp2_prime)
            if d < d_min:
                d_min = d
                t3_prime = np.dot(p1_prime - c1.origin, c1.direction)
                result = (tp2_prime, p1_prime, t3_prime)
                if 0 <= t3_prime <= 1 and d < c1.radius:
                    # collision guaranteed, stop searching
                    return result
                theta += inc
                counter += 1
            else:
                break
        if counter == 0:
            theta -= inc
        else:
            theta -= 2*inc
        inc /= 2
    return result

def _end_test(c1, s, tp1, c2, w, tp2):
    # check if intersection of planes parallel to cylinder ends which pass through test points is inside the end faces
    m = np.cross(s, w) # direction of intersection
    xyz0, m = _plane_intersection(s, tp1, w, tp2, m=m)
    t4_roots, _ = _line_cylinder_roots(m, xyz0, tp1, c1.radius)
    if t4_roots is None:
        # intersection line doesn't pass through the end face of c1
        return False
    t5_roots, _ = _line_cylinder_roots(m, xyz0, tp2, c2.radius)
    if t5_roots is None:
        # intersection line doesn't pass through the end face of c2
        return False
    # check if the parts of the intersection line that are inside each face overlap
    return max(t4_roots[0], t5_roots[0]) <= min(t4_roots[1], t5_roots[1])

def _off_test(c1, s, c2, w, is_retry = False):
    # do _on_tests with axis endpoints (TODO: this seems like it could be folded into _on_test, but it's in the paper)
    tp2 = c2.origin
    p1 = c1.origin - np.dot(c1.origin - tp2, c1.direction)*c1.direction
    if np.linalg.norm(tp2 - p1) <= c1.radius + c2.radius:
        # this end is close enough to warrant more detailed checking
        collides = _on_test(c1, s, c2, w, 0)
        if collides:
            return True
    tp2 = c2.origin + w
    p1 = c1.origin - np.dot(c1.origin - tp2, c1.direction)*c1.direction
    if np.linalg.norm(tp2 - p1) <= c1.radius + c2.radius:
        collides = _on_test(c1, s, c2, w, 1)
        if collides:
            return True

    if not is_retry:
        # switch the cylinders
        return _off_test(c2, w, c1, s, True)
    return False

def _plot_vectors(vectors: np.typing.NDArray, origins:np.typing.NDArray, ax: plt3.Axes3D):
    ax.quiver(*origins.reshape((3, -1)), *vectors.reshape((3, -1)))

def _cylinder_axis_plane_intersection(origin, direction, plane_pt, plane_normal, dot_d: float | None = None):
    """
    Finds the intersection point of a cylinder's axis line with a plane.

    :param origin: Origin of the cylinder axis line
    :param direction: Unit direction vector of the cylinder axis
    :param plane_pt: A point on the plane
    :param plane_normal: Unit normal vector of the plane
    :param dot_d: Optional precomputed dot product np.dot(direction, plane_normal)
    :return: Tuple of (test_point, lam, dot_d) where lam is parameter along direction,
             or (None, None, dot_d) if the axis is parallel to the plane.
    """
    if dot_d is None:
        dot_d = float(np.dot(direction, plane_normal))
    if abs(dot_d) < 1e-9:
        return None, None, dot_d
    lam = float(np.dot(plane_pt - origin, plane_normal) / dot_d)
    tp = origin + lam * direction
    return tp, lam, dot_d

def _plane_intersection(n1, p1, n2, p2, m: np.typing.NDArray | None = None):
    """
    Finds the line of intersection between two planes.
    Plane 1: passes through p1 with normal n1.
    Plane 2: passes through p2 with normal n2.

    :param n1: Normal vector of first plane
    :param p1: Point on first plane
    :param n2: Normal vector of second plane
    :param p2: Point on second plane
    :param m: Optional precomputed cross product np.cross(n1, n2)
    :return: Tuple of (xyz0, m) where xyz0 is a point on the line and m is the line direction vector,
             or (None, m) if the planes are parallel.
    """
    if m is None:
        m = np.cross(n1, n2)
    m_norm_sq = np.dot(m, m)
    if m_norm_sq < 1e-18:
        return None, m
    A_mat = np.vstack((n1, n2, m))
    rhs = np.array((np.dot(n1, p1), np.dot(n2, p2), 0.0))
    xyz0 = np.linalg.solve(A_mat, rhs)
    return xyz0, m

def _line_cylinder_roots(m, xyz0, center, radius, m_dot_m: float | None = None):
    """
    Solves for the roots of the parametric quadratic distance function between a line
    L(tau) = xyz0 + tau * m and a center point, with distance equal to radius:
    ||xyz0 + tau * m - center||^2 - radius^2 = 0.

    :param m: Line direction vector
    :param xyz0: Point on the line
    :param center: Center of the circular slice / cylinder axis point
    :param radius: Radius of the cylinder
    :param m_dot_m: Optional precomputed np.dot(m, m)
    :return: Tuple of (roots, disc) where roots is a sorted 1D numpy array [tau1, tau2] of real roots
             (or None if roots are imaginary), and disc is the discriminant (float).
    """
    diff = xyz0 - center
    quad_A = float(np.dot(m, m)) if m_dot_m is None else float(m_dot_m)
    quad_B = 2.0 * float(np.dot(m, diff))
    quad_C = float(np.dot(diff, diff)) - float(radius) ** 2
    disc = quad_B ** 2 - 4.0 * quad_A * quad_C
    if disc < 0.0:
        return None, disc
    sqrt_disc = np.sqrt(disc)
    roots = np.array([(-quad_B - sqrt_disc) / (2.0 * quad_A), (-quad_B + sqrt_disc) / (2.0 * quad_A)])
    return roots, disc

def _is_point_in_rectangle(pt, vertices_or_v0, u=None, v=None, u_norm_sq=None, v_norm_sq=None, tol=1e-7):
    """
    Checks if a 3D point pt on the rectangle plane is within the bounding rectangle.
    Can accept precomputed rectangle geometry (V0, u, v, u_norm_sq, v_norm_sq) or raw vertices.
    """
    if u is None:
        vertices = np.asarray(vertices_or_v0, dtype=float)
        V0 = vertices[0]
        w1 = vertices[1] - V0
        w2 = vertices[2] - V0
        w3 = vertices[3] - V0
        pairs = [(abs(np.dot(w1, w2)), w1, w2),
                 (abs(np.dot(w1, w3)), w1, w3),
                 (abs(np.dot(w2, w3)), w2, w3)]
        pairs.sort(key=lambda x: x[0])
        _, u, v = pairs[0]
        u_norm_sq = np.dot(u, u)
        v_norm_sq = np.dot(v, v)
    else:
        V0 = vertices_or_v0
        if u_norm_sq is None:
            u_norm_sq = np.dot(u, u)
        if v_norm_sq is None:
            v_norm_sq = np.dot(v, v)

    diff = pt - V0
    alpha = np.dot(diff, u) / u_norm_sq
    beta = np.dot(diff, v) / v_norm_sq
    return (-tol <= alpha <= 1.0 + tol) and (-tol <= beta <= 1.0 + tol)

def _segment_intersects_unit_square(x1, y1, x2, y2):
    """
    Liang-Barsky 2D line segment clipping against the unit square [0, 1] x [0, 1].
    """
    dx = x2 - x1
    dy = y2 - y1
    p = [-dx, dx, -dy, dy]
    q = [x1, 1.0 - x1, y1, 1.0 - y1]
    u1, u2 = 0.0, 1.0
    for pi, qi in zip(p, q):
        if pi == 0:
            if qi < 0:
                return False
        else:
            t = qi / pi
            if pi < 0:
                if t > u2:
                    return False
                if t > u1:
                    u1 = t
            else:
                if t < u1:
                    return False
                if t < u2:
                    u2 = t
    return u1 <= u2

def check_hole(c_obj: Cylinder, c_hole: Cylinder, fig: plt.Figure|None = None) -> bool:
    """
    Analytically determines whether a solid cylindrical object passes through a
    cylindrical hole without colliding with the radial boundary (the circular rims or walls) of the hole.

    :param c_obj: Cylinder representing the solid cylindrical object
    :param c_hole: Cylinder representing the cylindrical hole in another object
    :param fig: Optional matplotlib Figure to render visualization
    :return: True if the object does not collide with the edge of the hole, False otherwise
    """
    ax = None
    try:
        if fig is not None:
            ax = c_hole.render(fig, alpha=0.25, color='gray')
            c_obj.render(ax, alpha=0.7, color='cyan')

        d_obj = c_obj.direction / np.linalg.norm(c_obj.direction)
        d_hole = c_hole.direction / np.linalg.norm(c_hole.direction)
        s = c_obj.height * d_obj
        w = c_hole.height * d_hole
        m = np.cross(s, w)

        # Case 1: Parallel axes
        if np.linalg.norm(m) == 0:
            diff = c_obj.origin - c_hole.origin
            d_perp = np.linalg.norm(diff - np.dot(diff, d_hole) * d_hole)
            # For the object to pass cleanly through, it must fit inside the hole's radius
            result = (d_perp + c_obj.radius) <= c_hole.radius
            if ax is not None:
                ax.set_title(f"Parallel: {'Passes through (No Collision)' if result else 'Collision with hole edge'}")
            return result

        # Case 2: Object axis perpendicular to hole axis (parallel to hole end planes)
        dot_d = np.dot(d_obj, d_hole)
        if abs(dot_d) < 1e-9:
            if ax is not None:
                ax.set_title("Perpendicular axis: Collision")
            return False

        # Two planes of interest: bottom and top planes of the hole cylinder
        O_h_bot = c_hole.origin
        O_h_top = c_hole.origin + w

        # Parametric intersection of object axis line with hole top/bottom planes
        I_bot, lam_bot, _ = _cylinder_axis_plane_intersection(c_obj.origin, d_obj, O_h_bot, d_hole, dot_d=dot_d)
        I_top, lam_top, _ = _cylinder_axis_plane_intersection(c_obj.origin, d_obj, O_h_top, d_hole, dot_d=dot_d)

        # Vectors from plane origins to object axis intersection points
        v_bot = I_bot - O_h_bot
        v_top = I_top - O_h_top

        norm_v_bot = np.linalg.norm(v_bot)
        norm_v_top = np.linalg.norm(v_top)

        # Fallback orthogonal unit vector for concentric case (axis through hole center)
        ref = np.array([1.0, 0.0, 0.0]) if abs(d_hole[0]) < 0.9 else np.array([0.0, 1.0, 0.0])
        u_ref = np.cross(d_hole, ref)
        u_ref /= np.linalg.norm(u_ref)

        tp_bot = O_h_bot + (c_hole.radius * v_bot / norm_v_bot if norm_v_bot > 1e-9 else c_hole.radius * u_ref)
        tp_top = O_h_top + (c_hole.radius * v_top / norm_v_top if norm_v_top > 1e-9 else c_hole.radius * u_ref)

        test_points = [
            ('bottom', tp_bot, O_h_bot),
            ('top', tp_top, O_h_top)
        ]

        collides = False
        for name, tp, O_hp in test_points:
            # Parametric t parameter for object slice plane passing through tp
            t = np.dot(tp - c_obj.origin, d_obj) / c_obj.height

            if 0.0 <= t <= 1.0:
                O_slice = c_obj.origin + t * s

                # Intersection line of hole plane (normal w, through O_hp)
                # and object slice plane (normal s, through tp)
                xyz0, _ = _plane_intersection(s, tp, w, O_hp, m=m)

                # Distance function from line L(tau) = xyz0 + tau*m to O_slice
                # Subtract object radius squared: ||xyz0 + tau*m - O_slice||^2 - r_obj^2 = 0
                roots, disc = _line_cylinder_roots(m, xyz0, O_slice, c_obj.radius)

                if ax is not None:
                    # Plot test point on the edge
                    ax.scatter([tp[0]], [tp[1]], [tp[2]], color='red' if disc >= 0 else 'lime', s=60, edgecolors='black')
                    # Plot the intersection line segment near the hole edge
                    m_norm = m / np.linalg.norm(m)
                    line_pts = tp + np.outer(np.linspace(-c_hole.radius, c_hole.radius, 10), m_norm)
                    ax.plot(line_pts[:, 0], line_pts[:, 1], line_pts[:, 2], color='orange', linestyle='--', linewidth=1.5)

                if disc >= 0.0:
                    collides = True
                    break
            else:
                if ax is not None:
                    # Test point slice plane does not intersect the finite object cylinder
                    ax.scatter([tp[0]], [tp[1]], [tp[2]], color='gray', s=30, alpha=0.5)

        result = not collides
        if ax is not None:
            status_text = 'Passes through (No Collision)' if result else 'Collision with hole edge'
            ax.set_title(status_text)
        return result
    finally:
        if ax is not None:
            ax.set_aspect('equal')

def check_bounded_plane(cylinder: Cylinder, vertices: np.typing.NDArray, fig: plt.Figure | None = None) -> bool:
    """
    Analytically determines whether a cylindrical solid collides with a bounded plane,
    defined by the 4 vertices of a rectangle on that plane.

    :param cylinder: Cylinder representing the solid cylinder
    :param vertices: Array-like of shape (4, 3) representing rectangle vertices
    :param fig: Optional matplotlib Figure to render visualization
    :return: True if the cylinder collides with the bounded plane, False otherwise
    """
    ax = None
    try:
        vertices = np.asarray(vertices, dtype=float)
        V0 = vertices[0]
        w1 = vertices[1] - V0
        w2 = vertices[2] - V0
        w3 = vertices[3] - V0

        # Identify adjacent edges u and v of the rectangle
        dots = [(abs(np.dot(w1, w2)), w1, w2),
                (abs(np.dot(w1, w3)), w1, w3),
                (abs(np.dot(w2, w3)), w2, w3)]
        dots.sort(key=lambda x: x[0])
        _, u, v = dots[0]
        u_norm_sq = float(np.dot(u, u))
        v_norm_sq = float(np.dot(v, v))

        plane_norm_vec = np.cross(u, v)
        plane_normal = plane_norm_vec / np.linalg.norm(plane_norm_vec)

        d_cyl = cylinder.direction / np.linalg.norm(cylinder.direction)
        s = cylinder.height * d_cyl

        if fig is not None:
            ax = cylinder.render(fig, alpha=0.6, color='cyan')
            rect_loop = np.array([V0, V0 + u, V0 + u + v, V0 + v, V0])
            ax.plot(rect_loop[:, 0], rect_loop[:, 1], rect_loop[:, 2], color='blue', linewidth=2, label='Bounded Plane')
            try:
                poly = Poly3DCollection([rect_loop[:4]], alpha=0.25, facecolor='gold', edgecolor='blue')
                ax.add_collection3d(poly)
            except Exception:
                pass

        # Step 1: Find test point at which cylinder's axis intersects the plane (or check parallel)
        tp, lam, dot_d = _cylinder_axis_plane_intersection(cylinder.origin, d_cyl, V0, plane_normal)

        if tp is None:
            # Cylinder axis is parallel to the plane
            diff = cylinder.origin - V0
            parallel_dist = abs(float(np.dot(diff, plane_normal)))
            result = parallel_dist <= cylinder.radius
            if ax is not None:
                ax.set_title(f"Axis Parallel: {'Collision' if result else 'No Collision'}")
            return result

        if ax is not None:
            ax.scatter([tp[0]], [tp[1]], [tp[2]], color='purple', s=50, label='Test point')

        # Step 2: If test point is outside the cylinder and > 1 radius from either end, terminate
        if lam < -cylinder.radius or lam > cylinder.height + cylinder.radius:
            if ax is not None:
                ax.set_title("Test Point Outside (>1r from ends): No Collision")
            return False

        # Step 3: Find slice plane at tp normal to cylinder axis, and intersection line with bounded plane
        m = np.cross(s, plane_normal)
        m_norm_sq = float(np.dot(m, m))
        t = lam / cylinder.height

        if m_norm_sq < 1e-18:
            # Two planes are parallel (cylinder axis is perpendicular to the bounded plane)
            # Check whether cylinder penetrates plane and intersects the rectangle
            if not (0.0 <= t <= 1.0):
                if ax is not None:
                    ax.set_title("Planes Parallel: No Collision")
                return False
            alpha = float(np.dot(tp - V0, u) / u_norm_sq)
            beta = float(np.dot(tp - V0, v) / v_norm_sq)
            alpha_c = np.clip(alpha, 0.0, 1.0)
            beta_c = np.clip(beta, 0.0, 1.0)
            closest_pt = V0 + alpha_c * u + beta_c * v
            dist_sq = float(np.dot(tp - closest_pt, tp - closest_pt))
            result = dist_sq <= (cylinder.radius ** 2) + 1e-9
            if ax is not None:
                ax.set_title(f"Planes Parallel: {'Collision' if result else 'No Collision'}")
            return result

        xyz0, m = _plane_intersection(s, tp, plane_normal, V0, m=m)

        # Step 4 & 5: Parametric equation for distance between line and test point; solve roots
        roots, disc = _line_cylinder_roots(m, xyz0, tp, cylinder.radius, m_dot_m=m_norm_sq)

        if roots is None:
            # Imaginary roots: bounded plane does not pass through the cylinder
            if ax is not None:
                ax.set_title("Imaginary Roots: No Collision")
            return False

        # Step 6: Roots are real; calculate point in space for each root and check if inside rectangle
        p1 = xyz0 + roots[0] * m
        p2 = xyz0 + roots[1] * m

        alpha1 = float(np.dot(p1 - V0, u) / u_norm_sq)
        beta1 = float(np.dot(p1 - V0, v) / v_norm_sq)
        alpha2 = float(np.dot(p2 - V0, u) / u_norm_sq)
        beta2 = float(np.dot(p2 - V0, v) / v_norm_sq)

        tol = 1e-7
        in1 = (-tol <= alpha1 <= 1.0 + tol) and (-tol <= beta1 <= 1.0 + tol)
        in2 = (-tol <= alpha2 <= 1.0 + tol) and (-tol <= beta2 <= 1.0 + tol)
        collides = in1 or in2 or _segment_intersects_unit_square(alpha1, beta1, alpha2, beta2)

        if ax is not None:
            m_unit = m / np.sqrt(m_norm_sq)
            line_pts = tp + np.outer(np.linspace(-cylinder.radius * 1.5, cylinder.radius * 1.5, 20), m_unit)
            ax.plot(line_pts[:, 0], line_pts[:, 1], line_pts[:, 2], color='orange', linestyle='--', linewidth=1.5, label='Intersection line')
            ax.scatter([p1[0], p2[0]], [p1[1], p2[1]], [p1[2], p2[2]],
                       color=['green' if in1 else 'red', 'green' if in2 else 'red'],
                       s=60, edgecolors='black', label='Root points')
            ax.set_title(f"Collision: {collides}")

        return collides
    finally:
        if ax is not None:
            ax.set_aspect('equal')

check_plane = check_bounded_plane
