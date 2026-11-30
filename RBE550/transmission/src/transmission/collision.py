import math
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
        n_norm_sq = float(np.dot(n, n))
        if n_norm_sq < 1e-18 * (c1.height * c2.height) ** 2:
            # c1 and c2 are parallel: check radial separation and axial interval overlap
            diff = c2.origin - c1.origin
            proj = float(np.dot(diff, c1.direction))
            d_perp_sq = float(np.dot(diff, diff)) - proj * proj
            if d_perp_sq > (c1.radius + c2.radius) ** 2 + 1e-9:
                return False
            proj_end = proj + c2.height * float(np.dot(c2.direction, c1.direction))
            c2_min, c2_max = (proj, proj_end) if proj <= proj_end else (proj_end, proj)
            return max(0.0, c2_min) <= min(c1.height, c2_max) + 1e-9
        t1 = np.dot(np.cross((c2.origin - c1.origin), w), n)/n_norm_sq # distance parameter along s for where n meets
        t2 = np.dot(np.cross((c2.origin - c1.origin), s), n)/n_norm_sq # distance parameter along w for where n meets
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
        dot_d = float(np.dot(c1.direction, c2.direction))
        if abs(dot_d) > 1e-9:
            lam = float(np.dot(tp2 - c1.origin, c2.direction) / dot_d)
            if 0.0 <= lam <= c1.height and np.linalg.norm(c1.origin + lam * c1.direction - tp2) <= c2.radius:
                return True
        t3 = np.dot(p1 - c1.origin, c1.direction) / c1.height # distance param along s from c1.origin to p1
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
    # Scalar 3D math and precomputed orthonormal end-cap basis
    d1x, d1y, d1z = float(c1.direction[0]), float(c1.direction[1]), float(c1.direction[2])
    d2x, d2y, d2z = float(c2.direction[0]), float(c2.direction[1]), float(c2.direction[2])
    o1x, o1y, o1z = float(c1.origin[0]), float(c1.origin[1]), float(c1.origin[2])
    tp2x, tp2y, tp2z = float(tp2[0]), float(tp2[1]), float(tp2[2])

    nx = d1y * d2z - d1z * d2y
    ny = d1z * d2x - d1x * d2z
    nz = d1x * d2y - d1y * d2x
    n_len = math.sqrt(nx * nx + ny * ny + nz * nz)
    if n_len < 1e-12:
        return tp2, c1.origin, 0.0

    scale = c2.radius / n_len
    ux, uy, uz = nx * scale, ny * scale, nz * scale
    vx = d2y * uz - d2z * uy
    vy = d2z * ux - d2x * uz
    vz = d2x * uy - d2y * ux

    theta = 0.0
    inc = math.pi / 2.0
    p1_prime = c1.origin
    t3_prime = 0.0
    result = (tp2 + np.array([ux, uy, uz]), p1_prime, t3_prime)

    while inc > 0.01:
        d_min = math.inf
        counter = 0
        while True:
            cos_t = math.cos(theta)
            sin_t = math.sin(theta)
            tp2_px = tp2x + cos_t * ux + sin_t * vx
            tp2_py = tp2y + cos_t * uy + sin_t * vy
            tp2_pz = tp2z + cos_t * uz + sin_t * vz

            # Closest point on c1 axis line to tp2_prime
            proj = (tp2_px - o1x) * d1x + (tp2_py - o1y) * d1y + (tp2_pz - o1z) * d1z
            p1_px = o1x + proj * d1x
            p1_py = o1y + proj * d1y
            p1_pz = o1z + proj * d1z

            dx = p1_px - tp2_px
            dy = p1_py - tp2_py
            dz = p1_pz - tp2_pz
            d = math.sqrt(dx * dx + dy * dy + dz * dz)

            if d < d_min:
                d_min = d
                t3_prime = proj / c1.height
                result = (np.array([tp2_px, tp2_py, tp2_pz]), np.array([p1_px, p1_py, p1_pz]), t3_prime)
                if 0.0 <= t3_prime <= 1.0 and d < c1.radius:
                    # collision guaranteed, stop searching
                    return result
                theta += inc
                counter += 1
            else:
                break
        if counter == 0:
            theta -= inc
        else:
            theta -= 2.0 * inc
        inc *= 0.5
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

def _dot3(a, b) -> float:
    return a[0]*b[0] + a[1]*b[1] + a[2]*b[2]

def _cross3(a, b) -> tuple[float, float, float]:
    return (a[1]*b[2] - a[2]*b[1],
            a[2]*b[0] - a[0]*b[2],
            a[0]*b[1] - a[1]*b[0])

def _sub3(a, b) -> tuple[float, float, float]:
    return (a[0] - b[0], a[1] - b[1], a[2] - b[2])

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

def _segment_intersects_cylinder(a, b, orig, d, h, r_sq) -> bool:
    """
    Checks if the 3D line segment [a, b] intersects a finite cylinder (orig, d, h, r).
    """
    e = _sub3(b, a)
    ao = _sub3(a, orig)
    h0 = _dot3(ao, d)
    hd = _dot3(e, d)
    if abs(hd) < 1e-12:
        if h0 < -1e-9 or h0 > h + 1e-9:
            return False
        sa, sb = 0.0, 1.0
    else:
        s0, s1 = -h0 / hd, (h - h0) / hd
        if s0 > s1:
            s0, s1 = s1, s0
        sa = 0.0 if s0 < 0.0 else s0
        sb = 1.0 if s1 > 1.0 else s1
        if sa > sb + 1e-9:
            return False

    w0 = (ao[0] - h0 * d[0], ao[1] - h0 * d[1], ao[2] - h0 * d[2])
    wd = (e[0] - hd * d[0], e[1] - hd * d[1], e[2] - hd * d[2])
    qa = _dot3(wd, wd)
    qb = 2.0 * _dot3(w0, wd)
    qc = _dot3(w0, w0) - r_sq
    if qa < 1e-18:
        return qc <= 1e-9
    disc = qb * qb - 4.0 * qa * qc
    if disc < -1e-12:
        return False
    sq = math.sqrt(max(0.0, disc))
    inv2a = 0.5 / qa
    return max(sa, (-qb - sq) * inv2a) <= min(sb, (-qb + sq) * inv2a) + 1e-9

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
        v0 = (float(vertices[0][0]), float(vertices[0][1]), float(vertices[0][2]))
        v1 = (float(vertices[1][0]), float(vertices[1][1]), float(vertices[1][2]))
        v2 = (float(vertices[2][0]), float(vertices[2][1]), float(vertices[2][2]))
        w1 = _sub3(v1, v0)
        w2 = _sub3(v2, v0)

        # Plane normal from any two non-collinear vectors in the rectangle
        n_raw = _cross3(w1, w2)
        n_len = math.sqrt(_dot3(n_raw, n_raw))
        pn = (n_raw[0] / n_len, n_raw[1] / n_len, n_raw[2] / n_len)

        d = (float(cylinder.direction[0]), float(cylinder.direction[1]), float(cylinder.direction[2]))
        d_sq = _dot3(d, d)
        if abs(d_sq - 1.0) > 1e-12:
            inv_d = 1.0 / math.sqrt(d_sq)
            d = (d[0] * inv_d, d[1] * inv_d, d[2] * inv_d)

        orig = (float(cylinder.origin[0]), float(cylinder.origin[1]), float(cylinder.origin[2]))
        h = float(cylinder.height)
        r = float(cylinder.radius)

        # Signed distances of cylinder axis endpoints to infinite plane
        dot_d = _dot3(d, pn)
        d_bot = _dot3(_sub3(orig, v0), pn)
        d_top = d_bot + h * dot_d
        sin_sq = max(0.0, 1.0 - dot_d * dot_d)
        r_proj = r * math.sqrt(sin_sq)

        # Early termination 1: cylinder lies completely on one side of the infinite plane
        misses_plane = ((d_bot > r_proj + 1e-9 and d_top > r_proj + 1e-9) or
                        (d_bot < -r_proj - 1e-9 and d_top < -r_proj - 1e-9))

        if fig is None and misses_plane:
            return False

        # Identify adjacent orthogonal edges u and v of the rectangle (deferred until needed)
        v3 = (float(vertices[3][0]), float(vertices[3][1]), float(vertices[3][2]))
        w3 = _sub3(v3, v0)
        d13 = abs(_dot3(w1, w3))
        d12 = abs(_dot3(w1, w2))
        d23 = abs(_dot3(w2, w3))
        if d13 <= d12 and d13 <= d23:
            u, v = w1, w3
        elif d12 <= d23:
            u, v = w1, w2
        else:
            u, v = w2, w3
        u_norm_sq = _dot3(u, u)
        v_norm_sq = _dot3(v, v)
        tol = 1e-7

        if fig is not None:
            ax = cylinder.render(fig, alpha=0.6, color='cyan')
            rect_loop = np.array([
                v0,
                (v0[0] + u[0], v0[1] + u[1], v0[2] + u[2]),
                (v0[0] + u[0] + v[0], v0[1] + u[1] + v[1], v0[2] + u[2] + v[2]),
                (v0[0] + v[0], v0[1] + v[1], v0[2] + v[2]),
                v0
            ])
            ax.plot(rect_loop[:, 0], rect_loop[:, 1], rect_loop[:, 2], color='blue', linewidth=2, label='Bounded Plane')
            try:
                poly = Poly3DCollection([rect_loop[:4]], alpha=0.25, facecolor='gold', edgecolor='blue')
                ax.add_collection3d(poly)
            except Exception:
                pass
            if misses_plane:
                ax.set_title("Cylinder misses infinite plane: No Collision")
                return False

        # Case 1: Cylinder axis is parallel to the plane
        if abs(dot_d) < 1e-9:
            w_half = math.sqrt(max(0.0, r * r - d_bot * d_bot))
            e_perp = _cross3(d, pn)
            c_cyl = (orig[0] - d_bot * pn[0] + 0.5 * h * d[0],
                     orig[1] - d_bot * pn[1] + 0.5 * h * d[1],
                     orig[2] - d_bot * pn[2] + 0.5 * h * d[2])
            dc = _sub3(c_cyl, v0)
            ac = _dot3(dc, u) / u_norm_sq
            bc = _dot3(dc, v) / v_norm_sq
            du, dv = _dot3(d, u), _dot3(d, v)
            eu, ev = _dot3(e_perp, u), _dot3(e_perp, v)
            ha = (0.5 * h * abs(du) + w_half * abs(eu)) / u_norm_sq
            hb = (0.5 * h * abs(dv) + w_half * abs(ev)) / v_norm_sq
            result = True
            if ac + ha < -tol or ac - ha > 1.0 + tol or bc + hb < -tol or bc - hb > 1.0 + tol:
                result = False
            else:
                rc = (v0[0] + 0.5 * (u[0] + v[0]) - c_cyl[0],
                      v0[1] + 0.5 * (u[1] + v[1]) - c_cyl[1],
                      v0[2] + 0.5 * (u[2] + v[2]) - c_cyl[2])
                if abs(_dot3(rc, d)) > 0.5 * h + 0.5 * (abs(du) + abs(dv)) + tol:
                    result = False
                elif abs(_dot3(rc, e_perp)) > w_half + 0.5 * (abs(eu) + abs(ev)) + tol:
                    result = False
            if ax is not None:
                ax.set_title(f"Axis Parallel: {'Collision' if result else 'No Collision'}")
            return result

        # Axis intersection point with the infinite plane
        lam = -d_bot / dot_d
        tp = (orig[0] + lam * d[0], orig[1] + lam * d[1], orig[2] + lam * d[2])
        if ax is not None:
            ax.scatter([tp[0]], [tp[1]], [tp[2]], color='purple', s=50, label='Test point')

        dtp = _sub3(tp, v0)
        alpha_tp = _dot3(dtp, u) / u_norm_sq
        beta_tp = _dot3(dtp, v) / v_norm_sq

        # Case 2: Cylinder axis is perpendicular to the plane (disk intersection)
        if sin_sq < 1e-18:
            ac = min(max(alpha_tp, 0.0), 1.0)
            bc = min(max(beta_tp, 0.0), 1.0)
            closest = (v0[0] + ac * u[0] + bc * v[0],
                       v0[1] + ac * u[1] + bc * v[1],
                       v0[2] + ac * u[2] + bc * v[2])
            diff = _sub3(closest, tp)
            result = _dot3(diff, diff) <= r * r + 1e-9
            if ax is not None:
                ax.set_title(f"Planes Parallel: {'Collision' if result else 'No Collision'}")
            return result

        # Case 3: Oblique axis
        # Quick accept: axis pierces inside the rectangle within cylinder height
        if fig is None and 0.0 <= lam <= h and (-tol <= alpha_tp <= 1.0 + tol) and (-tol <= beta_tp <= 1.0 + tol):
            return True

        # Early termination 2: rectangle is farther from tp than the ellipse's major semi-axis (r / |dot_d|)
        ac = min(max(alpha_tp, 0.0), 1.0)
        bc = min(max(beta_tp, 0.0), 1.0)
        closest = (v0[0] + ac * u[0] + bc * v[0],
                   v0[1] + ac * u[1] + bc * v[1],
                   v0[2] + ac * u[2] + bc * v[2])
        diff_c = _sub3(closest, tp)
        r_max = r / abs(dot_d)
        if _dot3(diff_c, diff_c) > r_max * r_max + 1e-7:
            if ax is not None:
                ax.set_title("Outside Bounding Ellipse: No Collision")
            return False

        # Intersection line of cylinder slice/end-cap plane and bounded plane: direction m = d x pn
        m = _cross3(d, pn)
        inv_m = 1.0 / math.sqrt(sin_sq)
        m_unit = (m[0] * inv_m, m[1] * inv_m, m[2] * inv_m)

        if 0.0 <= lam <= h:
            # Slice at tp lies on both planes, so xyz0 = tp and roots are +/- r along m_unit
            x0 = tp
            half_len = r
        else:
            # Slice at the closer end cap; closest point on intersection line to end-cap center
            c_end = orig if lam < 0.0 else (orig[0] + h * d[0], orig[1] + h * d[1], orig[2] + h * d[2])
            d_end = d_bot if lam < 0.0 else d_top
            gamma = -d_end / sin_sq
            x0 = (c_end[0] + gamma * (pn[0] - dot_d * d[0]),
                  c_end[1] + gamma * (pn[1] - dot_d * d[1]),
                  c_end[2] + gamma * (pn[2] - dot_d * d[2]))
            half_len = math.sqrt(max(0.0, r * r - (d_end * d_end) / sin_sq))

        p1 = (x0[0] - half_len * m_unit[0], x0[1] - half_len * m_unit[1], x0[2] - half_len * m_unit[2])
        p2 = (x0[0] + half_len * m_unit[0], x0[1] + half_len * m_unit[1], x0[2] + half_len * m_unit[2])

        dp1, dp2 = _sub3(p1, v0), _sub3(p2, v0)
        a1, b1 = _dot3(dp1, u) / u_norm_sq, _dot3(dp1, v) / v_norm_sq
        a2, b2 = _dot3(dp2, u) / u_norm_sq, _dot3(dp2, v) / v_norm_sq

        in1 = (-tol <= a1 <= 1.0 + tol) and (-tol <= b1 <= 1.0 + tol)
        in2 = (-tol <= a2 <= 1.0 + tol) and (-tol <= b2 <= 1.0 + tol)
        collides = (0.0 <= lam <= h and (-tol <= alpha_tp <= 1.0 + tol) and (-tol <= beta_tp <= 1.0 + tol)) or \
                   in1 or in2 or _segment_intersects_unit_square(a1, b1, a2, b2)

        if not collides:
            r_sq = r * r
            p10 = (v0[0] + u[0], v0[1] + u[1], v0[2] + u[2])
            p11 = (p10[0] + v[0], p10[1] + v[1], p10[2] + v[2])
            p01 = (v0[0] + v[0], v0[1] + v[1], v0[2] + v[2])
            collides = (_segment_intersects_cylinder(v0, p10, orig, d, h, r_sq) or
                        _segment_intersects_cylinder(p10, p11, orig, d, h, r_sq) or
                        _segment_intersects_cylinder(p11, p01, orig, d, h, r_sq) or
                        _segment_intersects_cylinder(p01, v0, orig, d, h, r_sq))

        if ax is not None:
            m_arr = np.array(m_unit)
            line_pts = np.array(x0) + np.outer(np.linspace(-r * 1.5, r * 1.5, 20), m_arr)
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
