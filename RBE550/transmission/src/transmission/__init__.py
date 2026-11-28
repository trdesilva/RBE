import matplotlib.pyplot as plt
import numpy as np

from geometry import Cylinder, Box
from collision import check_cylinders, check_hole, check_bounded_plane, check_plane
from parts import Shaft, CaseWall, stack_cylinder_args


def test_check_cylinders() -> None:
    print("--- Running check_cylinders tests ---")
    c1 = Cylinder((0, 0, 0), 1, 2, (0, 0, 1))
    c2 = Cylinder((2.01, 0, 0), 1, 2, (0, 0, 1))
    fig = plt.figure()
    print(f'c1 ({c1}) collides with c2 ({c2}): {check_cylinders(c1, c2, fig)}')

    c2.origin = np.array((1.99, 0, 0))
    fig = plt.figure()
    print(f'c1 ({c1}) collides with c2 ({c2}): {check_cylinders(c1, c2, fig)}')

    c2.origin = np.array((2.99, 0, 0))
    c2.direction = np.array((-1, 0, 0))
    fig = plt.figure()
    print(f'c1 ({c1}) collides with c2 ({c2}): {check_cylinders(c1, c2, fig)}')

    c2.origin = np.array((1.4, 1.4, 2))
    c2.direction = np.array((-1., 0., 1.))
    c2.direction /= np.linalg.norm(c2.direction)
    fig = plt.figure()
    print(f'c1 ({c1}) collides with c2 ({c2}): {check_cylinders(c1, c2, fig)}')

    c2.origin = np.array((.707, 0, 2.708))
    c2.direction = np.array((-1., 0., 1.))
    c2.direction /= np.linalg.norm(c2.direction)
    fig = plt.figure()
    print(f'c1 ({c1}) collides with c2 ({c2}): {check_cylinders(c1, c2, fig)}')


def test_check_hole(show_figures: bool = True) -> None:
    print("\n--- Running check_hole tests ---")
    c_hole = Cylinder((0, 0, 0), 1.0, 2.0, (0, 0, 1))

    cases = [
        ('1. Coaxial Clean Pass', Cylinder((0, 0, -2), 0.5, 6, (0, 0, 1)), True),
        ('2. Coaxial Oversized', Cylinder((0, 0, -2), 1.2, 6, (0, 0, 1)), False),
        ('3. Parallel Offset Pass', Cylinder((0.3, 0, -2), 0.4, 6, (0, 0, 1)), True),
        ('4. Parallel Offset Collide', Cylinder((0.6, 0, -2), 0.5, 6, (0, 0, 1)), False),
        ('5. Tilted Clean Pass', Cylinder((0, 0, -2), 0.3, 6, (0.1, 0, 1)), True),
        ('6. Tilted Colliding', Cylinder((0, 0, -2), 0.8, 6, (0.1, 0, 1)), False),
        ('7. Short Cylinder Before Hole', Cylinder((0, 0, -5), 0.8, 1, (0.1, 0, 1)), True),
        ('8. 3D Skew Clean Pass', Cylinder((0.2, 0.1, -2), 0.2, 7, (0.1, 0.05, 1)), True),
        ('9. 3D Skew Colliding', Cylinder((0.2, 0.1, -2), 0.7, 7, (0.1, 0.05, 1)), False),
    ]

    for name, c_obj, expected in cases:
        fig = plt.figure() if show_figures else None
        res = check_hole(c_obj, c_hole, fig)
        status = 'PASS' if res == expected else 'FAIL'
        print(f'[{status}] {name}: got {res} (expected {expected}) | obj: {c_obj}')


def test_check_bounded_plane(show_figures: bool = True) -> None:
    print("\n--- Running check_bounded_plane tests ---")
    rect_xy = np.array([[-2.0, -2.0, 0.0],
                        [ 2.0, -2.0, 0.0],
                        [ 2.0,  2.0, 0.0],
                        [-2.0,  2.0, 0.0]])

    cases = [
        ('1. Parallel axis within radius (collides)',
         Cylinder((0, 0, 0.5), 1.0, 4, (1, 0, 0)), rect_xy, True),
        ('2. Parallel axis outside radius (misses)',
         Cylinder((0, 0, 2.5), 1.0, 4, (1, 0, 0)), rect_xy, False),
        ('3. Perpendicular cylinder through rectangle',
         Cylinder((0, 0, -1), 0.5, 3, (0, 0, 1)), rect_xy, True),
        ('4. Perpendicular cylinder before plane (>1r)',
         Cylinder((0, 0, 5), 0.5, 2, (0, 0, 1)), rect_xy, False),
        ('5. Perpendicular cylinder before plane (<1r)',
         Cylinder((0, 0, 0.5), 1.0, 2, (0, 0, 1)), rect_xy, False),
        ('6. Tilted cylinder through rectangle',
         Cylinder((0, 0, -1), 0.5, 3, (0.5, 0, 1)), rect_xy, True),
        ('7. Tilted cylinder missing rectangle bounds',
         Cylinder((0, 0, -1), 0.5, 3, (0.5, 0, 1)),
         np.array([[10.0, 10.0, 0.0], [14.0, 10.0, 0.0], [14.0, 14.0, 0.0], [10.0, 14.0, 0.0]]), False),
        ('8. Tilted cylinder axis far from plane (>1r)',
         Cylinder((0, 0, 4), 0.5, 2, (0.2, 0, 1)), rect_xy, False),
        ('9. 3D tilted plane with intersecting cylinder',
         Cylinder((0, 0, 0), 0.5, 4, (0, 1, 1)),
         np.array([[0.0, 2.0, 0.0], [2.0, 2.0, 0.0], [2.0, 2.0, 3.0], [0.0, 2.0, 3.0]]), True),
    ]

    for name, c_obj, rect, expected in cases:
        fig = plt.figure() if show_figures else None
        res = check_bounded_plane(c_obj, rect, fig)
        status = 'PASS' if res == expected else 'FAIL'
        print(f'[{status}] {name}: got {res} (expected {expected}) | obj: {c_obj}')


def main() -> None:
    bearing_radius = 40.
    bearing_offset_height = 215.
    cs_bearing_offset_height = 100.
    case_thickness = 25.
    case_length = 280.
    case_width = 210.
    case_height = 300.
    primary_shaft_length = 330.
    secondary_shaft_length = case_length + 2 * case_thickness
    shaft_radius = 18.

    ca = [(-primary_shaft_length/2, shaft_radius, primary_shaft_length)]
    stack_cylinder_args(ca, 20, 90/2., 8)
    stack_cylinder_args(ca, 0, 119.5/2, 30)
    stack_cylinder_args(ca, 0, 90/2., 33)
    stack_cylinder_args(ca, 0, 106/2., 25)
    stack_cylinder_args(ca, 0, 90/2., 8)
    stack_cylinder_args(ca, 0, 120/2., 25)
    stack_cylinder_args(ca, 0, 119.5/2., 30)
    stack_cylinder_args(ca, 0, 90/2., 8)
    stack_cylinder_args(ca, 0, 90/2., 25)
    mainshaft = Shaft(ca, (-85, 0, bearing_offset_height + case_thickness/2), (1, 0, 0))

    ca = [(-secondary_shaft_length/2, shaft_radius, secondary_shaft_length)]
    stack_cylinder_args(ca, 38, 100./2, 25)
    stack_cylinder_args(ca, 38, 80./ 2, 25)
    ca.append((134 - 115, 123.5/2, 25))
    ca.append((159 - 115, 139.5/2, 25))
    ca.append((275 - 115, 140./2, 25))
    countershaft = Shaft(ca, (0.5*case_length + case_thickness, 0, cs_bearing_offset_height + 0.5*case_thickness), (1, 0, 0))

    front_wall_holes = [Cylinder((0, 0, mainshaft.origin[2]), bearing_radius, case_thickness, (1, 0, 0)),
                        Cylinder((0, 0, countershaft.origin[2]), bearing_radius, case_thickness, (1, 0, 0))]
    front_wall = CaseWall((0.5*case_thickness, 0, 0), case_thickness, case_width, case_height, front_wall_holes)

    back_wall_holes = [Cylinder((case_thickness + case_length, 0, mainshaft.origin[2]), bearing_radius, case_thickness, (1, 0, 0)),
                        Cylinder((case_thickness + case_length, 0, countershaft.origin[2]), bearing_radius, case_thickness, (1, 0, 0))]
    back_wall = CaseWall((1.5*case_thickness + case_length, 0, 0), case_thickness, case_width, case_height, back_wall_holes)

    floor = CaseWall((case_thickness + 0.5*case_length, case_thickness + 0.5*case_width, 0), case_length, case_width, case_thickness, [])

    left_wall_holes = [Box((0.75*(case_thickness + case_length), -(case_width + case_thickness)/2, (0.2 + 0.45/2) * case_height), 0.35*case_length, 0.45*case_height, case_thickness, (0, -1, 0))]
    left_wall = CaseWall(((case_thickness + case_length)/2, -(case_width + case_thickness)/2, 0), case_length, case_thickness, case_height, left_wall_holes)

    right_wall_holes = [Box((0.75*(case_thickness + case_length), (case_width + case_thickness)/2, (0.2 + 0.45/2) * case_height), 0.35*case_length, 0.45*case_height, case_thickness, (0, 1, 0)),]
    right_wall = CaseWall(((case_thickness + case_length)/2, (case_width + case_thickness) / 2, 0), case_length,
                         case_thickness, case_height, right_wall_holes)
    plt.show(block=True)


if __name__ == '__main__':
    main()
