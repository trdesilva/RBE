import matplotlib.pyplot as plt
import numpy as np

from geometry import Cylinder
from collision import check_cylinders, check_hole, check_bounded_plane, check_plane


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
    test_check_cylinders()
    test_check_hole(show_figures=True)
    test_check_bounded_plane(show_figures=True)
    plt.show(block=True)


if __name__ == '__main__':
    main()
