import time
import matplotlib.pyplot as plt
import numpy as np

from transmission import geometry
from transmission import collision
from transmission import parts
from transmission import planner
from transmission.planner import (
RRTNode
)

__all__ = [
    'geometry',
    'Cylinder',
    'collision',
    'parts',
    'planner',
    'RRTNode',
]

from transmission.geometry import Cylinder, Box
from transmission.collision import check_cylinders, check_hole, check_bounded_plane, check_plane
from transmission.parts import Shaft, CaseWall, stack_cylinder_args
from transmission.planner import rrt_star, animate_path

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
    mainshaft = Shaft(ca, (85, 0, bearing_offset_height + case_thickness/2), (-1, 0, 0))

    ca = [(-secondary_shaft_length/2, shaft_radius, secondary_shaft_length)]
    stack_cylinder_args(ca, 38, 100./2, 25)
    stack_cylinder_args(ca, 38, 80./ 2, 25)
    stack_cylinder_args(ca, 8, 123.5/2, 25)
    stack_cylinder_args(ca, 0, 139.5/2, 25)
    stack_cylinder_args(ca, 91, 140./2, 25)
    countershaft = Shaft(ca, (0.5*case_length + case_thickness, 0, cs_bearing_offset_height + 0.5*case_thickness), (1, 0, 0))

    front_wall_holes = [Cylinder((0, 0, mainshaft.origin[2]), bearing_radius, case_thickness, (1, 0, 0)),
                        Cylinder((0, 0, countershaft.origin[2]), bearing_radius, case_thickness, (1, 0, 0))]
    front_wall = CaseWall((0.5*case_thickness, 0, 0), case_thickness, case_width, case_height, front_wall_holes)

    back_wall_holes = [Cylinder((case_thickness + case_length, 0, mainshaft.origin[2]), bearing_radius, case_thickness, (1, 0, 0)),
                        Cylinder((case_thickness + case_length, 0, countershaft.origin[2]), bearing_radius, case_thickness, (1, 0, 0))]
    back_wall = CaseWall((1.5*case_thickness + case_length, 0, 0), case_thickness, case_width, case_height, back_wall_holes)

    floor = CaseWall((case_thickness + 0.5*case_length, 0, 0), case_length, case_width, case_thickness, [])

    left_wall_holes = [Box((0.75 * (case_thickness + case_length), -case_width / 2, (0.2 + 0.45 / 2) * case_height), 0.35 * case_length, 0.45 * case_height, case_thickness, (0, -1, 0))]
    left_wall = CaseWall((case_thickness + (case_length/2), -(case_width + case_thickness)/2, 0), case_length, case_thickness, case_height, left_wall_holes)

    right_wall_holes = [Box((0.75 * (case_thickness + case_length), case_width / 2, (0.2 + 0.45 / 2) * case_height), 0.35 * case_length, 0.45 * case_height, case_thickness, (0, 1, 0)), ]
    right_wall = CaseWall((case_thickness + (case_length/2), (case_width + case_thickness) / 2, 0), case_length,
                         case_thickness, case_height, right_wall_holes)

    goal_region = Box((right_wall.body.origin[0], right_wall.body.origin[1] + 100, case_height/2), 50, 50, 10, (0,0,1))

    # Render objects
    fig = plt.figure(figsize=(12, 9))
    ax = fig.add_subplot(111, projection='3d')
    ax.view_init(elev=30, azim=35)

    mainshaft.render(ax, color='steelblue', alpha=1.0)
    countershaft.render(ax, color='darkorange', alpha=1.0)
    front_wall.render(ax, color='lightgray', alpha=0.4)
    back_wall.render(ax, color='lightgray', alpha=0.4)
    floor.render(ax, color='dimgray', alpha=0.4)
    left_wall.render(ax, color='lightgray', alpha=0.4)
    right_wall.render(ax, color='lightgray', alpha=0.4)
    goal_region.render(ax, color='green', alpha=0.2)

    ax.set_xlabel('X')
    ax.set_ylabel('Y')
    ax.set_zlabel('Z')
    ax.set_title('Transmission Visualization')
    ax.set_aspect('equal')

    # Collision checks on mainshaft against countershaft and every CaseWall object
    print("\n--- Collision checks for mainshaft ---")
    walls = [
        ('front_wall', front_wall),
        ('back_wall', back_wall),
        ('floor', floor),
        ('left_wall', left_wall),
        ('right_wall', right_wall),
    ]

    t_start = time.perf_counter()

    t0 = time.perf_counter()
    cs_col = mainshaft.collide(countershaft)
    t_cs = (time.perf_counter() - t0) * 1000.0
    print(f"mainshaft vs countershaft: {cs_col} ({t_cs:.2f} ms)")

    for name, wall in walls:
        t0 = time.perf_counter()
        w_col = mainshaft.collide(wall)
        t_w = (time.perf_counter() - t0) * 1000.0
        print(f"mainshaft vs {name}: {w_col} ({t_w:.2f} ms)")

    total_time = (time.perf_counter() - t_start) * 1000.0
    print(f"Total collision check time: {total_time:.2f} ms\n")

    # Run RRT* expanding into the same figure and axes
    solution, solution_cost = rrt_star(mainshaft, [countershaft, front_wall, back_wall, right_wall, left_wall, floor], goal_region, fig=ax)
    print(f"solution: {solution}\ncost: {solution_cost}")
    if solution is not None:
        animate_path(mainshaft, solution, fig=ax)
        plt.pause(10)
        mainshaft.clear_render()
    plt.show(block=True)

if __name__ == '__main__':
    main()
