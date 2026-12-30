# SPDX-FileCopyrightText: Copyright (c) 2026 The Newton Developers
# SPDX-License-Identifier: Apache-2.0

"""Adapt Newton RFT integration for a fixed, uneven bedrock grid in Z-up coordinates.

Both quadrature paths now reject samples at or below the local triangle. The
constitutive law, compound masks and horizontal free surface are unchanged.
"""

# Warp needs explicit mutable scalars for loop variables.
# ruff: noqa: UP018
import warp as wp
from newton._src.solvers.rft.kernels import (
    _SPHERE,
    _Polygon,
    clip_plane,
    inside_primitive,
    surface_stress,
)
from newton.solvers import SolverRFT

from .substrate import RES, X0, Y0


@wp.func
def support_height(point: wp.vec3, grid: wp.array2d[float]):
    u = (point[0] - float(X0)) * float(RES)
    v = (point[1] - float(Y0)) * float(RES)
    i = int(wp.floor(u))
    j = int(wp.floor(v))
    if i < 0 or j < 0 or i >= grid.shape[0] - 1 or j >= grid.shape[1] - 1:
        return 1000.0  # outside the sand region
    x = u - float(i)
    y = v - float(j)
    # Same diagonal as support_mesh, including on cell edges.
    if x >= y:
        return (1.0 - x) * grid[i, j] + (x - y) * grid[i + 1, j] + y * grid[i + 1, j + 1]
    return (1.0 - y) * grid[i, j] + (y - x) * grid[i, j + 1] + x * grid[i + 1, j + 1]


@wp.kernel
def integrate_surfaces(
    triangle_body: wp.array[int],
    triangle_vertices: wp.array2d[wp.vec3],
    triangle_curved: wp.array[int],
    body_q: wp.array[wp.transform],
    body_qd: wp.array[wp.spatial_vector],
    body_com: wp.array[wp.vec3],
    body_world: wp.array[int],
    gravity: wp.array[wp.vec3],
    surface_height: wp.array[float],
    surface_bottom: wp.array[float],
    floor_z: wp.array2d[float],
    surface_lowering: wp.array[float],
    surface_velocity: wp.vec3,
    material: wp.array2d[float],
    triangle_shape: wp.array[int],
    body_shape_start: wp.array[int],
    body_shapes: wp.array[int],
    shape_body: wp.array[int],
    shape_type: wp.array[int],
    shape_scale: wp.array[wp.vec3],
    shape_transform: wp.array[wp.transform],
    normal_capacity: bool,
    contact_point: wp.array[wp.vec3],
    triangle_f: wp.array[wp.spatial_vector],
    body_f: wp.array[wp.spatial_vector],
):
    tid = wp.tid()
    body = triangle_body[tid]
    world = body_world[body]
    density = material[world, 0]
    internal_friction = material[world, 1]
    surface_friction = material[world, 2]
    strength_override = material[world, 3]
    inertial_coefficient = material[world, 4]
    velocity_regularization = material[world, 5]
    bearing = material[world, 6]
    g = gravity[world]
    g_magnitude = wp.length(g)
    wrench = wp.spatial_vector()
    weighted_point = wp.vec3(0.0)
    total_weight = float(0.0)
    if (
        triangle_curved[tid] == 0
        and g_magnitude > 0.0
        and surface_height[world] - surface_lowering[tid] > surface_bottom[world]
    ):
        down = g / g_magnitude
        up = -down
        height = surface_height[world] - surface_lowering[tid]
        pose = body_q[body]
        center = wp.transform_point(pose, body_com[body])
        twist = body_qd[body]
        a = wp.transform_point(pose, triangle_vertices[tid, 0])
        b = wp.transform_point(pose, triangle_vertices[tid, 1])
        c = wp.transform_point(pose, triangle_vertices[tid, 2])
        cross = wp.cross(b - a, c - a)
        area_twice = wp.length(cross)
        if area_twice > 0.0:
            normal = cross / area_twice
            vertices = _Polygon()
            vertices[0] = a
            vertices[1] = b
            vertices[2] = c
            clipped, count = clip_plane(vertices, 3, up, height, 1.0)
            if wp.isfinite(surface_bottom[world]):
                clipped, count = clip_plane(clipped, count, up, surface_bottom[world], -1.0)
            strength = strength_override
            if strength < 0.0:
                mu = internal_friction
                strength = density * g_magnitude * (894.0 * mu * mu * mu - 386.0 * mu * mu + 89.0 * mu)
            for i in range(1, count - 1):
                p0 = clipped[0]
                p1 = clipped[i]
                p2 = clipped[i + 1]
                weight = wp.length(wp.cross(p1 - p0, p2 - p0)) / 6.0
                # Symmetric degree-two quadrature integrates depth-weighted moments exactly
                # when the plate orientation and translation direction are uniform.
                for j in range(3):
                    point = (p0 + p1 + p2) / 6.0
                    if j == 0:
                        point += p0 / 2.0
                    elif j == 1:
                        point += p1 / 2.0
                    else:
                        point += p2 / 2.0
                    if point[2] <= support_height(point, floor_z):
                        continue
                    # Remove patches inside another primitive of the fixed compound.
                    # Quadrature rejection approximates intersection clipping;
                    # refine geometry at overlaps to check convergence.
                    covered = bool(False)
                    own_shape = triangle_shape[tid]
                    if own_shape >= 0:
                        local = wp.transform_point(wp.transform_inverse(pose), point)
                        for k in range(body_shape_start[body], body_shape_start[body + 1]):
                            other = body_shapes[k]
                            if other != own_shape:
                                other_local = local
                                if shape_body[other] != body:
                                    other_local = wp.transform_point(
                                        wp.transform_inverse(body_q[shape_body[other]]), point
                                    )
                                other_point = wp.transform_point(
                                    wp.transform_inverse(shape_transform[other]), other_local
                                )
                                if inside_primitive(other_point, shape_type[other], shape_scale[other]):
                                    covered = True
                    lever = point - center
                    velocity = wp.spatial_top(twist) + wp.cross(wp.spatial_bottom(twist), lever) - surface_velocity
                    depth = height - wp.dot(up, point)
                    stress = surface_stress(
                        normal,
                        velocity,
                        wp.dot(normal, velocity),
                        down,
                        depth,
                        strength,
                        density,
                        surface_friction,
                        inertial_coefficient,
                        velocity_regularization,
                        bearing,
                        normal_capacity,
                    )
                    force = weight * stress
                    if covered:
                        force = wp.vec3(0.0)
                    wrench += wp.spatial_vector(force, wp.cross(lever, force))
                    if normal_capacity:
                        pressure_weight = wp.length(force)
                        weighted_point += pressure_weight * point
                        total_weight += pressure_weight
    if normal_capacity:
        contact_point[tid] = wp.vec3(0.0)
        if total_weight > 0.0:
            contact_point[tid] = weighted_point / total_weight
    triangle_f[tid] = wrench
    wp.atomic_add(body_f, body, wrench)


@wp.kernel
def integrate_curved_points(
    curved_triangle: wp.array[int],
    quadrature_start: wp.array[int],
    quadrature_count: wp.array[int],
    quadrature_bound: wp.array[int],
    bound_min: wp.array[wp.vec3],
    bound_max: wp.array[wp.vec3],
    point_position: wp.array[wp.vec3],
    point_normal: wp.array[wp.vec3],
    point_reference: wp.array[wp.vec3],
    point_weight: wp.array[float],
    triangle_body: wp.array[int],
    triangle_shape: wp.array[int],
    body_q: wp.array[wp.transform],
    body_qd: wp.array[wp.spatial_vector],
    body_com: wp.array[wp.vec3],
    body_world: wp.array[int],
    gravity: wp.array[wp.vec3],
    surface_height: wp.array[float],
    surface_bottom: wp.array[float],
    floor_z: wp.array2d[float],
    surface_lowering: wp.array[float],
    surface_velocity: wp.vec3,
    material: wp.array2d[float],
    body_shape_start: wp.array[int],
    body_shapes: wp.array[int],
    shape_body: wp.array[int],
    shape_type: wp.array[int],
    shape_scale: wp.array[wp.vec3],
    shape_transform: wp.array[wp.transform],
    normal_capacity: bool,
    contact_point: wp.array[wp.vec3],
    triangle_f: wp.array[wp.spatial_vector],
    body_f: wp.array[wp.spatial_vector],
):
    patch = wp.tid()
    triangle = curved_triangle[patch]
    body = triangle_body[triangle]
    world = body_world[body]
    if surface_height[world] <= surface_bottom[world]:
        return
    pose = body_q[body]
    g = gravity[world]
    magnitude = wp.length(g)
    down = g / magnitude
    height = surface_height[world] - surface_lowering[triangle]
    bound = quadrature_bound[patch]
    middle = (bound_min[bound] + bound_max[bound]) * 0.5
    half_extent = (bound_max[bound] - bound_min[bound]) * 0.5
    inverse = wp.transform_inverse(pose)
    local_up = wp.transform_vector(inverse, -down)
    middle_height = -wp.dot(down, wp.transform_point(pose, middle))
    projected_radius = wp.dot(wp.abs(local_up), half_extent)
    # Conservative bounds contain every integration node. Avoid transforms and
    # angular fits for an entire dry, below-bottom or withdrawing sphere patch.
    if (
        middle_height - projected_radius >= height + 1.0e-6
        or middle_height + projected_radius <= surface_bottom[world] - 1.0e-6
    ):
        return
    own_shape = triangle_shape[triangle]
    center = wp.transform_point(pose, body_com[body])
    twist = body_qd[body]
    angular = wp.spatial_bottom(twist)
    linear = wp.spatial_top(twist) - surface_velocity
    if not normal_capacity and shape_type[own_shape] == _SPHERE:
        reference = point_reference[quadrature_start[patch]]
        world_reference = wp.transform_point(pose, reference)
        local_velocity = wp.transform_vector(inverse, linear + wp.cross(angular, world_reference - center))
        maximum_intrusion = wp.dot(local_velocity, middle - reference) + wp.dot(wp.abs(local_velocity), half_extent)
        if maximum_intrusion < -1.0e-10:
            return
    wrench = wp.spatial_vector()
    weighted_point = wp.vec3(0.0)
    total_weight = float(0.0)
    for node in range(quadrature_count[patch]):
        q = quadrature_start[patch] + node
        point = wp.transform_point(pose, point_position[q])
        coordinate = -wp.dot(down, point)
        if coordinate >= height or coordinate <= surface_bottom[world]:
            continue
        if coordinate <= support_height(point, floor_z):
            continue
        covered = bool(False)
        for k in range(body_shape_start[body], body_shape_start[body + 1]):
            other = body_shapes[k]
            if other != own_shape:
                other_local = point_position[q]
                if shape_body[other] != body:
                    other_local = wp.transform_point(wp.transform_inverse(body_q[shape_body[other]]), point)
                local = wp.transform_point(wp.transform_inverse(shape_transform[other]), other_local)
                if inside_primitive(local, shape_type[other], shape_scale[other]):
                    covered = True
        if not covered:
            normal = wp.transform_vector(pose, point_normal[q])
            reference = wp.transform_point(pose, point_reference[q])
            velocity = linear + wp.cross(angular, point - center)
            normal_speed = wp.dot(normal, linear + wp.cross(angular, reference - center))
            strength = material[world, 3]
            density = material[world, 0]
            if strength < 0.0:
                mu = material[world, 1]
                strength = density * magnitude * (894.0 * mu * mu * mu - 386.0 * mu * mu + 89.0 * mu)
            stress = surface_stress(
                normal,
                velocity,
                normal_speed,
                down,
                height - coordinate,
                strength,
                density,
                material[world, 2],
                material[world, 4],
                material[world, 5],
                material[world, 6],
                normal_capacity,
            )
            force = point_weight[q] * stress
            wrench += wp.spatial_vector(force, wp.cross(point - center, force))
            if normal_capacity:
                pressure_weight = wp.length(force)
                weighted_point += pressure_weight * point
                total_weight += pressure_weight
    if normal_capacity and total_weight > 0.0:
        contact_point[triangle] = weighted_point / total_weight
    triangle_f[triangle] = wrench
    wp.atomic_add(body_f, body, wrench)


class Layer(SolverRFT):
    def _evaluate(self, state, *, normal_capacity: bool) -> wp.array[wp.spatial_vector]:
        cfg = self.config
        self.body_f.zero_()
        wp.launch(
            integrate_surfaces,
            dim=self.triangle_count,
            inputs=[
                self.triangle_body,
                self.triangle_vertices,
                self._triangle_curved,
                state.body_q,
                state.body_qd,
                self.model.body_com,
                self.model.body_world,
                self.model.gravity,
                self.surface_height,
                self.surface_bottom,
                self.floor_z,
                self.surface_lowering,
                wp.vec3(cfg.surface_velocity),
                self.material,
                self.triangle_shape,
                self.body_shape_start,
                self.body_shapes,
                self.model.shape_body,
                self.model.shape_type,
                self.model.shape_scale,
                self.model.shape_transform,
                normal_capacity,
                self._contact_point,
            ],
            outputs=[self.triangle_f, self.body_f],
            device=self.model.device,
        )
        if self.curved_point_count:
            wp.launch(
                integrate_curved_points,
                dim=len(self._curved_triangle),
                inputs=[
                    self._curved_triangle,
                    self._quadrature_start,
                    self._quadrature_count,
                    self._quadrature_bound,
                    self._bound_min,
                    self._bound_max,
                    self._point_position,
                    self._point_normal,
                    self._point_reference,
                    self._point_weight,
                    self.triangle_body,
                    self.triangle_shape,
                    state.body_q,
                    state.body_qd,
                    self.model.body_com,
                    self.model.body_world,
                    self.model.gravity,
                    self.surface_height,
                    self.surface_bottom,
                    self.floor_z,
                    self.surface_lowering,
                    wp.vec3(cfg.surface_velocity),
                    self.material,
                    self.body_shape_start,
                    self.body_shapes,
                    self.model.shape_body,
                    self.model.shape_type,
                    self.model.shape_scale,
                    self.model.shape_transform,
                    normal_capacity,
                    self._contact_point,
                ],
                outputs=[self.triangle_f, self.body_f],
                device=self.model.device,
            )
        return self.body_f
