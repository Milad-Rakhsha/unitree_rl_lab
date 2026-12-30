"""Couple Newton RFT to Kamino and include granular loads in Go2 contact histories."""

import math
import torch

import warp as wp
from isaaclab_newton.physics.kamino_solver import KaminoSolver
from isaaclab_newton.sensors.contact_sensor.contact_sensor import ContactSensor

from isaaclab.utils import configclass

from .layer import Layer
from .substrate import floor_grid
from .surfaces import collision_surfaces

# Visual knee-to-sole length in the Go2 USD used by Run 1. Round the limit down
# to whole micrometres so the 25% bound holds even for float32 world offsets.
KNEE_TO_SOLE_M = 0.235915
MAX_DEPTH_M = math.floor(0.25 * KNEE_TO_SOLE_M * 1_000_000) / 1_000_000


@configclass
class BedCfg:
    depth: tuple[float, float] = (0.01, MAX_DEPTH_M)
    density: tuple[float, float] = (1400.0, 1800.0)
    friction: tuple[float, float] = (0.3, 0.5)
    roughness: tuple[float, float] = (0.6, 1.0)
    strength: tuple[float, float] = (0.37, 1.2)
    firm_strength: tuple[float, float] = (1.5, 3.0)
    firm_fraction: float = 0.30
    startup_grace_s: float = 0.35
    bearing: tuple[float, float] = (0.70, 1.05)
    velocity_regularization: float = 0.04
    rigid_fraction: float = 0.1
    ramp_updates: int = 3000
    fixed_depth: float | None = None


def sample_material(n, cfg, level, device):
    """One independent row per resetting world. Strength spans the MPM insertion fit and the older training range."""
    lo, hi = cfg.depth
    if not 0 <= lo <= hi <= MAX_DEPTH_M:
        raise ValueError(f"Sand depth bounds must be ordered within [0, {MAX_DEPTH_M}] m")
    if cfg.fixed_depth is not None:
        raise ValueError("Mixed terrain draws depths from the schedule. Leave fixed_depth unset.")
    if not 0 <= level <= 1:
        raise ValueError("The sand curriculum level must be in [0, 1]")
    # Preserve the seven draws per world from the original bed sampler.
    # Column zero was the flat-bed depth. Mixed tasks draw depth after choosing relief.
    u = torch.rand((n, 7), device=device)

    def sample(bounds, idx, nominal):
        lo, hi = bounds
        return nominal + level * (lo + (hi - lo) * u[:, idx] - nominal)

    density = sample(cfg.density, 1, 1600.0)
    mu = sample(cfg.friction, 2, 0.4)
    ratio = sample(cfg.roughness, 3, 0.8)
    strength = sample(tuple(map(math.log, cfg.strength)), 4, 0.0).exp()
    bearing = sample(cfg.bearing, 5, 0.87574)
    firm = (u[:, 6] >= cfg.rigid_fraction) & (u[:, 6] < cfg.rigid_fraction + cfg.firm_fraction)
    high = sample(tuple(map(math.log, cfg.firm_strength)), 4, 0.0).exp()
    strength = torch.where(firm, high, strength)
    zeta = density * 9.81 * (894 * mu**3 - 386 * mu**2 + 89 * mu) * strength
    return torch.stack(
        (
            density,
            mu,
            mu * ratio,
            zeta,
            torch.zeros_like(mu),
            torch.full_like(mu, cfg.velocity_regularization),
            bearing,
        ),
        dim=1,
    )


class MixedKamino(KaminoSolver):
    def build(self, model, mode, env_template):
        rigid = super().build(model, mode, env_template)
        rules = [
            {
                "shape_pattern": r".*/Robot/[^/]+_foot/.*",
                "sphere_subdivisions": 2,
                "primitive_quadrature_order": 2,
            }
        ]
        surfaces, rows = collision_surfaces(model, r".*/Robot/.*", 8, resolutions=rules)
        self.inventory = [r for r in rows if model.body_label[r["body"]].split("/Robot/")[0].endswith("env_0")]
        self.bed = Layer(
            model,
            surfaces,
            surface_height=0.0,
            surface_bottom=0.0,
            rigid_solver=rigid,
            surface_shape_ids=[r["shape"] for r in rows],
            surface_quadrature_orders=[r.get("resolution", {}).get("primitive_quadrature_order", 0) for r in rows],
            config=Layer.Config(velocity_regularization=0.04, bearing=0.87574),
        )
        self.bed.floor_z = wp.array(floor_grid(), dtype=float, device=model.device)
        return rigid

    def step(self, state_in, state_out, control, contacts, dt, *, observables=None):
        # NewtonBackend restores the external-force buffer on every substep.
        self.bed.apply_forces(state_in)
        super().step(state_in, state_out, control, contacts, dt, observables=observables)


@wp.kernel
def combine_loads(
    ids: wp.array[int],
    rigid: wp.array[wp.vec3],
    friction: wp.array[wp.vec3],
    sand: wp.array[wp.spatial_vector],
    total: wp.array[wp.vec3],
    shear: wp.array[wp.vec3],
):
    i = wp.tid()
    f = wp.spatial_top(sand[ids[i]])
    total[i] = rigid[i] + f
    shear[i] = friction[i] + wp.vec3(f[0], f[1], 0.0)


class SandContacts(ContactSensor):
    """Add granular loads before history and air/contact time are computed, retaining raw rigid forces."""

    def _create_buffers(self):
        super()._create_buffers()
        view = self.contact_view
        if view.sensing_type != "body" or self._num_filter_objects:
            raise ValueError("This experiment requires unfiltered body contact sensors")
        self.sand_ids = wp.array(view.sensing_indices, dtype=int, device=self._device)
        self._newton_total_force_view = wp.empty_like(view.total_force)
        self._newton_total_force_friction_view = wp.empty_like(view.total_force_friction)

    def _update_buffers_impl(self, env_mask):
        view = self.contact_view
        bed = self._backend_manager.backend.solver_ops.bed
        wp.launch(
            combine_loads,
            len(view.sensing_indices),
            inputs=[
                self.sand_ids,
                view.total_force,
                view.total_force_friction,
                bed.body_f,
                self._newton_total_force_view,
                self._newton_total_force_friction_view,
            ],
            device=self._device,
        )
        super()._update_buffers_impl(env_mask)
