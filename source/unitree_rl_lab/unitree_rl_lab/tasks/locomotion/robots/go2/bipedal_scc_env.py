"""Runtime checks and transfer metadata for Go2 SCC training."""

import shutil
from pathlib import Path

from unitree_rl_lab.utils.export_deploy_cfg import export_deploy_cfg

from .bipedal_env import PositiveRewardManagerBasedRLEnv


def _joints(legs):
    return [f"{leg}_{joint}_joint" for leg in legs for joint in ("hip", "thigh", "calf")]


class BipedalSCCEnv(PositiveRewardManagerBasedRLEnv):
    """Check the native solver and policy layout before collecting rollouts."""

    def __init__(self, cfg, **kwargs):
        super().__init__(cfg, **kwargs)
        solver = self.sim.backend_manager.backend.solver
        fd = solver._solver_kamino.solver_fd
        print(
            f"Kamino SCC: Schur={fd._use_schur_complement}, iterations={fd._max_alternating_iterations}, "
            f"sweeps={solver._config.scc.inequality_sweeps_per_iteration}, "
            f"contacts/world={max(solver.world_contact_capacity)}"
        )
        if not fd._use_schur_complement or fd._max_alternating_iterations != 4:
            raise RuntimeError("Expected Kamino SCC with Schur elimination and four iterations.")
        if self.observation_manager.group_obs_dim["policy"] != (135,) or self.action_manager.total_action_dim != 12:
            raise RuntimeError("Expected the 135-input, 12-action Go2 policy interface.")
        joints = _joints(("FL", "FR", "RL", "RR"))
        if (
            self.scene["robot"].joint_names != joints
            or self.action_manager.get_term("JointPositionAction").action_names != joints
        ):
            raise RuntimeError("Go2 joint order does not match the Newton MuJoCo replay.")
        # Isaac Lab also sets log_dir to the checkpoint directory during evaluation.
        if cfg.log_dir and not (Path(cfg.log_dir) / "params" / "deploy.yaml").exists():
            actuator = cfg.scene.robot.actuators["GO2HV"]
            export_deploy_cfg(
                self,
                cfg.log_dir,
                joint_sdk_names=_joints(("FR", "FL", "RR", "RL")),
                nominal_gains=(actuator.stiffness, actuator.damping),
            )
            params = Path(cfg.log_dir) / "params"
            for filename in ("bipedal_scc_env_cfg.py", "bipedal_scc_env.py", "bipedal_mdp.py"):
                shutil.copy2(Path(__file__).with_name(filename), params / filename)

    def step(self, action):
        result = super().step(action)
        # This check reads device counters, so sample them outside the physics graph.
        if self.common_step_counter == 24 or self.common_step_counter % 2400 == 0:
            self.sim.backend_manager.backend.solver.check_contact_capacity()
        return result
