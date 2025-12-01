# Copyright (c) 2022-2025, The Isaac Lab Project Developers (https://github.com/isaac-sim/IsaacLab/blob/main/CONTRIBUTORS.md).
# All rights reserved.
#
# SPDX-License-Identifier: BSD-3-Clause

import math

import isaaclab.sim as sim_utils
from isaaclab.assets import ArticulationCfg, AssetBaseCfg
from isaaclab.envs import ManagerBasedRLEnvCfg
from isaaclab.managers import EventTermCfg as EventTerm
from isaaclab.managers import ObservationGroupCfg as ObsGroup
from isaaclab.managers import ObservationTermCfg as ObsTerm
from isaaclab.managers import RewardTermCfg as RewTerm
from isaaclab.managers import SceneEntityCfg
from isaaclab.managers import TerminationTermCfg as DoneTerm
from isaaclab.scene import InteractiveSceneCfg
from isaaclab.utils import configclass

from . import mdp

##
# Pre-defined configs
##

# from isaaclab_assets.robots.cartpole import CARTPOLE_CFG  # isort:skip
from .cartpole_cfg import CARTPOLE_CFG  # local import


##
# Scene definition
##


@configclass
class CartpoleDSceneCfg(InteractiveSceneCfg):
    """Configuration for a cart-pole scene."""

    # ground plane
    ground = AssetBaseCfg(
        prim_path="/World/ground",
        spawn=sim_utils.GroundPlaneCfg(size=(100.0, 100.0)),
        init_state=AssetBaseCfg.InitialStateCfg(pos=(0.0, 0.0, -2.0)),
    )

    # robot
    robot: ArticulationCfg = CARTPOLE_CFG.replace(prim_path="{ENV_REGEX_NS}/Robot")

    # lights
    dome_light = AssetBaseCfg(
        prim_path="/World/DomeLight",
        spawn=sim_utils.DomeLightCfg(color=(0.9, 0.9, 0.9), intensity=500.0),
    )


##
# MDP settings
##


@configclass
class ActionsCfg:
    """Action specifications for the MDP."""

    joint_effort = mdp.JointEffortActionCfg(asset_name="robot", joint_names=["cart_to_rail"], scale=10.0)


@configclass
class ObservationsCfg:
    """Observation specifications for the MDP."""

    @configclass
    class PolicyCfg(ObsGroup):
        """Observations for policy group."""

        # observation terms (order preserved)
        joint_pos_rel = ObsTerm(func=mdp.joint_pos_rel)
        joint_vel_rel = ObsTerm(func=mdp.joint_vel_rel)

        def __post_init__(self) -> None:
            self.enable_corruption = False
            self.concatenate_terms = True

    # observation groups
    policy: PolicyCfg = PolicyCfg()


@configclass
class EventCfg:
    """Configuration for events."""

    # reset cart: Use more of your 3m rail!
    reset_cart_position = EventTerm(
        func=mdp.reset_joints_by_offset,
        mode="reset",
        params={
            "asset_cfg": SceneEntityCfg("robot", joint_names=["cart_to_rail"]),
            # CHANGED: Spawn anywhere between -1.0 and 1.0 to learn robustness
            "position_range": (-1.0, 1.0), 
            "velocity_range": (-0.1, 0.1),
        },
    )

    # reset Pole 1: Start at 180 degrees (math.pi)
    reset_pole_position = EventTerm(
        func=mdp.reset_joints_by_offset,
        mode="reset",
        params={
            "asset_cfg": SceneEntityCfg("robot", joint_names=["pole_1_to_cart"]),
            # CHANGED: Center around PI (3.14). 
            # Range is tiny (+/- 0.1 rad) to give it an "Easy Start"
            "position_range": (- 0.1, 0.1),
            "velocity_range": (-0.1, 0.1),
        },
    )
    
    # reset Pole 2: Start at 0 degrees
    reset_pole_2_position = EventTerm(
        func=mdp.reset_joints_by_offset,
        mode="reset",
        params={
            "asset_cfg": SceneEntityCfg("robot", joint_names=["pole_2_pole_1_rev"]),
            # CHANGED: Keep this at 0, but make range narrow for easy start
            "position_range": (-0.1, 0.1),
            "velocity_range": (-0.1, 0.1),
        },
    )


@configclass
class RewardsCfg:
    """Reward terms for the MDP."""

    # (1) Constant running reward
    alive = RewTerm(func=mdp.is_alive, weight=0.0)

    # (2) Failure penalty
    terminating = RewTerm(func=mdp.is_terminated, weight=-50.0)

    # (3) Bottom Pole (pole_1_to_cart)
    pole1_pos = RewTerm(
        func=mdp.joint_pos_target_l2,
        weight=-1.0, 
        params={"asset_cfg": SceneEntityCfg("robot", joint_names=["pole_1_to_cart"]), "target": 0.0},
    )

    # (4) Top Pole (pole_2_pole_1_rev)
    pole2_pos = RewTerm(
        func=mdp.joint_pos_target_l2,
        weight=-2.0, 
        params={"asset_cfg": SceneEntityCfg("robot", joint_names=["pole_2_pole_1_rev"]), "target": 0.0},
    )

    # # (5) Cart Velocity (Style)
    # cart_vel = RewTerm(
    #     func=mdp.joint_vel_l1,
    #     weight=-0.0001,
    #     params={"asset_cfg": SceneEntityCfg("robot", joint_names=["cart_to_rail"])},
    # )

    # # (6) Pole Velocity (Style)
    # pole_vel = RewTerm(
    #     func=mdp.joint_vel_l1,
    #     weight=-0.0001,
    #     params={"asset_cfg": SceneEntityCfg("robot", joint_names=["pole_1_to_cart", "pole_2_pole_1_rev"])},
    # )
    
    # (7) Centering
    cart_pos_l2 = RewTerm(
        func=mdp.joint_pos_target_l2,
        weight=-0.5, 
        params={"asset_cfg": SceneEntityCfg("robot", joint_names=["cart_to_rail"]), "target": 0.0},
    )


@configclass
class TerminationsCfg:
    """Termination terms for the MDP."""

    # (1) Time out
    time_out = DoneTerm(func=mdp.time_out, time_out=True)
    # (2) Cart out of bounds
    cart_out_of_bounds = DoneTerm(
        func=mdp.joint_pos_out_of_manual_limit,
        params={"asset_cfg": SceneEntityCfg("robot", joint_names=["cart_to_rail"]), "bounds": (-1.45, 1.45)},
    )
    
    velocity_limit = DoneTerm(
        func=mdp.joint_vel_out_of_manual_limit,
        params={
            "asset_cfg": SceneEntityCfg("robot", joint_names=["pole_1_to_cart", "pole_2_pole_1_rev"]),
            "max_velocity": 15.0,
        },
    )


##
# Environment configuration
##


@configclass
class CartpoleDEnvCfg(ManagerBasedRLEnvCfg):
    # Scene settings
    scene: CartpoleDSceneCfg = CartpoleDSceneCfg(num_envs=4096, env_spacing=3.2)
    # Basic settings
    observations: ObservationsCfg = ObservationsCfg()
    actions: ActionsCfg = ActionsCfg()
    events: EventCfg = EventCfg()
    # MDP settings
    rewards: RewardsCfg = RewardsCfg()
    terminations: TerminationsCfg = TerminationsCfg()

    # Post initialization
    def __post_init__(self) -> None:
        """Post initialization."""
        # general settings
        self.decimation = 4
        self.episode_length_s = 25
        # viewer settings
        self.viewer.eye = (10.0, 0.0, 2.0)
        # simulation settings
        self.sim.dt = 1 / 240
        self.sim.render_interval = self.decimation