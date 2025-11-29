# Copyright (c) 2022-2025, The Isaac Lab Project Developers (https://github.com/isaac-sim/IsaacLab/blob/main/CONTRIBUTORS.md).
# All rights reserved.
#
# SPDX-License-Identifier: BSD-3-Clause

"""Configuration for a simple Cartpole robot."""


import isaaclab.sim as sim_utils
from isaaclab.actuators import ImplicitActuatorCfg
from isaaclab.assets import ArticulationCfg

##
# Configuration
##

CARTPOLE_CFG = ArticulationCfg(
    spawn=sim_utils.UsdFileCfg(
        usd_path=f"Models/Dbl_pendulum/cartpole_d.usd",
        rigid_props=sim_utils.RigidBodyPropertiesCfg(
            rigid_body_enabled=True,
            max_linear_velocity=10.0,
            max_angular_velocity=20.0,
            max_depenetration_velocity=1.0,
            enable_gyroscopic_forces=True,
        ),
        articulation_props=sim_utils.ArticulationRootPropertiesCfg(
            enabled_self_collisions=False,
            solver_position_iteration_count=12, 
            solver_velocity_iteration_count=1,
            sleep_threshold=0.005,
            stabilization_threshold=0.001,
        ),
    ),
    init_state=ArticulationCfg.InitialStateCfg(
        pos=(0.0, 0.0, 0.0), 
        joint_pos={
            "cart_to_rail": 0.0, 
            "pole_1_to_cart": 0.0, 
            "pole_2_pole_1_rev": 0.0}
    ),
    actuators={
        "cart_actuator": ImplicitActuatorCfg(
            joint_names_expr=["cart_to_rail"],
            effort_limit_sim=100.0,
            stiffness=0.0,
            damping=1.0,
            friction=0.2,
            dynamic_friction=0.15,
        ),
        "pole_actuator": ImplicitActuatorCfg(
            joint_names_expr=["pole_1_to_cart", "pole_2_pole_1_rev"], 
            effort_limit_sim=200.0, 
            stiffness=0.0, 
            damping=0.1,
            friction=0.01,
            dynamic_friction=0.005,
        ),
    },
)