# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""Take small plastic boxes out of full cardboard boxes, take them apart with an electric
screwdriver, and sort their halves and bolts into three containers, with two arms.

This is only the template for a policy: it looks at the scene and does nothing.
"""

from skill_library.namespace import *  # noqa: F401,F403

# 1. The task in words, with the time that is left
task = get_task_info()  # noqa: F405
print(task["words"])

# 2. Read current state
state = get_robot_state()  # noqa: F405

# 3. Perceive
image = get_camera_image("top")  # noqa: F405

# 4. Plan and execute using skill library tools

# 5. Check
print(f"done after {get_task_info()['time']:.1f} s")  # noqa: F405
