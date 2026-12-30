# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""Reset of a station task. Runs before main.py; policies must not change it.

The station sets out the scene of the seed when the episode starts, and the arms
begin in their start pose, so there is nothing left to do here.
"""

import json

print(json.dumps(reset_episode()))  # noqa: F821 - only reset.py has this function
