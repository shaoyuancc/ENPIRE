# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""Verification of a station task. Runs after main.py; policies must not change it.

It ends the episode. The station itself decides about success, from evidence that
a policy never sees.
"""

import json

print(json.dumps(verify_episode()))  # noqa: F821 - only verify.py has this function
