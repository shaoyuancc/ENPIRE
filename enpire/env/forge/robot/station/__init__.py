# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""A two-arm station that is reached over ``station_link``.

Nothing here names a robot. Its parts, joints, limits and cameras come from the
station itself when an episode starts, and the models for planning from the
folder in ``STATION_ROBOT_DIR``. ``StationEnvironment`` carries any list of parts.
The published script functions know two arms called ``left`` and ``right`` with
parallel jaws; every other part keeps its last command, and scripts are told so.
"""
