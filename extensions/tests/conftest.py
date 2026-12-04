# Copyright (c) 2025-2026 SandAI. All Rights Reserved.

import os

import pytest


@pytest.fixture(scope="module")
def msa_nccl_options():
    import torch.distributed as dist

    from magi_attention.env.comm import is_zero_cta_comm_enable

    if int(os.environ.get("WORLD_SIZE", "1")) > 1 and is_zero_cta_comm_enable():
        options = dist.ProcessGroupNCCL.Options()
        options.config.cta_policy = dist.ProcessGroupNCCL.NCCL_CTA_POLICY_ZERO
        return options
    return None
