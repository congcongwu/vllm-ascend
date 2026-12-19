# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM Ascend project

from types import SimpleNamespace

import pytest
import torch

from vllm_ascend.ops.fused_moe import ep16_dispatcher
from vllm_ascend.ops.fused_moe import ep16_domain_transport as transport
from vllm_ascend.quantization.quant_type import QuantType


@pytest.mark.parametrize(("ep_size", "rank"), [(size, rank) for size in (8, 16) for rank in range(size)])
def test_every_rank_creates_domain_groups_in_the_same_order(monkeypatch, ep_size, rank):
    expected = [
        tuple(range(start, start + transport.DOMAIN_SIZE)) for start in range(0, ep_size, transport.DOMAIN_SIZE)
    ]
    expected += [tuple(range(lane, ep_size, transport.DOMAIN_SIZE)) for lane in range(transport.DOMAIN_SIZE)]

    created = []
    monkeypatch.setattr(transport, "get_ep_group", lambda: SimpleNamespace(ranks=range(ep_size)))
    monkeypatch.setattr(transport.dist, "get_rank", lambda: rank)
    monkeypatch.setattr(transport.torch, "device", lambda _: "cpu")
    monkeypatch.setattr(transport.torch, "zeros", lambda *a, **k: None)

    def new_group(ranks, warm, label):
        created.append(tuple(ranks))
        backend = SimpleNamespace(get_hccl_comm_name=lambda lane: f"team-{lane}")
        return SimpleNamespace(ranks=tuple(ranks), _get_backend=lambda device: backend)

    monkeypatch.setattr(transport, "_create_and_warm_group", new_group)
    groups = transport.DomainGroups.create()
    domain, lane = divmod(rank, transport.DOMAIN_SIZE)

    assert created == expected
    assert groups.ep_size == ep_size
    assert groups.island.ranks == expected[domain]
    assert groups.link.ranks == expected[ep_size // transport.DOMAIN_SIZE + lane]


@pytest.mark.parametrize("ep_size", [1, 3, 6, 10])
def test_unsupported_ep_size_rejected_before_group_creation(monkeypatch, ep_size):
    monkeypatch.setattr(transport, "get_ep_group", lambda: SimpleNamespace(ranks=range(ep_size)))

    def unexpected_group_creation(*args, **kwargs):
        pytest.fail("unsupported topology must not create collective groups")

    monkeypatch.setattr(transport.dist, "new_group", unexpected_group_creation)
    with pytest.raises(ValueError, match="multiple of 4"):
        transport.DomainGroups.create()


@pytest.mark.parametrize(
    ("rows", "width", "topk", "experts"),
    [(0, 128, 8, 256), (3, 127, 8, 256), (3, 128, 17, 256), (3, 128, 8, 255)],
)
def test_invalid_packet_shape_rejected_before_buffer_allocation(rows, width, topk, experts):
    with pytest.raises(ValueError):
        transport.DomainTransport(SimpleNamespace(ep_size=8, domains=2), rows, width, topk, experts, "cpu")


@pytest.mark.parametrize("ep_size", [8, 16])
@pytest.mark.parametrize("quant_type", [QuantType.W4A4MXFP, QuantType.W4A8MXFP, QuantType.W8A8MXFP])
def test_domain_transport_checks_activation_quantization(monkeypatch, ep_size, quant_type):
    cls = ep16_dispatcher.DomainEPTokenDispatcher
    dispatcher = object.__new__(cls)
    dispatcher._domain_groups = SimpleNamespace(ep_size=ep_size)
    dispatcher._transport_logged = True
    dispatcher.global_bs = 0
    fp4 = object()
    monkeypatch.setattr(ep16_dispatcher.torch_npu, "float4_e2m1fn_x2", fp4, raising=False)
    options = dict(moe_expert_num=256, quant_mode=4, y_dtype=fp4 if quant_type == QuantType.W4A4MXFP else None)
    monkeypatch.setattr(cls, "get_dispatch_mc2_kwargs", lambda self, item: options)
    monkeypatch.setattr(ep16_dispatcher.TokenDispatcherWithMC2, "token_dispatch", lambda self, item: "flat")
    item = SimpleNamespace(
        hidden_states=torch.empty((3, 128), dtype=torch.bfloat16),
        topk_ids=torch.zeros((3, 8), dtype=torch.int32),
        routing=SimpleNamespace(global_redundant_expert_num=0),
    )

    def domain(*args):
        raise RuntimeError("domain dispatch selected")

    monkeypatch.setattr(ep16_dispatcher, "DomainTransport", domain)
    if quant_type == QuantType.W4A4MXFP:
        with pytest.raises(RuntimeError, match="domain dispatch selected"):
            dispatcher.token_dispatch(item)
    else:
        assert dispatcher.token_dispatch(item) == "flat"
