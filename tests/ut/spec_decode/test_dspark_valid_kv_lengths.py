# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""FIA's valid-length list must not include unwritten DSpark lookahead slots."""

from contextlib import contextmanager, nullcontext
from types import SimpleNamespace
from unittest.mock import MagicMock

import numpy as np
import pytest
import torch
from vllm.config.compilation import CUDAGraphMode
from vllm.v1.worker.gpu.cudagraph_utils import BatchExecutionDescriptor
from vllm.v1.worker.gpu.spec_decode.dspark.speculator import DSparkSpeculator

import vllm_ascend.worker.v2.spec_decode.dspark.speculator as speculator_module
from vllm_ascend.attention import utils as attention_utils
from vllm_ascend.attention.mla_v1 import AscendMLABackend
from vllm_ascend.attention.utils import DeferredDraftSeqLens
from vllm_ascend.worker.v2.spec_decode.dspark.speculator import AscendDSparkSpeculator


def _spec(lengths, *, architecture="MLA", use_dcp=False):
    spec = AscendDSparkSpeculator.__new__(AscendDSparkSpeculator)
    spec.attn_architecture = architecture
    spec.attn_backends = {"draft.0": AscendMLABackend}
    spec.use_flashmla = False
    spec.use_dcp = use_dcp
    spec.input_buffers = SimpleNamespace(seq_lens=torch.tensor(lengths, dtype=torch.int32), positions=object())
    spec.target_input_buffers = SimpleNamespace(seq_lens_cpu=torch.tensor([99999], dtype=torch.int32))
    # vLLM main exposes max_model_len as a read-only view of vllm_config.
    spec.vllm_config = SimpleNamespace(model_config=SimpleNamespace(max_model_len=131072))
    return spec


@pytest.mark.parametrize("use_dcp", [False, True])
@pytest.mark.parametrize("length,padded", [(73, 1), (22666, 2), (81, 4), (22667, 4)])
def test_exact_valid_lengths_ignore_target_upper_bound(length, padded, use_dcp):
    # The observed target upper bound + width overstated the draft by 1 or 8.
    spec = _spec([length, 99999, 99999, 99999], use_dcp=use_dcp)
    actual, prefilling = spec._prepare_draft_dcp_metadata_inputs(1, padded, 8)
    assert actual is not None
    assert actual.device.type == "cpu"
    assert actual.dtype == torch.int32
    assert actual.tolist() == [length] + [0] * (padded - 1)
    assert not prefilling.any()
    assert spec.input_buffers.seq_lens.tolist() == [length, 99999, 99999, 99999]


@pytest.mark.parametrize("use_dcp", [False, True])
def test_exact_lengths_refresh_after_rejection(use_dcp):
    spec = _spec([22666, 19051, 99999, 99999], use_dcp=use_dcp)
    first, _ = spec._prepare_draft_dcp_metadata_inputs(2, 4, 8)
    spec.input_buffers.seq_lens[:2].copy_(torch.tensor([22667, 19059]))
    second, _ = spec._prepare_draft_dcp_metadata_inputs(2, 4, 8)
    assert first is not None and second is not None
    assert first.tolist() == [22666, 19051, 0, 0]
    assert second.tolist() == [22667, 19059, 0, 0]


@pytest.mark.parametrize("use_dcp", [False, True])
def test_padded_idle_has_zero_valid_lengths(use_dcp):
    actual, prefilling = _spec([99999] * 4, use_dcp=use_dcp)._prepare_draft_dcp_metadata_inputs(0, 4, 8)
    assert actual is not None
    assert actual.tolist() == [0] * 4
    assert not prefilling.any()


@pytest.mark.parametrize("architecture", ["GQA", "SFA", None])
def test_non_mla_unchanged(architecture):
    actual, prefilling = _spec([73], architecture=architecture)._prepare_draft_dcp_metadata_inputs(1, 2, 8)
    assert actual is None
    assert not prefilling.any()


@pytest.mark.parametrize("architecture", ["MLA", "GQA"])
def test_dcp_does_not_add_query_width_to_stale_target_lengths(architecture):
    spec = _spec([73, 99999], architecture=architecture, use_dcp=True)
    actual, _ = spec._prepare_draft_dcp_metadata_inputs(1, 2, 8)
    assert actual.tolist() == [73, 0]
    assert spec.target_input_buffers.seq_lens_cpu.tolist() == [99999]


@pytest.mark.parametrize("entrypoint", ["regular", "ACL_update"])
@pytest.mark.parametrize("use_dcp", [False, True])
def test_regular_and_graph_metadata_get_same_exact_cpu_view(monkeypatch, entrypoint, use_dcp):
    spec = _spec([22666, 99999, 99999, 99999], use_dcp=use_dcp)
    spec.num_query_per_req = 8
    spec.arange_np = np.arange(5, dtype=np.int32)
    spec.input_batch = SimpleNamespace(num_reqs=1)
    spec._group_causal = False
    spec.vllm_config = SimpleNamespace(parallel_config=object())
    monkeypatch.setattr(AscendDSparkSpeculator, "attn_vllm_config", property(lambda self: self.vllm_config))
    decode = SimpleNamespace(
        actual_seq_lengths_q=[8],
        seq_lens_list=[22666, 0, 0, 0, 0],
        seq_lens=torch.tensor([22666, 0, 0, 0, 0], dtype=torch.int32),
        block_table=torch.zeros(5, 1, dtype=torch.int32),
    )
    metadata = {"draft.0": SimpleNamespace(decode=decode)}
    monkeypatch.setattr(DSparkSpeculator, "_build_attn_metadata", MagicMock(return_value=metadata))
    monkeypatch.setattr(speculator_module, "build_attn_metadata_wrapper", nullcontext)
    supplied = []
    prepare = MagicMock(wraps=spec._prepare_draft_dcp_metadata_inputs)
    monkeypatch.setattr(spec, "_prepare_draft_dcp_metadata_inputs", prepare)

    @contextmanager
    def factory(*args, **kwargs):
        supplied.append(kwargs["seq_lens_cpu"])
        yield

    monkeypatch.setattr(speculator_module, "build_attn_metadata_factory", factory)
    # The upstream parent still adds width to this optimistic value. The
    # Ascend factory must supply the independent, exact draft-length view.
    upper_bound = torch.tensor([22666], dtype=torch.int32)
    if entrypoint == "ACL_update":
        result = spec.build_draft_attn_metadatas(4, upper_bound)[0]
    else:
        result = spec._build_uniform_attn_metadata(
            num_reqs=1,
            batch_desc=BatchExecutionDescriptor(cg_mode=CUDAGraphMode.FULL, num_tokens=32, num_reqs=4),
            num_query_per_req=8,
            seq_lens_cpu_upper_bound=upper_bound,
            step=8,
            causal=False,
        )
    assert result is metadata
    assert any(value is not None and value.tolist() == [22666, 0, 0, 0] for value in supplied)
    assert all(value is None or value.tolist() == [22666, 0, 0, 0] for value in supplied)
    prepare.assert_called_once_with(1, 4, 8)
    assert upper_bound.tolist() == [22666]
    assert decode.actual_seq_lengths_q == [8, 16, 24, 32]


def _mock_d2h(monkeypatch):
    """Use CPU storage and a controllable event in place of NPU DMA."""
    event = MagicMock()
    zeros = torch.zeros

    def allocate(*args, **kwargs):
        kwargs.pop("pin_memory", None)
        return zeros(*args, **kwargs)

    monkeypatch.setattr(torch, "zeros", allocate)
    monkeypatch.setattr(torch.npu, "Event", lambda: event)
    return event


def test_deferred_lengths_do_not_reuse_previous_step_or_copy_inactive_rows(monkeypatch):
    event = _mock_d2h(monkeypatch)
    log = MagicMock()
    monkeypatch.setattr(attention_utils, "logger", log)
    lengths = torch.tensor([110, 98, 99999], dtype=torch.int32)
    first = DeferredDraftSeqLens(lengths, 2, 3)
    lengths[0] = 112
    second = DeferredDraftSeqLens(lengths, 1, 3)
    event.synchronize.assert_not_called()
    assert first.resolve() == [110, 98, 0]
    assert first.resolve(at_attention=True) == [110, 98, 0]
    log.info_once.assert_called_once_with("DSpark deferred KV lengths: first_consumer=%s", "metadata", scope="process")
    assert second.resolve() == [112, 0, 0]
    assert first.resolve() == [110, 98, 0]
    assert event.synchronize.call_count == 2


@pytest.mark.parametrize("arch", ["Glm5DSparkForCausalLM", "DSparkDraftModel", "Qwen3DSparkModel"])
@pytest.mark.parametrize("parallel", ["none", "pcp", "dcp"])
def test_defer_only_for_glm_native_mla(arch, parallel):
    spec = SimpleNamespace(
        vllm_config=SimpleNamespace(
            model_config=SimpleNamespace(hf_text_config=SimpleNamespace(model_type="glm_moe_dsa"))
        ),
        draft_model_config=SimpleNamespace(hf_config=SimpleNamespace(architectures=[arch])),
        use_dcp=parallel == "dcp",
        _target_pcp=parallel == "pcp",
        attn_backends={"draft": AscendMLABackend},
        use_a3_mla_sink=False,
        use_flashmla=False,
    )
    AscendDSparkSpeculator._configure_deferred_draft_lens(spec)
    assert spec._defer_draft_lens == (parallel == "none")
    spec.attn_backends["other"] = object
    AscendDSparkSpeculator._configure_deferred_draft_lens(spec)
    assert not spec._defer_draft_lens


def test_history_provider_updates_padded_table_and_mask_once_per_group(monkeypatch):
    from vllm_ascend.attention.dspark_history_window import DraftHistoryGraph
    from vllm_ascend.attention.mla_v1 import AscendMLADecodeMetadata, MLAParamProvider

    event = _mock_d2h(monkeypatch)
    graph = DraftHistoryGraph(2048, 7, 128)
    table = torch.arange(512, dtype=torch.int32).view(2, 256)
    graph.bind(SimpleNamespace(block_table=table, actual_seq_lengths_q=[7, 14]), capture=True)
    decode = AscendMLADecodeMetadata.__new__(AscendMLADecodeMetadata)
    decode.block_table = table
    decode.actual_seq_lengths_q = [7, 14]
    decode.pending_draft_graph = graph
    decode.deferred_draft_lens = DeferredDraftSeqLens(torch.tensor([22666, 99999], dtype=torch.int32), 1, 2)
    event.synchronize.assert_not_called()
    for name in ("a", "b"):
        params = MLAParamProvider(name, is_draft_model=True).resolve({name: SimpleNamespace(decode=decode)})
        assert params["actual_seq_kvlen"] == [2058, 0]
        assert params["block_table"] is graph.buffers[2][0]
        assert params["block_table"][0, 0] == 161
        assert params["atten_mask"] is graph.buffers[2][1]
        assert params["atten_mask"].sum() == 21
    event.synchronize.assert_called_once()


def test_history_replay_waits_on_producers_before_launch_but_resolves_after(monkeypatch):
    from vllm_ascend.worker.v2.spec_decode.dflash.aclgraph import (
        DFlashAclGraphManager,
        DFlashCudaGraphManager,
        UpdatableGraph,
    )

    calls = []
    manager = DFlashAclGraphManager.__new__(DFlashAclGraphManager)
    graph = MagicMock(spec=UpdatableGraph)
    graph.resolve_tasks.side_effect = lambda source: calls.append("resolve")
    graph.update.side_effect = lambda *args: calls.append("update")
    manager.graphs = {"desc": graph}
    manager.speculator = SimpleNamespace(_history_graphs={"a": object()})
    manager.update_stream = SimpleNamespace(wait_stream=lambda src: calls.append("wait"))
    monkeypatch.setattr(torch.npu, "current_stream", lambda: object())
    monkeypatch.setattr(torch.npu, "stream", lambda stream: nullcontext())
    monkeypatch.setattr(DFlashCudaGraphManager, "run_fullgraph", lambda self, desc: calls.append("replay"))
    manager._updatable_graph_replay("desc", [{}])
    assert calls == ["wait", "replay", "resolve", "update"]
