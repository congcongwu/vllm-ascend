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

import vllm_ascend.attention.mla_v1 as mla
import vllm_ascend.attention.utils as attention_utils
import vllm_ascend.worker.v2.spec_decode.dspark.speculator as speculator_module
from vllm_ascend.attention.utils import DeferredDraftSeqLens
from vllm_ascend.worker.v2.spec_decode.dspark.speculator import AscendDSparkSpeculator


def _spec(lengths, *, architecture="MLA", use_dcp=False):
    spec = AscendDSparkSpeculator.__new__(AscendDSparkSpeculator)
    spec.attn_architecture = architecture
    spec.use_dcp = use_dcp
    spec.input_buffers = SimpleNamespace(seq_lens=torch.tensor(lengths, dtype=torch.int32), positions=object())
    spec.target_input_buffers = SimpleNamespace(seq_lens_cpu=torch.tensor([99999], dtype=torch.int32))
    spec.max_model_len = 131072
    return spec


@pytest.mark.parametrize("length,padded", [(73, 1), (22666, 2), (81, 4), (22667, 4)])
def test_exact_valid_lengths_ignore_target_upper_bound(length, padded):
    # The observed target upper bound + width overstated the draft by 1 or 8.
    spec = _spec([length, 99999, 99999, 99999])
    actual, prefilling = spec._prepare_draft_dcp_metadata_inputs(1, padded, 8)
    assert actual is not None
    assert actual.device.type == "cpu"
    assert actual.dtype == torch.int32
    assert actual.tolist() == [length] + [0] * (padded - 1)
    assert not prefilling.any()
    assert spec.input_buffers.seq_lens.tolist() == [length, 99999, 99999, 99999]


def test_exact_lengths_refresh_after_rejection():
    spec = _spec([22666, 19051, 99999, 99999])
    first, _ = spec._prepare_draft_dcp_metadata_inputs(2, 4, 8)
    spec.input_buffers.seq_lens[:2].copy_(torch.tensor([22667, 19059]))
    second, _ = spec._prepare_draft_dcp_metadata_inputs(2, 4, 8)
    assert first is not None and second is not None
    assert first.tolist() == [22666, 19051, 0, 0]
    assert second.tolist() == [22667, 19059, 0, 0]


def test_padded_idle_has_zero_valid_lengths():
    actual, prefilling = _spec([99999] * 4)._prepare_draft_dcp_metadata_inputs(0, 4, 8)
    assert actual is not None
    assert actual.tolist() == [0] * 4
    assert not prefilling.any()


@pytest.mark.parametrize("architecture", ["GQA", "SFA", None])
def test_non_mla_unchanged(architecture):
    actual, prefilling = _spec([73], architecture=architecture)._prepare_draft_dcp_metadata_inputs(1, 2, 8)
    assert actual is None
    assert not prefilling.any()


def test_dcp_existing_delegate():
    spec = _spec([73], use_dcp=True)
    expected = torch.tensor([73, 0], dtype=torch.int32)
    spec.dcp_manager = SimpleNamespace(prepare_draft_dcp_metadata_inputs=MagicMock(return_value=(expected, object())))
    result = spec._prepare_draft_dcp_metadata_inputs(1, 2, 8)
    assert result[0] is expected
    assert spec.dcp_manager.prepare_draft_dcp_metadata_inputs.call_args.kwargs["target_seq_lens_cpu"] is (
        spec.target_input_buffers.seq_lens_cpu
    )


def _set_draft_attention(monkeypatch, spec, architecture, *, target="glm_moe_dsa", pcp=False, mixed=False, gqa=False):
    spec.replicated_pcp = pcp
    spec.draft_model_config = SimpleNamespace(hf_config=SimpleNamespace(architectures=[architecture]))
    spec.vllm_config = SimpleNamespace(
        cache_config=SimpleNamespace(block_size=128),
        model_config=SimpleNamespace(hf_text_config=SimpleNamespace(model_type=target)),
        parallel_config=object(),
    )
    spec.draft_attn_layer_names = set()
    spec._context_slot_mappings = torch.zeros(1, dtype=torch.int32)
    backend = speculator_module.AscendAttentionBackend if gqa else mla.AscendMLABackend
    spec.attn_groups = [[SimpleNamespace(backend=backend)]]
    if mixed:
        spec.attn_groups.append([SimpleNamespace(backend=speculator_module.AscendAttentionBackend)])
    monkeypatch.setattr(AscendDSparkSpeculator, "attn_vllm_config", property(lambda self: self.vllm_config))
    monkeypatch.setattr(DSparkSpeculator, "set_attn", MagicMock())
    monkeypatch.setattr(speculator_module, "set_current_vllm_config", lambda _: nullcontext())
    monkeypatch.setattr(speculator_module, "_get_graph_update_backend", lambda _: backend)
    monkeypatch.setattr(speculator_module.dflash_speculator, "prepare_dflash_inputs", MagicMock())
    spec.set_attn(None, SimpleNamespace(kv_cache_groups=[]), None, None, None)


@pytest.mark.parametrize(
    "architecture,options,expected",
    [
        ("Glm5DSparkForCausalLM", {"target": None}, True),
        ("DSparkDraftModel", {}, True),
        ("Qwen3DSparkModel", {}, True),
        ("OtherDraft", {}, False),
        ("DSparkDraftModel", {"target": "kimi_k3"}, False),
        ("Qwen3DSparkModel", {"target": "qwen3"}, False),
        ("DSparkDraftModel", {"gqa": True}, False),
        ("DSparkDraftModel", {"pcp": True}, False),
        ("DSparkDraftModel", {"mixed": True}, False),
    ],
)
def test_defer_only_native_glm_draft_without_context_parallelism(monkeypatch, architecture, options, expected):
    spec = _spec([110])
    _set_draft_attention(monkeypatch, spec, architecture, **options)
    assert spec._defer_draft_lens is expected


def test_generic_glm_draft_keeps_dcp_synchronous(monkeypatch):
    spec = _spec([110], use_dcp=True)
    _set_draft_attention(monkeypatch, spec, "DSparkDraftModel")
    assert not spec._defer_draft_lens


@pytest.mark.parametrize("entrypoint", ["regular", "ACL_update"])
def test_regular_and_graph_metadata_get_same_exact_cpu_view(monkeypatch, entrypoint):
    spec = _spec([22666, 99999, 99999, 99999])
    _set_draft_attention(monkeypatch, spec, "Qwen3DSparkModel")
    spec.num_query_per_req = 8
    spec.arange_np = np.arange(5, dtype=np.int32)
    spec.input_batch = SimpleNamespace(num_reqs=1)
    spec._group_causal = False
    decode = SimpleNamespace(actual_seq_lengths_q=[8])
    metadata = {"draft.0": SimpleNamespace(decode=decode)}
    monkeypatch.setattr(DSparkSpeculator, "_build_attn_metadata", MagicMock(return_value=metadata))
    monkeypatch.setattr(speculator_module, "build_attn_metadata_wrapper", nullcontext)
    supplied = []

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
    assert supplied and all(value is not None and value.tolist() == [22666, 0, 0, 0] for value in supplied)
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


# 22666 - (161 whole pages * 128 rows) leaves 2058 rows including a masked prefix of three.
@pytest.mark.parametrize("length,expected_kv", [(110, 110), (22666, 2058)])
def test_eager_glm_waits_once_at_first_fia_after_metadata_build(monkeypatch, length, expected_kv):
    event = _mock_d2h(monkeypatch)
    monkeypatch.setattr(attention_utils, "is_pd_decode_recompute_scheduler_enabled", lambda: False)
    spec = _spec([length, 99999])
    _set_draft_attention(monkeypatch, spec, "DSparkDraftModel")
    log = MagicMock()
    monkeypatch.setattr(attention_utils, "logger", log)
    spec.arange_np = np.arange(3, dtype=np.int32)
    spec.input_buffers.positions = torch.arange(7)
    spec.input_buffers.query_start_loc = torch.tensor([0, 7], dtype=torch.int32)
    spec.block_tables = SimpleNamespace(
        cp_size=1,
        input_block_tables=[torch.zeros((1, 256), dtype=torch.int32)],
        slot_mappings=torch.arange(7).view(1, 7),
    )
    spec.draft_max_seq_len = spec.max_model_len
    spec.draft_is_prefilling = torch.zeros(2, dtype=torch.bool)
    spec.kv_cache_config = SimpleNamespace(kv_cache_groups=[None])
    builder = mla.AscendMLAMetadataBuilder.__new__(mla.AscendMLAMetadataBuilder)
    builder.use_pcp = builder.use_dcp = builder.use_mla_rope = False
    builder.flashmla_state = builder.nope_zero_rope_cache = None
    builder.decode_threshold = 8
    builder.metadata_cls = mla.AscendMLAMetadata
    builder.model_config = SimpleNamespace(get_head_size=lambda: 4)
    builder.attn_mask_builder = SimpleNamespace(get_splitfuse_attn_mask=lambda: None)
    group = SimpleNamespace(layer_names=[f"draft.{i}" for i in range(5)], get_metadata_builder=lambda _: builder)
    spec.attn_groups = [[group]]

    metadata = spec._build_uniform_attn_metadata(
        num_reqs=1,
        batch_desc=BatchExecutionDescriptor(cg_mode=CUDAGraphMode.NONE, num_tokens=7, num_reqs=1),
        num_query_per_req=7,
        seq_lens_cpu_upper_bound=torch.tensor([length + 5], dtype=torch.int32),
        step=7,
        causal=False,
    )
    event.record.assert_called_once()
    event.synchronize.assert_not_called()
    decode = metadata["draft.0"].decode
    assert decode.seq_lens_list == []
    assert decode.max_seq_lens == 0
    assert decode.actual_seq_lengths_q == [7]
    # Poison the pending host copy. Only completion publishes the real result.
    decode.seq_lens.fill_(-1)
    event.synchronize.side_effect = lambda: decode.seq_lens.fill_(length)

    impl = mla.AscendMLAImpl.__new__(mla.AscendMLAImpl)
    impl.num_heads = impl.num_heads_padded = impl.num_kv_heads = 1
    impl.kv_lora_rank = impl.qk_rope_head_dim = 4
    impl.enable_kv_nz = impl.fa_quant_layer = False
    impl.use_dcp = False
    impl.head_padding = 0
    impl.scale = 1.0
    impl.speculative_config = object()
    impl._v_up_proj = lambda x: x
    impl.draft_history_window = 2048
    inputs = mla.DecodeMLAPreprocessResult(
        torch.zeros(7, 1, 4), torch.zeros(7, 1, 4), torch.zeros(128, 1, 4), torch.zeros(128, 1, 4)
    )
    monkeypatch.setattr(mla, "_EXTRA_CTX", SimpleNamespace(capturing=False, is_draft_model=False))
    fia = MagicMock(return_value=(inputs.ql_nope, None))
    monkeypatch.setattr(mla.torch_npu, "npu_fused_infer_attention_score_v2", fia, raising=False)
    for name in group.layer_names:
        impl._forward_decode(inputs, 128, metadata[name])
        assert fia.call_args.kwargs["actual_seq_kvlen"] == [expected_kv]
        assert decode.max_seq_lens == length
    assert fia.call_count == 5
    first = fia.call_args_list[0].kwargs
    if length == 22666:
        assert first["atten_mask"] is not None
        assert first["block_table"] is not decode.block_table
        assert decode.seq_lens_list == [length]
    for call in fia.call_args_list[1:]:
        for key in ("atten_mask", "block_table", "actual_seq_kvlen"):
            assert call.kwargs[key] is first[key]
    event.synchronize.assert_called_once()
    log.info_once.assert_called_once_with("DSpark deferred KV lengths: first_consumer=%s", "eager_mla", scope="process")
