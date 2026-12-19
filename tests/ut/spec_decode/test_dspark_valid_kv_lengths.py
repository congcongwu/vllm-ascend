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


def _history_spec():
    spec = _spec([22666, 99999])
    spec._defer_draft_lens = True
    spec.num_query_per_req = 7
    spec.speculative_config = SimpleNamespace(
        enforce_eager=False, disable_padded_drafter_batch=False, use_eagle=lambda: False
    )
    spec.block_tables = SimpleNamespace(kernel_block_sizes=[128])
    spec._group_causal = {0: False}
    builder = mla.AscendMLAMetadataBuilder.__new__(mla.AscendMLAMetadataBuilder)
    builder.flashmla_state = None
    builder.use_dcp = False
    builder.reorder_batch_threshold = 8
    names = [f"draft.{i}" for i in range(5)]
    spec.attn_groups = [[SimpleNamespace(layer_names=names, get_metadata_builder=lambda _: builder)]]
    impls = {
        name: SimpleNamespace(draft_history_window=2048, fa_quant_layer=False, enable_kv_nz=False, use_pcp=False)
        for name in names
    }
    return spec, builder, impls


@pytest.mark.parametrize("case", ["eager", "disabled", "mixed", "causal", "dcp", "pcp", "nz", "quant", "flashmla"])
def test_graph_window_fallback_leaves_other_builders_untouched(case):
    spec, builder, impls = _history_spec()
    if case == "eager":
        spec.speculative_config.enforce_eager = True
    elif case == "disabled":
        for impl in impls.values():
            impl.draft_history_window = 0
    elif case == "mixed":
        impls["draft.2"].draft_history_window = 1024
    elif case == "causal":
        spec._group_causal = True
    elif case == "dcp":
        spec._defer_draft_lens = False
    elif case == "pcp":
        impls["draft.0"].use_pcp = True
    elif case == "nz":
        impls["draft.0"].enable_kv_nz = True
    elif case == "quant":
        impls["draft.2"].fa_quant_layer = True
    else:
        builder.flashmla_state = object()
    spec._configure_history_graphs(impls)
    assert spec._history_graphs is None
    assert builder.draft_history_graph is None
    assert spec._history_requires_eager == (case not in ("disabled", "eager"))


def _decode(table, lengths):
    return mla.AscendMLADecodeMetadata(
        input_positions=torch.arange(14),
        block_table=table,
        seq_lens=torch.tensor(lengths),
        max_seq_lens=max(lengths, default=0),
        seq_lens_list=lengths,
        actual_seq_lengths_q=[7, 14],
    )


def test_capture_records_static_fia_inputs_without_recording_window_writes(monkeypatch):
    spec, builder, impls = _history_spec()
    spec._configure_history_graphs(impls)
    decode = _decode(torch.zeros((2, 256), dtype=torch.int32), [7, 7])
    builder.draft_history_graph.bind(decode, capture=True)
    metadata = SimpleNamespace(decode=decode, causal=False, attn_state=mla.AscendAttentionState.ChunkedPrefill)
    impl = mla.AscendMLAImpl.__new__(mla.AscendMLAImpl)
    impl.num_heads = impl.num_heads_padded = impl.num_kv_heads = 1
    impl.kv_lora_rank = impl.qk_rope_head_dim = 4
    impl.enable_kv_nz = impl.fa_quant_layer = impl.use_dcp = False
    impl.head_padding = 0
    impl.scale = 1.0
    impl.speculative_config = spec.speculative_config
    impl._v_up_proj = lambda x: x
    impl.draft_history_window = 2048
    inputs = mla.DecodeMLAPreprocessResult(*(torch.zeros(n, 1, 4) for n in (14, 14, 128, 128)))
    ctx = SimpleNamespace(capturing=True, is_draft_model=True, is_draft_model_prefill=False)
    params = SimpleNamespace(attn_params={14: []}, handles={14: []}, events={14: []}, workspaces={14: object()})
    monkeypatch.setattr(mla, "_EXTRA_CTX", ctx)
    monkeypatch.setattr(mla, "get_draft_graph_params", lambda: params)
    monkeypatch.setattr(mla, "weak_ref_tensors", lambda x: x)
    monkeypatch.setattr(mla, "record_attention_compute_start", MagicMock())
    monkeypatch.setattr(mla, "restrict_draft_history", MagicMock(side_effect=AssertionError("eager window in capture")))
    monkeypatch.setattr(mla.torch_npu, "npu", MagicMock())
    for name in ("ExternalEvent", "graph_task_group_begin", "graph_task_group_end"):
        monkeypatch.setattr(torch.npu, name, MagicMock(), raising=False)
    fia = MagicMock()
    monkeypatch.setattr(mla.torch_npu, "npu_fused_infer_attention_score_v2", fia, raising=False)
    impl._forward_decode(inputs, 128, metadata)
    assert params.attn_params[14][0][7] is fia.out.call_args.kwargs["atten_mask"] is decode.draft_graph_mask
    assert params.attn_params[14][0][10] is fia.out.call_args.kwargs["block_table"] is decode.block_table
    assert fia.out.call_args.kwargs["actual_seq_kvlen"] == [2182, 2182]
    decode.draft_graph_mask = None
    with pytest.raises(ValueError, match="preallocated"):
        impl._forward_decode(inputs, 128, metadata)


def test_graph_replay_uses_one_transfer_and_one_window_for_five_fia_updates(monkeypatch):
    spec, builder, impls = _history_spec()
    spec._configure_history_graphs(impls)
    assert spec.supports_decode_metadata_update is False
    table = torch.arange(512, dtype=torch.int32).reshape(2, 256)
    dummy = _decode(table, [32768, 32768])
    builder.build = MagicMock(return_value=SimpleNamespace(decode=dummy, causal=False, num_prefills=0))
    common = SimpleNamespace(num_reqs=2, num_actual_tokens=14, max_query_len=7, attn_state=None)
    builder.build_for_cudagraph_capture(common)
    assert dummy.block_table.shape == (2, 18)
    assert dummy.draft_graph_mask.shape == (2, 1, 7, 2304)

    event = _mock_d2h(monkeypatch)
    spec.input_batch = SimpleNamespace(num_reqs=1)
    spec.vllm_config = SimpleNamespace(parallel_config=object())
    monkeypatch.setattr(AscendDSparkSpeculator, "attn_vllm_config", property(lambda self: self.vllm_config))
    monkeypatch.setattr(speculator_module, "build_attn_metadata_wrapper", nullcontext)
    factory = MagicMock(return_value=nullcontext())
    monkeypatch.setattr(speculator_module, "build_attn_metadata_factory", factory)
    decode = _decode(table, [])
    decode.actual_seq_lengths_q = [7, 7]
    metadata = {key: SimpleNamespace(decode=decode) for key in impls}
    parent = MagicMock(return_value=metadata)
    monkeypatch.setattr(DSparkSpeculator, "_build_attn_metadata", parent)
    desc = BatchExecutionDescriptor(cg_mode=CUDAGraphMode.FULL, num_tokens=14, num_reqs=2)
    bound = torch.tensor([99999])
    spec._build_attn_metadata(1, desc, np.array([0, 7]), bound, 7, False)
    decode.deferred_draft_lens = factory.call_args.kwargs["deferred_draft_lens"]
    event.record.assert_called_once()
    prepared = spec.build_draft_attn_metadatas(2, bound)
    parent.assert_called_once()
    event.synchronize.assert_not_called()
    with pytest.raises(RuntimeError, match="fresh FULL"):
        spec.build_draft_attn_metadatas(2, bound)

    # Use the real MLA update loop. The graph has already been submitted and
    # each layer's wait is released only after its own FIA task update.
    monkeypatch.setattr(mla, "_EXTRA_CTX", SimpleNamespace(is_draft_model=True, is_draft_model_prefill=False))
    monkeypatch.setattr(torch.npu, "stream", lambda _: nullcontext())
    monkeypatch.setattr(torch.npu, "graph_task_update_begin", MagicMock(), raising=False)
    monkeypatch.setattr(torch.npu, "graph_task_update_end", MagicMock(), raising=False)
    fia = MagicMock()
    monkeypatch.setattr(mla.torch_npu, "npu_fused_infer_attention_score_v2", fia, raising=False)
    param = (None,) * 7 + (dummy.draft_graph_mask, 0, 1.0, dummy.block_table, 128) + (None,) * 6
    events = [MagicMock() for _ in impls]
    params = SimpleNamespace(
        attn_params={14: [param] * 5}, handles={14: list(range(5))}, events={14: events}, workspaces={}
    )
    monkeypatch.setattr(mla, "get_draft_graph_params", lambda: params)
    graph = builder.draft_history_graph
    graph.bind = MagicMock(wraps=graph.bind)
    stream = object()
    mla.AscendMLAImpl.update_graph_params(
        stream, None, 14, speculative_config=spec.speculative_config, draft_attn_metadatas=prepared
    )
    graph.bind.assert_called_once_with(decode, capture=False)
    event.synchronize.assert_called_once()
    assert fia.out.call_count == 5
    for call, ready in zip(fia.out.call_args_list, events):
        ready.record.assert_called_once_with(stream)
        assert call.kwargs["actual_seq_kvlen"] == [2058, 0]
        assert call.kwargs["actual_seq_qlen"] == [7, 14]
        assert call.kwargs["block_table"] is dummy.block_table
        assert call.kwargs["atten_mask"] is dummy.draft_graph_mask
    assert dummy.block_table[0, 0] == 161
    assert dummy.draft_graph_mask[0, :, :, :3].all()
    assert not dummy.draft_graph_mask[0, :, :, 3:].any()
    assert not dummy.draft_graph_mask[1].any()
    assert not dummy.block_table[1].any()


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
