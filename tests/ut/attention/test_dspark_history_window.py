# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""Exact draft-block history selection; CPU reference also checks normalization."""

import importlib.util
from pathlib import Path

import pytest
import torch


@pytest.fixture
def window_module():
    path = Path(__file__).parents[3] / "vllm_ascend/attention/dspark_history_window.py"
    spec = importlib.util.spec_from_file_location("dspark_history_window", path)
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


@pytest.fixture
def select(window_module):
    return window_module.restrict_draft_history


@pytest.mark.parametrize("history", [0, 1, 127, 128, 2047, 2048, 2049, 2175, 2176, 8193, 131072, 131179])
def test_exact_history_and_entire_current_block(select, history):
    bs, q = 128, 7
    n = history + q
    table = torch.arange((n + bs - 1) // bs, dtype=torch.int32).flip(0).unsqueeze(0)
    original = table.clone()
    kwargs = dict(
        block_table=table,
        block_size=bs,
        actual_seq_kvlen=[n],
        actual_seq_qlen=[q],
        input_layout="TND_NTD",
        sparse_mode=0,
        atten_mask=None,
    )
    actual = select(kwargs, 2048)
    first = max(0, history - 2048)
    assert torch.equal(table, original)
    for j in range(q):
        length = actual["actual_seq_kvlen"][0]
        mask = actual["atten_mask"]
        visible = torch.ones(length, dtype=torch.bool) if mask is None else ~mask[0, 0, j, :length]
        rows = actual["block_table"][0].long().repeat_interleave(bs) * bs
        rows += torch.arange(rows.numel()) % bs
        expected = table[0].long().repeat_interleave(bs) * bs + torch.arange(table.numel() * bs) % bs
        assert torch.equal(rows[:length][visible], expected[first:n])
        assert visible.sum().item() == min(history, 2048) + q
    assert actual["sparse_mode"] == 0


def test_mixed_lengths_exclude_poison_and_renormalize(select):
    lengths, q, bs = [2175 + 7, 31 + 7], 7, 128
    table = torch.arange(36, dtype=torch.int32).view(2, 18).flip(1)
    kwargs = dict(
        block_table=table,
        block_size=bs,
        actual_seq_kvlen=lengths,
        actual_seq_qlen=[7, 14],
        input_layout="TND_NTD",
        sparse_mode=0,
        atten_mask=None,
    )
    actual = select(kwargs, 2048)
    for i, n in enumerate(lengths):
        start = max(0, n - q - 2048)
        page_start = start // bs * bs
        values = torch.arange(n, dtype=torch.float64)
        values[:start] = 1e9
        scores = torch.zeros(q, n - page_start, dtype=torch.float64)
        mask = actual["atten_mask"][i, 0, :, : n - page_start]
        scores.masked_fill_(mask, float("-inf"))
        probability = scores.softmax(-1)
        assert torch.allclose(probability.sum(-1), torch.ones(q, dtype=torch.float64))
        output = probability @ values[page_start:]
        assert torch.allclose(output, values[start:].mean().expand(q))


def test_disabled_is_identity(select):
    kwargs = {"arbitrary": object()}
    assert select(kwargs, 0) is kwargs


def test_inactive_padded_request_keeps_zero_length(select):
    table = torch.arange(70, dtype=torch.int32).reshape(2, 35)
    kwargs = dict(
        block_table=table,
        block_size=128,
        actual_seq_kvlen=[0, 4206],
        actual_seq_qlen=[7, 14],
        input_layout="TND_NTD",
        sparse_mode=0,
        atten_mask=None,
    )
    actual = select(kwargs, 2048)
    assert actual["actual_seq_kvlen"][0] == 0
    assert torch.count_nonzero(actual["block_table"][0]) == 0
    assert not actual["atten_mask"][0].any()


@pytest.mark.parametrize(
    "change",
    [
        {"actual_seq_qlen": [8, 14]},
        {"actual_seq_kvlen": [3, 519]},
        {"input_layout": "BNSD"},
        {"sparse_mode": 3},
    ],
)
def test_rejects_wrong_attention_contract(select, change):
    kwargs = dict(
        block_table=torch.zeros(2, 20, dtype=torch.int32),
        block_size=128,
        actual_seq_kvlen=[2182, 519],
        actual_seq_qlen=[7, 14],
        input_layout="TND_NTD",
        sparse_mode=0,
        atten_mask=None,
    )
    with pytest.raises(ValueError):
        select({**kwargs, **change}, 2048)


def _inputs(table, lengths, width=7):
    return dict(
        block_table=table,
        block_size=128,
        actual_seq_kvlen=lengths,
        actual_seq_qlen=[width * (i + 1) for i in range(len(lengths))],
        input_layout="TND_NTD",
        sparse_mode=0,
        atten_mask=None,
    )


def test_static_window_matches_eager_across_page_boundaries_and_rejections(window_module, select):
    workspace = window_module.DraftHistoryWorkspace()
    table = torch.arange(3 * 256, dtype=torch.int32).view(3, 256).flip(1)
    original = table.clone()
    pointers = set()
    # All possible leading offsets, followed by a rollback, a short batch,
    # an entirely page-aligned batch and another step with padding.
    batches = [[22663 + i, 38, 0] for i in range(128)]
    batches.extend([[22666], [38], [22791, 0], [0, 22667, 22666]])
    for lengths in batches:
        kwargs = _inputs(table[: len(lengths)], lengths)
        expected = select(kwargs, 2048)
        result = select(kwargs, 2048, workspace=workspace, step=object())
        if expected is kwargs:
            assert result is kwargs
            continue
        assert result["actual_seq_kvlen"] == expected["actual_seq_kvlen"]
        blocks = result["block_table"]
        assert blocks.shape == (len(lengths), 18)
        assert blocks.is_contiguous()
        pages = expected["block_table"].shape[1]
        assert torch.equal(blocks[:, :pages], expected["block_table"])
        assert not blocks[:, pages:].any()
        mask = result["atten_mask"]
        if expected["atten_mask"] is None:
            assert mask is None
            continue
        assert mask.shape == (len(lengths), 1, 7, 18 * 128)
        assert mask.is_contiguous()
        assert torch.equal(mask[..., : pages * 128], expected["atten_mask"])
        assert not mask[..., pages * 128 :].any()
        pointers.add((blocks.data_ptr(), mask.data_ptr()))
    assert len(pointers) == 1
    assert torch.equal(table, original)


def test_window_refreshes_even_when_lengths_and_table_address_repeat(window_module, select):
    workspace = window_module.DraftHistoryWorkspace()
    table = torch.arange(256, dtype=torch.int32).view(1, -1)
    kwargs = _inputs(table, [22666])
    first = select(kwargs, 2048, workspace=workspace, step=object())
    assert first["block_table"][0, 0] == 161
    table[0, 161] = 42
    second = select(kwargs, 2048, workspace=workspace, step=object())
    assert second["block_table"].data_ptr() == first["block_table"].data_ptr()
    assert second["block_table"][0, 0] == 42


def test_window_grows_for_larger_batches_and_rebuilds_for_new_query_width(window_module, select):
    workspace = window_module.DraftHistoryWorkspace()
    table = torch.arange(2 * 256, dtype=torch.int32).view(2, 256)
    select(_inputs(table[:1], [22666]), 2048, workspace=workspace, step=object())
    for width in (7, 8):
        kwargs = _inputs(table, [22666, 22667], width=width)
        result = select(kwargs, 2048, workspace=workspace, step=object())
        assert result["atten_mask"].shape == (2, 1, width, 18 * 128)
        assert result["actual_seq_kvlen"] == [2058, 2059]
        assert result["block_table"][:, 0].tolist() == [161, 417]
        assert result["atten_mask"][:, 0, 0].sum(-1).tolist() == [10 - width, 11 - width]


def test_window_cache_separates_tables_windows_and_layer_arguments(window_module, select):
    workspace = window_module.DraftHistoryWorkspace()
    step = object()
    table = torch.arange(256, dtype=torch.int32).view(1, -1)
    kwargs = _inputs(table, [22666])
    first = select(kwargs, 2048, workspace=workspace, step=step)
    for layer in range(1, 5):
        result = select({**kwargs, "layer": layer}, 2048, workspace=workspace, step=step)
        assert result["layer"] == layer
        for name in ("block_table", "atten_mask", "actual_seq_kvlen"):
            assert result[name] is first[name]
    other = _inputs(table + 1, [22666])
    assert select(other, 2048, workspace=workspace, step=step)["block_table"][0, 0] == 162
    assert select(other, 1024, workspace=workspace, step=step)["block_table"][0, 0] == 170
    other["actual_seq_kvlen"][0] += 1
    assert select(other, 1024, workspace=workspace, step=step)["actual_seq_kvlen"] == [1035]
    assert select(other, 0, workspace=workspace, step=step) is other


def test_window_does_not_reuse_buffers_across_groups_or_invalid_batches(window_module, select):
    workspace = window_module.DraftHistoryWorkspace()
    other = window_module.DraftHistoryWorkspace()
    kwargs = _inputs(torch.arange(256, dtype=torch.int32).view(1, -1), [22666])
    step = object()
    first = select(kwargs, 2048, workspace=workspace, step=step)
    second = select(kwargs, 2048, workspace=other, step=step)
    assert first["block_table"].data_ptr() != second["block_table"].data_ptr()
    assert first["atten_mask"].data_ptr() != second["atten_mask"].data_ptr()
    with pytest.raises(ValueError, match="exceeds"):
        select({**kwargs, "actual_seq_kvlen": [40000]}, 2048, workspace=workspace, step=step)
    with pytest.raises(ValueError, match="uniform"):
        select({**kwargs, "actual_seq_qlen": [0]}, 2048, workspace=workspace, step=step)
