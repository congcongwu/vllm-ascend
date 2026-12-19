# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""Select a draft block's recent history without changing its bidirectional query block."""

import torch


class DraftHistoryWorkspace:
    """Reusable device storage owned by one eager MLA metadata builder.

    The builder issues consecutive steps on the same stream. A stream change
    requires fresh storage so writes cannot race previously submitted FIA work.
    """

    def __init__(self):
        self._geometry = None
        self._capacity = 0
        self._key = None
        self._source = None
        self._result = None

    def select(self, kwargs, history_window, step):
        table = kwargs["block_table"]
        block_size = kwargs["block_size"]
        ends = kwargs["actual_seq_qlen"]
        lengths = kwargs["actual_seq_kvlen"]
        stream = torch.npu.current_stream(table.device) if table.device.type == "npu" else None
        # The worker can refill the same table in place, even with identical
        # lengths. Only layers sharing the current decode step may hit.
        key = (step, stream, history_window, block_size, tuple(ends or ()), tuple(lengths))
        if step is not None and self._source is table and self._key == key:
            return self._result

        self._key = None
        starts, cropped_lengths, offsets = _window_rows(table, block_size, lengths, ends, history_window)
        if all(start == 0 and offset == 0 for (start, _), offset in zip(starts, offsets)):
            result = None
        else:
            width = ends[0]
            # Even a full window can begin at the last row of a page.
            max_rows = history_window + width + block_size - 1
            pages = min(table.shape[1], (max_rows + block_size - 1) // block_size)
            geometry = (stream, table.device, table.dtype, block_size, pages, width)
            batch = len(ends)
            if self._geometry != geometry or self._capacity < batch:
                self._table = table.new_empty((batch, pages))
                self._mask = table.new_empty((batch, 1, width, pages * block_size), dtype=torch.bool)
                self._capacity = batch
                self._geometry = geometry

            selected = self._table[:batch]
            selected.zero_()
            mask = None
            if any(offsets):
                mask = self._mask[:batch]
                mask.zero_()
            for i, (first, count) in enumerate(starts):
                if count:
                    selected[i, :count].copy_(table[i, first : first + count])
                # Only the leading partial page needs masking. Slice bounds
                # are host integers, so no offsets tensor or H2D copy is needed.
                if mask is not None and offsets[i]:
                    mask[i, 0, :, : offsets[i]].fill_(True)
            result = (selected, cropped_lengths, mask)

        self._key = key
        self._source = table
        self._result = result
        return result


def _window_rows(table, block_size, lengths, ends, history_window):
    """Validate the uniform query block and derive exact per-request page ranges."""
    if not ends or len(lengths) != len(ends) or table.ndim != 2 or table.shape[0] != len(ends):
        raise ValueError("Draft history requires one KV length and page-table row per request.")
    width = ends[0]
    if width <= 0 or ends != [width * (i + 1) for i in range(len(ends))]:
        raise ValueError("Draft history requires a uniform bidirectional query block.")
    starts, cropped_lengths, offsets = [], [], []
    for length in lengths:
        # Zero KV length is the metadata builder's inactive padded request.
        if length != 0 and length < width:
            raise ValueError("Draft KV length must include the complete query block.")
        first = max(0, length - width - history_window)
        page_start, offset = divmod(first, block_size)
        kept = length - page_start * block_size
        count = (kept + block_size - 1) // block_size
        if page_start + count > table.shape[1]:
            raise ValueError("Draft history exceeds the provided page table.")
        starts.append((page_start, count))
        cropped_lengths.append(kept)
        offsets.append(offset)
    return starts, cropped_lengths, offsets


def restrict_draft_history(kwargs, history_window, *, workspace=None, step=None):
    """Restrict paged TND FIA to exactly W history rows plus the whole query block.

    All queries in one DSpark block share the same history boundary. This is
    different from causal sliding attention, whose left boundary moves per query.
    Page selection is coarse; an explicit mask removes the leading partial page
    *before softmax*, so the surviving positions are renormalized by FIA.
    Without a workspace the eager fallback allocates independent outputs.
    """
    if history_window == 0:
        return kwargs
    if type(history_window) is not int or history_window < 0:
        raise ValueError("draft_history_window must be a nonnegative integer.")
    if kwargs["input_layout"] != "TND_NTD" or kwargs["sparse_mode"] != 0 or kwargs["atten_mask"] is not None:
        raise ValueError("Recent draft history requires unmasked, non-causal TND MLA attention.")
    if workspace is not None:
        result = workspace.select(kwargs, history_window, step)
        if result is None:
            return kwargs
        selected, cropped_lengths, mask = result
        return {**kwargs, "block_table": selected, "actual_seq_kvlen": cropped_lengths, "atten_mask": mask}
    table, block_size = kwargs["block_table"], kwargs["block_size"]
    lengths, ends = kwargs["actual_seq_kvlen"], kwargs["actual_seq_qlen"]
    starts, cropped_lengths, offsets = _window_rows(table, block_size, lengths, ends, history_window)
    width = ends[0]
    if all(start == 0 and offset == 0 for (start, _), offset in zip(starts, offsets)):
        return kwargs
    page_count = max(count for _, count in starts)
    selected = table.new_zeros((len(ends), page_count))
    for i, (first, count) in enumerate(starts):
        selected[i, :count].copy_(table[i, first : first + count])
    mask = None
    if any(offsets):
        # FIA defaultMask: True masks a key. The last partial page is excluded
        # by actual_seq_kvlen; leading invalid keys require this explicit mask.
        columns = torch.arange(page_count * block_size, device=table.device)
        left = torch.tensor(offsets, device=table.device)
        mask = (columns[None, :] < left[:, None])[:, None, None, :]
        mask = mask.expand(-1, 1, width, -1).contiguous()
    return {**kwargs, "block_table": selected, "actual_seq_kvlen": cropped_lengths, "atten_mask": mask}
