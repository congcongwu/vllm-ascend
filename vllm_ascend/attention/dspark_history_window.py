# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""Select a draft block's recent history without changing its bidirectional query block."""

import torch


def _window_pages(table, history_window, width, block_size):
    # The first retained token can be the last token in its page.
    rows = history_window + width + block_size - 1
    return min(table.shape[1], (rows + block_size - 1) // block_size)


def _write_window(table, selected, mask, starts, offsets):
    selected.zero_()
    if mask is not None:
        mask.zero_()
    for i, (first, count) in enumerate(starts):
        if count:
            selected[i, :count].copy_(table[i, first : first + count])
        if mask is not None and offsets[i]:
            mask[i, 0, :, : offsets[i]].fill_(True)


class DraftHistoryGraph:
    """One MLA group's fixed-address inputs, shared by all its draft layers.

    Allocate during capture metadata preparation, outside the recorded forward.
    Replay writes on the FIA update stream after it joins the producer stream.
    Never record the dummy table/mask clears in the graph.
    """

    def __init__(self, history_window: int, width: int, block_size: int):
        if min(history_window, width, block_size) <= 0:
            raise ValueError("Draft graph window, query width and block size must be positive.")
        self.history_window = history_window
        self.width = width
        self.block_size = block_size
        self.buffers: dict[int, tuple[torch.Tensor, torch.Tensor]] = {}

    def bind(self, decode, *, capture: bool):
        table = decode.block_table
        ends = decode.actual_seq_lengths_q
        batch = len(ends)
        if (
            not batch
            or table.ndim != 2
            or table.shape[0] != batch
            or ends != [self.width * (i + 1) for i in range(batch)]
        ):
            raise ValueError("Draft graph requires uniform, padded query and block-table rows.")
        pages = _window_pages(table, self.history_window, self.width, self.block_size)
        if pages * self.block_size < self.width:
            raise ValueError("Draft graph page table cannot hold the query block.")
        if batch not in self.buffers:
            if not capture:
                raise RuntimeError("No captured draft history buffers for this batch size.")
            self.buffers[batch] = (
                table.new_zeros((batch, pages)),
                table.new_zeros((batch, 1, self.width, pages * self.block_size), dtype=torch.bool),
            )
        selected, mask = self.buffers[batch]
        if selected.shape[1] != pages or selected.device != table.device or selected.dtype != table.dtype:
            raise ValueError("Draft history geometry changed after capture.")
        if capture:
            # Dummy cache pages all point to zero. Size FIA for the largest
            # possible cropped length, including a partial first page.
            limit = self.history_window + self.width + self.block_size - 1
            lengths = [min(limit, pages * self.block_size)] * batch
        else:
            # Always refresh, including page-aligned, short and inactive rows.
            # The source table can change in place even with identical lengths.
            starts, lengths, offsets = _window_rows(
                table, self.block_size, decode.seq_lens_list, ends, self.history_window
            )
            _write_window(table, selected, mask, starts, offsets)
        # Only the nested FIA view is cropped. The original cache table and
        # absolute positions used for KV writes and rotary embedding stay intact.
        decode.block_table = selected
        decode.seq_lens_list = lengths
        decode.draft_graph_mask = mask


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
            pages = _window_pages(table, history_window, width, block_size)
            geometry = (stream, table.device, table.dtype, block_size, pages, width)
            batch = len(ends)
            if self._geometry != geometry or self._capacity < batch:
                self._table = table.new_empty((batch, pages))
                self._mask = table.new_empty((batch, 1, width, pages * block_size), dtype=torch.bool)
                self._capacity = batch
                self._geometry = geometry

            selected = self._table[:batch]
            mask = self._mask[:batch] if any(offsets) else None
            _write_window(table, selected, mask, starts, offsets)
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
