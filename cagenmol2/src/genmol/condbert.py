"""CondBertForMaskedLM — per-row scatter at variant-dependent positions.

A single batch may mix mol-only and pocket rows. Each row:
  - mol-only: scatter scalar_cond[b] (all 6 slots) at SCALAR_POS_MOLONLY
              (6 positions inside the row's first 20 tokens)
  - pocket:   scatter pocket_cond[b] at POCKET_POSITIONS (4 positions) AND
              scatter scalar_cond[b] (all 6 slots) at SCALAR_POS_POCKET
              (6 positions inside the row's first 26 tokens)

We expect the caller to pass the position tensors so this module is layout-
agnostic.
"""

from typing import Optional

import torch
import torch.nn as nn
from transformers import BertForMaskedLM


class CondBertForMaskedLM(BertForMaskedLM):
    def __init__(self, config):
        super().__init__(config)
        self.cond_bias = nn.Parameter(torch.zeros(config.hidden_size))

    def forward(
        self,
        input_ids: torch.Tensor,
        attention_mask: Optional[torch.Tensor] = None,
        pocket_cond: Optional[torch.Tensor] = None,           # [B, 4, H]
        scalar_cond: Optional[torch.Tensor] = None,           # [B, 6, H]
        has_pocket: Optional[torch.Tensor] = None,            # [B] bool
        pocket_positions: Optional[torch.Tensor] = None,      # [4]   long
        scalar_positions_molonly: Optional[torch.Tensor] = None,   # [6]
        scalar_positions_pocket: Optional[torch.Tensor] = None,    # [6]
        token_type_ids: Optional[torch.Tensor] = None,
        **kwargs,
    ):
        if input_ids is None:
            raise ValueError("CondBertForMaskedLM.forward requires input_ids")
        B, L = input_ids.shape
        device = input_ids.device
        token_embeds = self.bert.get_input_embeddings()(input_ids)   # [B, L, H]

        if attention_mask is None:
            attention_mask = torch.ones(B, L, device=device, dtype=torch.long)

        if scalar_cond is not None or pocket_cond is not None:
            assert has_pocket is not None, "has_pocket required when conditioning"
            has_pocket = has_pocket.to(device).bool()
            token_embeds = token_embeds.clone()
            bias = self.cond_bias.view(1, -1)

            pocket_rows = has_pocket.nonzero(as_tuple=True)[0]
            molonly_rows = (~has_pocket).nonzero(as_tuple=True)[0]

            if pocket_cond is not None and len(pocket_rows) > 0:
                assert pocket_positions is not None
                ppos = pocket_positions.to(device).long()
                # [Bp, 4, H] for the pocket rows
                pc = (pocket_cond[pocket_rows] + bias).to(token_embeds.dtype)
                # scatter via advanced indexing
                token_embeds[pocket_rows[:, None], ppos[None, :], :] = pc

            if scalar_cond is not None:
                if len(pocket_rows) > 0:
                    assert scalar_positions_pocket is not None
                    spos = scalar_positions_pocket.to(device).long()
                    sc = (scalar_cond[pocket_rows] + bias).to(token_embeds.dtype)
                    token_embeds[pocket_rows[:, None], spos[None, :], :] = sc
                if len(molonly_rows) > 0:
                    assert scalar_positions_molonly is not None
                    spos = scalar_positions_molonly.to(device).long()
                    sc = (scalar_cond[molonly_rows] + bias).to(token_embeds.dtype)
                    token_embeds[molonly_rows[:, None], spos[None, :], :] = sc

        outputs = self.bert(
            input_ids=None,
            attention_mask=attention_mask,
            token_type_ids=token_type_ids,
            inputs_embeds=token_embeds,
            output_hidden_states=True,
            return_dict=True,
        )
        sequence_output = outputs.last_hidden_state
        prediction_logits = self.cls(sequence_output)
        return {
            "logits": prediction_logits,
            "sequence_output": sequence_output,
        }
