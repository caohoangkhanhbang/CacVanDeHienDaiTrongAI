import torch
import torch.nn as nn
import math
from torch_scatter import scatter_softmax, scatter_add

class MilPathScorer(nn.Module):

    def __init__(
        self,
        relation_matrix,
        input_dim=1024,
        hidden_dim=128,
        num_layers=2,
        dropout=0.1,
        max_path_length=3,
    ):
        
        super().__init__()
        self.input_dim = input_dim
        self.input_dim = relation_matrix.size(1)

        self.hidden_dim = hidden_dim
        self.num_layers = num_layers
        self.dropout = dropout

        num_relations, emb_dim = relation_matrix.size()
        padding_vec = torch.zeros(1, emb_dim)
        full_matrix = torch.cat([relation_matrix, padding_vec], dim=0)
        
        self.rel_embeddings = nn.Embedding.from_pretrained(
            full_matrix, 
            freeze=True, 
            padding_idx=num_relations
        )

        # --- Encoder ---
        self.input_proj = nn.Linear(input_dim, hidden_dim)
        self.pos_embeddings = nn.Parameter(torch.randn(1 + max_path_length, hidden_dim))

        encoder_layer = nn.TransformerEncoderLayer(
            d_model=hidden_dim, nhead=4, dim_feedforward=hidden_dim * 4,
            dropout=dropout, batch_first=True,
        )
        self.path_encoder = nn.TransformerEncoder(encoder_layer, num_layers=num_layers)

        self.feature_extractor = nn.Sequential(
            nn.Linear(hidden_dim * 2, hidden_dim),
            nn.GELU(),
            nn.Dropout(dropout)
        )
        
        self.classifier = nn.Linear(hidden_dim, 1)

        self.attn = nn.Sequential(
            nn.Linear(hidden_dim, hidden_dim), 
            nn.Tanh(), 
            nn.Linear(hidden_dim, 1)
        )

    def forward(self, q_embs, paths_rel_ids, paths_step_masks,
            pos_batch_ids=None, pos_path_indices=None, pos_path_bag_ids=None, num_bags=None):

        paths_embs = self.rel_embeddings(paths_rel_ids)
        B, P, L, D = paths_embs.shape
        device = q_embs.device

        # flatten
        q_flat = q_embs[:, None, :].expand(B, P, -1).reshape(B * P, -1)     # [B*P, D]
        p_flat = paths_embs.reshape(B * P, L, -1)                          # [B*P, L, D]
        m_flat = paths_step_masks.reshape(B * P, L).bool()                 # [B*P, L]

        # === same encoding as before, but num_paths := B*P ===
        q_h = self.input_proj(q_flat).unsqueeze(1)     # [B*P, 1, H]
        p_h = self.input_proj(p_flat)                  # [B*P, L, H]
        seq_input = torch.cat([q_h, p_h], dim=1) + self.pos_embeddings.unsqueeze(0)

        q_mask = torch.ones((B * P, 1), device=device, dtype=torch.bool)
        combined_mask_valid = torch.cat([q_mask, m_flat], dim=1)

        seq_output = self.path_encoder(seq_input, src_key_padding_mask=~combined_mask_valid)
        path_context_rep = seq_output[:, 0, :]  # [B*P, H]

        scorer_input = torch.cat([q_h.squeeze(1), path_context_rep], dim=1)
        path_feats = self.feature_extractor(scorer_input)                  # [B*P, H]
        all_scores_flat = self.classifier(path_feats).squeeze(-1)          # [B*P]

        # mask padded paths 
        path_exists = paths_step_masks.any(dim=-1).reshape(B * P)          # [B*P]
        all_scores_flat = all_scores_flat.masked_fill(~path_exists, -1e9)
        all_scores = all_scores_flat.view(B, P)                            # [B, P]

        # === MIL over positives (global bag id offset) ===
        if pos_batch_ids is not None and pos_path_indices is not None and pos_path_bag_ids is not None and num_bags is not None:
            # offsets for global bag ids
            bag_offsets = torch.cumsum(
                torch.cat([torch.zeros(1, device=device, dtype=torch.long), num_bags.to(device)[:-1]]),
                dim=0
            )  # [B]

            pos_flat_idx = (pos_batch_ids.to(device) * P + pos_path_indices.to(device))  # [M]
            pos_embs = path_feats[pos_flat_idx]                                          # [M, H]

            global_bag_ids = pos_path_bag_ids.to(device) + bag_offsets[pos_batch_ids.to(device)]  # [M]
            total_bags = int(num_bags.sum().item())

            attn_w = self.attn(pos_embs).view(-1) 
            alpha = scatter_softmax(attn_w, global_bag_ids, dim=0)

            bag_feats = scatter_add(pos_embs * alpha.unsqueeze(-1), global_bag_ids, dim=0, dim_size=total_bags)
            bag_scores = self.classifier(bag_feats).squeeze(-1)  # [total_bags]

            return all_scores, bag_scores, bag_offsets, attn_w, alpha

        return all_scores, None, None, None, None
    

    @torch.no_grad()
    def infer_path_scores(self, q_embs, paths_embs, paths_step_masks):
        
        device = q_embs.device
        batch_size = q_embs.size(0)

        q_h = self.input_proj(q_embs).unsqueeze(1) # [B, 1, hidden_dim]
        p_h = self.input_proj(paths_embs)           # [B, L, hidden_dim]
        
        seq_input = torch.cat([q_h, p_h], dim=1) 
        seq_input = seq_input + self.pos_embeddings.unsqueeze(0)

        q_mask = torch.ones((batch_size, 1), device=device, dtype=torch.bool)
        # combined_mask: [B, 1 + L]
        combined_mask_valid = torch.cat([q_mask, paths_step_masks.bool()], dim=1)
        
        seq_output = self.path_encoder(seq_input, src_key_padding_mask=~combined_mask_valid)
        
        path_context_rep = seq_output[:, 0, :] # [B, hidden_dim]

        scorer_input = torch.cat([q_h.squeeze(1), path_context_rep], dim=1) # [B, hidden_dim * 2]
        path_feats = self.feature_extractor(scorer_input)
        all_scores = self.classifier(path_feats).squeeze(-1)  # [B]
        
        path_attn_weights = self.attn(path_feats)

        return all_scores, path_attn_weights.squeeze(-1)
            




        