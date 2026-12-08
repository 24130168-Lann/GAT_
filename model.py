# model.py

# Định nghĩa kiến trúc EllipticGAT

import torch
import torch.nn as nn
import torch.nn.functional as F
from torch_geometric.nn import GATConv


class EllipticGAT(nn.Module):
    """
    Graph Attention Network cho bài toán
    phát hiện giao dịch bất thường Elliptic.

    Kiến trúc:
        Layer 1: GATConv(165 → 32, heads=4) → 128
        Layer 2: GATConv(128 → 32, heads=2) → 64
        Layer 3: GATConv(64  → 2,  heads=1) → 2
    """

    def __init__(self,
                 in_ch   = 165,  # 165 features đầu vào
                 hidden  = 32,   # neurons ẩn
                 out_ch  = 2,    # 2 class: licit/illicit
                 heads   = 4,    # số attention heads
                 dropout = 0.4): # tỉ lệ dropout
        super().__init__()

        self.dropout = dropout

        #  LAYER 1: 165 → 128 (32 × 4 heads) 
        self.conv1 = GATConv(
            in_channels  = in_ch,
            out_channels = hidden,
            heads        = heads,
            dropout      = dropout,
            concat       = True
        )

        # LAYER 2: 128 → 64 (32 × 2 heads) 
        self.conv2 = GATConv(
            in_channels  = hidden * heads,
            out_channels = hidden,
            heads        = 2,
            dropout      = dropout,
            concat       = True
        )

        # LAYER 3: 64 → 2 (output) đ
        self.conv3 = GATConv(
            in_channels  = hidden * 2,
            out_channels = out_ch,
            heads        = 1,
            dropout      = dropout,
            concat       = False
        )

    def forward(self, x, edge_index):
        """
        Forward pass bình thường
        → Dùng khi train và predict
        """
        # Layer 1
        x = F.dropout(x, p=self.dropout,
                      training=self.training)
        x = F.elu(self.conv1(x, edge_index))

        # Layer 2
        x = F.dropout(x, p=self.dropout,
                      training=self.training)
        x = F.elu(self.conv2(x, edge_index))

        # Layer 3
        x = F.dropout(x, p=self.dropout,
                      training=self.training)
        x = self.conv3(x, edge_index)

        return F.log_softmax(x, dim=1)

    def get_attention_weights(self, x, edge_index):
        """
         Trích xuất attention weights từng layer
        → Dùng ở attention_analysis.ipynb
        → Đây là cốt lõi của đề tài!

        Returns:
            out             : output dự đoán
            attention_weights: dict chứa weights
                               của 3 layer
        """
        attention_weights = {}

        # Layer 1
        x = F.dropout(x, p=self.dropout,
                      training=self.training)
        x, attn1 = self.conv1(
            x, edge_index,
            return_attention_weights=True
        )
        attention_weights["layer1"] = {
            "edge_index": attn1[0],  # [2, num_edges]
            "weights"   : attn1[1],  # [num_edges, 4 heads]
        }
        x = F.elu(x)

        # Layer 2
        x = F.dropout(x, p=self.dropout,
                      training=self.training)
        x, attn2 = self.conv2(
            x, edge_index,
            return_attention_weights=True
        )
        attention_weights["layer2"] = {
            "edge_index": attn2[0],  # [2, num_edges]
            "weights"   : attn2[1],  # [num_edges, 2 heads]
        }
        x = F.elu(x)

        # Layer 3
        x = F.dropout(x, p=self.dropout,
                      training=self.training)
        x, attn3 = self.conv3(
            x, edge_index,
            return_attention_weights=True
        )
        attention_weights["layer3"] = {
            "edge_index": attn3[0],  # [2, num_edges]
            "weights"   : attn3[1],  # [num_edges, 1 head]
        }

        out = F.log_softmax(x, dim=1)
        return out, attention_weights