from library import *

"""
Inspired from https://github.com/ludovicobuizza/HAR-Transformer
This is encoder layer with batch normalization instead of layer normalization. This encoder layer was not used in our latest experiments but is kept here for possible future use.
"""
class BatchNormEncoderLayer(nn.modules.Module):

  def __init__(self,
               d_model,
               n_head,
               dim_feedforward = 1024,
               dropout = 0.1,
               activation = "relu"):
    super(BatchNormEncoderLayer,self).__init__()

    self.self_attn = nn.MultiheadAttention(d_model, n_head, dropout=dropout)

    self.linear1 = nn.Linear(d_model, dim_feedforward)
    self.linear2 = nn.Linear(dim_feedforward, d_model)
    self.dropout = nn.Dropout(dropout)

    self.norm = nn.BatchNorm1d(d_model, eps=1e-5)
    self.activation = nn.GELU()
    if activation == "relu":
        self.activation = nn.ReLU()

  def forward(self,
              src,
              src_mask = None,
              src_key_padding_mask = None,
              is_causal= False,):

        src2 = self.self_attn(src, src, src, attn_mask=src_mask, key_padding_mask=src_key_padding_mask)[0]
        src = src + self.dropout(src2)
        src = src.permute(1, 2, 0)
        src = self.norm(src)
        src = src.permute(2, 0, 1)
        src2 = self.linear2(self.dropout(self.activation(self.linear1(src))))
        src = src + self.dropout(src2)
        src = src.permute(1, 2, 0)
        src = self.norm(src)
        src = src.permute(2, 0, 1)
        return src


    
# classic version
class TransformerBlock(nn.Module):
    """
    Transformer encoder block with multi-head self-attention
    and feed-forward network.
    """
    def __init__(self, embed_dim, num_heads, ff_dim, dropout=0.1):
        super().__init__()
        self.attention = nn.MultiheadAttention(embed_dim, num_heads, dropout=dropout)
        self.norm1 = nn.LayerNorm(embed_dim)
        self.norm2 = nn.LayerNorm(embed_dim)
        self.ff = nn.Sequential(
            nn.Linear(embed_dim, ff_dim),
            nn.GELU(),
            nn.Dropout(dropout),
            nn.Linear(ff_dim, embed_dim),
            nn.Dropout(dropout)
        )
        
        nn.init.kaiming_normal_(self.ff[0].weight, nonlinearity='relu')
        nn.init.constant_(self.ff[0].bias, 0.001)
        nn.init.kaiming_normal_(self.ff[3].weight, nonlinearity='linear')
        nn.init.constant_(self.ff[3].bias, 0.001)
        
        self.dropout = nn.Dropout(dropout)
        
    def forward(self, x):
        # x shape: [seq_len, batch_size, embed_dim]
        attended, _ = self.attention(x, x, x)
        x = x + self.dropout(attended)
        x = self.norm1(x)
        ff_output = self.ff(x)
        x = x + ff_output
        x = self.norm2(x)
        
        return x
