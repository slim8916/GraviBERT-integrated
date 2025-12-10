from library import *

class PositionalEncodingSeq(nn.Module):
    """
    Positional encoding for transformer, this code is the same as in pytorch tutorial and follows the original paper
    This is the sequence first version
    """
    def __init__(self, d_model, max_len=100):
        super().__init__()
        position = torch.arange(0, max_len).unsqueeze(1)  # Shape: (max_len, 1)
        div_term = torch.exp(torch.arange(0, d_model, 2) * (-math.log(10000.0) / d_model))

        pe = torch.zeros(max_len, d_model)
        pe[:, 0::2] = torch.sin(position * div_term)  # Apply sine to even indices
        pe[:, 1::2] = torch.cos(position * div_term)  # Apply cosine to odd indices

        pe = pe.unsqueeze(1)  # Shape: (max_len, 1, d_model)
        self.register_buffer('pe', pe)

    def forward(self, x):
        x = x + self.pe[:x.size(0)]
        return x
    
    
class PositionalEncoding(nn.Module):
    """
    Positiona encoding for transformer.
    This is the batch first version.
    """

    def __init__(self, d_model, max_len=5000, dropout=0.1):

        super(PositionalEncoding, self).__init__()

        self.dropout = nn.Dropout(p=dropout)

        # Traditional positional encodings with sin() and cos()
        position = torch.arange(0, max_len).unsqueeze(1) #.float()
        div = torch.exp(torch.arange(0, d_model, 2)*(-math.log(10000.0) / d_model)) # torch.exp(torch.arange(0, d_model, 2).float()
        pe = torch.zeros(max_len, d_model)
        pe[:, 0::2] = torch.sin(position*div)
        pe[:, 1::2] = torch.cos(position*div)
        pe = pe.unsqueeze(0)

        self.register_buffer('pe', pe)

    def forward(self, x):

        x = x + self.pe[:, :x.size(1), :] #Shape = (batch, sequence, embedding)

        return self.dropout(x)
    

class LearnablePositionalEncoding(nn.Module):
    """
    Positional encoding of input. This is learnable. This can be applied for seq first model

    Args:
        d_model: the embed dim.
        dropout: the dropout value.
        max_len: the max. length of the incoming sequence.
    """

    def __init__(self, d_model: int, dropout: float = 0.1, max_len: int = 100):
        super(LearnablePositionalEncoding, self).__init__()
        self.dropout = nn.Dropout(p=dropout)

        self.pe = nn.Parameter(
            torch.empty(max_len, 1, d_model)
        )
        nn.init.uniform_(self.pe, -0.02, 0.02)

    def forward(self, x):
        """Inputs of forward function
        Args:
            x: the sequence fed to the positional encoder model.
        Shape:
            x: [sequence length, batch size, embed dim]
            output: [sequence length, batch size, embed dim]
        """

        x = x + self.pe[: x.size(0), :]
        return self.dropout(x)

