from positional_encodings.encodings import PositionalEncoding, LearnablePositionalEncoding
from encoder_layer.encoder import BatchNormEncoderLayer, TransformerBlock
#----------------------------------------------------------#
from library import *
#----------------------------------------------------------#
import random
import numpy as np
import torch
import torch.nn as nn
import math
import warnings
import os

warnings.filterwarnings(
    "ignore",
    message=r"The PyTorch API of nested tensors is in prototype stage.*",
    category=UserWarning,
)


"""
Defines the deep learning models for gravitational wave parameter inference.

This module contains the implementation of several architectures, including:
- InceptionTimeNetwork: A feature extractor based on the InceptionTime architecture.
- GraviBERT: A Transformer model that uses the InceptionTimeNetwork
  as a feature extractor for processing 1D time-series data.
- TransformerEncoder: A baseline Transformer model. Useful for some experiment work
- GWPretrainer: A model that encapsulates the pretraining task

The main model used in the study is GraviBERT. The models are built using PyTorch.
"""


def set_seed(seed):
    """
    Sets the random seeds for pytorch, numpy and random for reproducibility.

    Args:
        seed (int): The integer value to use as the seed.
    """
    random.seed(seed)  
    np.random.seed(seed)   
    torch.manual_seed(seed)   
    if torch.cuda.is_available():
        torch.cuda.manual_seed(seed)
        torch.cuda.manual_seed_all(seed)  
    torch.backends.cudnn.deterministic = True  
    torch.backends.cudnn.benchmark = False


def get_activation_function(activation_name):
    """
    Get activation function from name

    Args:
        activation_name (str): Chooses which activation function will be used, the default function is ReLU.
    """
    activations = {
        'relu': nn.ReLU(),
        'gelu': nn.GELU(),
        'leaky_relu': nn.LeakyReLU(),
        'sigmoid': nn.Sigmoid(),
        'selu': nn.SELU(),
        'elu': nn.ELU()
    }
    return activations.get(activation_name.lower(), nn.ReLU())


def get_positional_encoding(encoding_type, d_model, dropout, seq_len):
    """
    Get positional encoding from type

    Args:
        encoding_type (str): If encoding_type = 'learnable', the learnable positional encoding is used. The standard sinusoidal encoding is used otherwise.
        d_model (int): Dimension parameter of used model
        dropout (float): The dropout rate
        seq_len (int): Length of the time series
    """
    if encoding_type.lower() == 'learnable':
        return LearnablePositionalEncoding(d_model, dropout, seq_len)
    else: 
        return PositionalEncoding(d_model, seq_len)



def check_nan(tensor, name="tensor"):
    """
    Checks if Nan appears in tensor.

    Args:
        tensor (Pytorch Tensor): The tensor to be checked
        name (str): Name of the tensor
    """
    if os.environ.get("GRAVIBERT_DEBUG_NAN", "0").lower() not in ("1", "true", "yes", "on"):
        return False

    if torch.isnan(tensor).any():
        print(f" NaN detected in {name}")
        print(f"  - Shape: {tensor.shape}")
        print(f"  - Min: {tensor[~torch.isnan(tensor)].min() if torch.sum(~torch.isnan(tensor)) > 0 else 'all NaN'}")
        print(f"  - Max: {tensor[~torch.isnan(tensor)].max() if torch.sum(~torch.isnan(tensor)) > 0 else 'all NaN'}")
        print(f"  - Fraction of NaNs: {torch.isnan(tensor).float().mean().item():.4f}")
        return True
    return False



class InceptionTimeModule(nn.Module):
    """
    A single InceptionTime module heavily inspired from Fawaz et al. (2019).

    This module consists of a bottleneck layer to reduce dimensionality, followed by
    multiple parallel 1D convolutions with different kernel sizes, and a parallel
    max-pooling branch. The outputs are concatenated and returned.

    Reference:
        InceptionTime: Finding AlexNet for Time-Series Classification.
        arXiv: https://arxiv.org/abs/1909.04939

    Args:
        in_channels (int): Number of input channels.
        bottleneck_channels (int): The number of channels after the initial 1x1 convolution.
                                   If 0, the bottleneck layer is skipped. Defaults to 32.
        kernel_sizes (list[int]): A list of kernel sizes for the parallel convolutional branches.
                                  Defaults to [10, 20, 40].
        num_filters_per_branch (int): Number of output filters for each convolutional and pooling branch.
                                      Defaults to 32.
        use_relu_after_bottleneck (bool): Whether to apply a ReLU activation after the bottleneck layer.
                                          Defaults to True.
    """
    def __init__(self,
                 in_channels: int,
                 bottleneck_channels: int = 32,
                 kernel_sizes: list = [10, 20, 40],
                 num_filters_per_branch: int = 32,
                 use_relu_after_bottleneck: bool = True):
        super().__init__()

        self.kernel_sizes = kernel_sizes
        self.num_filters_per_branch = num_filters_per_branch
        self.bottleneck_channels = bottleneck_channels
        
        if self.bottleneck_channels > 0 and self.bottleneck_channels != in_channels :
            self.bottleneck = nn.Conv1d(in_channels, self.bottleneck_channels, kernel_size=1, stride=1, bias=False)
        else:
            self.bottleneck = nn.Identity()
            self.bottleneck_channels = in_channels 

        self.use_relu_after_bottleneck = use_relu_after_bottleneck
        if self.use_relu_after_bottleneck and isinstance(self.bottleneck, nn.Conv1d):
             self.bottleneck_relu = nn.ReLU()
        else:
            self.bottleneck_relu = None

        self.conv_branches = nn.ModuleList()
        for ks in self.kernel_sizes:
            padding = (ks - 1) // 2 
            self.conv_branches.append(
                nn.Conv1d(
                    self.bottleneck_channels, 
                    self.num_filters_per_branch,
                    kernel_size=ks,
                    stride=1,
                    padding=padding
                )
            )

        self.pool_branch_pool = nn.MaxPool1d(kernel_size=3, stride=1, padding=1) 
        self.pool_branch_conv = nn.Conv1d(
            in_channels, 
            self.num_filters_per_branch,
            kernel_size=1,
            stride=1,
            bias=False
        )

        self.output_channels = self.num_filters_per_branch * (len(self.kernel_sizes) + 1)
        self.bn_final = nn.BatchNorm1d(self.output_channels)
        

        self._init_weights()

    def _init_weights(self):
        for m in self.modules():
            if isinstance(m, nn.Conv1d):
                nn.init.kaiming_normal_(m.weight, mode='fan_out', nonlinearity='relu') # use kaiming normal
                if m.bias is not None:
                    nn.init.constant_(m.bias, 0)
            elif isinstance(m, nn.BatchNorm1d):
                if hasattr(m, 'weight') and m.weight is not None:
                    nn.init.constant_(m.weight, 1)
                if hasattr(m, 'bias') and m.bias is not None:
                    nn.init.constant_(m.bias, 0)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        """
        Args:
            x (torch.Tensor): Input tensor of shape `[batch_size, in_channels, seq_len]`.

        Returns:
            torch.Tensor: Output tensor of shape `[batch_size, output_channels, seq_len]`.
        """
        target_len = x.shape[2] 

        bottleneck_input_for_convs = self.bottleneck(x)
        if self.bottleneck_relu is not None:
            bottleneck_input_for_convs = self.bottleneck_relu(bottleneck_input_for_convs)

        conv_branch_outputs = []
        for conv_branch in self.conv_branches:
            out_b = conv_branch(bottleneck_input_for_convs) 
            if out_b.shape[2] < target_len:
                padding_needed = target_len - out_b.shape[2]
                out_b = F.pad(out_b, (0, padding_needed)) 
            conv_branch_outputs.append(out_b)

        pool_out = self.pool_branch_pool(x) 
        pool_out_projected = self.pool_branch_conv(pool_out) 
        
        all_branch_outputs = conv_branch_outputs + [pool_out_projected]
        
        out = torch.cat(all_branch_outputs, dim=1) # concatenate along ch. dimension
        out = self.bn_final(out)
        return out


class InceptionTimeNetwork(nn.Module):
    """
    Feature extractor based on a deep InceptionTime architecture.

    This network stacks several blocks of InceptionTimeModules. Each block consists
    of multiple InceptionTimeModules, followed by a residual connection. After each
    block (except the last), a MaxPool1d layer is used to downsample the sequence.

    Args:
        in_channels (int): Number of input channels. Defaults to 1.
        initial_conv_out_channels (int): Number of output channels for the initial
                                         convolutional stem. If 0, stem is skipped. Defaults to 64.
        num_blocks (int): The number of inception blocks to stack. Each block has its own
                          residual connection and is followed by downsampling. Defaults to 3.
        modules_per_block (int): The number of InceptionTimeModules within each block. Defaults to 3.
        bottleneck_channels_module (int): Bottleneck channels for each InceptionTimeModule. Defaults to 32.
        filters_per_branch_module (list[int]): A list of integers where each element specifies the
                                               number of filters per branch for modules in the corresponding block.
                                               Must have length equal to `num_blocks`.
        kernel_sizes_module (list[int]): Kernel sizes used in each InceptionTimeModule.
        downsample_stride (int): Stride for the max-pooling downsampler. Defaults to 2.
        downsample_kernel (int): Kernel size for the max-pooling downsampler. Defaults to 2.
    """
    def __init__(self,
                 in_channels: int = 1,
                 initial_conv_out_channels: int = 64, 
                 num_blocks: int = 3, 
                 modules_per_block: int = 3, 
                 bottleneck_channels_module: int = 32,
                 filters_per_branch_module: list = [32, 48, 64], 
                 kernel_sizes_module: list = [10, 20, 40],
                 downsample_stride: int = 2,      
                 downsample_kernel: int = 2       
                ):
        super().__init__()

        if len(filters_per_branch_module) != num_blocks:
            raise ValueError("Length of filters_per_branch_module must match num_blocks")

        self.blocks = nn.ModuleList()
        self.residual_projections = nn.ModuleList()
        self.downsamplers = nn.ModuleList()

        #print(filters_per_branch_module)
        #print(kernel_sizes_module)

        current_channels = in_channels

        if initial_conv_out_channels > 0:
            initial_conv_kernel = 7
            initial_conv_padding = (initial_conv_kernel -1) // 2
            self.initial_conv = nn.Sequential(
                nn.Conv1d(current_channels, initial_conv_out_channels, 
                          kernel_size=initial_conv_kernel, stride=1, 
                          padding=initial_conv_padding, bias=False),
                nn.BatchNorm1d(initial_conv_out_channels),
                nn.ReLU()
            )
            current_channels = initial_conv_out_channels
        else:
            self.initial_conv = nn.Identity()


        for i in range(num_blocks):
            block_modules = nn.ModuleList()
            block_in_channels = current_channels
            
            for _ in range(modules_per_block):
                module = InceptionTimeModule(
                    in_channels=current_channels,
                    bottleneck_channels=bottleneck_channels_module,
                    kernel_sizes=kernel_sizes_module,
                    num_filters_per_branch=filters_per_branch_module[i]
                )
                block_modules.append(module)
                current_channels = module.output_channels 
            
            self.blocks.append(block_modules)

            # Residual projection for the block
            if block_in_channels != current_channels:
                self.residual_projections.append(
                    nn.Conv1d(block_in_channels, current_channels, kernel_size=1, stride=1, bias=False)
                )
            else:
                self.residual_projections.append(nn.Identity())

            if i < num_blocks : # so the num of downsamplers will be the same as in the config
                
                if downsample_kernel == 2 and downsample_stride == 2:
                    padding_ds = 0
                elif downsample_kernel == 3 and downsample_stride == 2:
                    padding_ds = 1
                else: 
                    padding_ds = (downsample_kernel - downsample_stride) // 2 + ((downsample_kernel - downsample_stride) % 2 > 0) if downsample_kernel >= downsample_stride else 0

                self.downsamplers.append(
                    nn.MaxPool1d(kernel_size=downsample_kernel, 
                                 stride=downsample_stride, 
                                 padding=padding_ds,
                                 ceil_mode=True) 
                )
            

        self.out_channels = current_channels
        self.final_bn = nn.BatchNorm1d(self.out_channels)
        self.relu = nn.ReLU() 

        self._init_weights()

    def _init_weights(self):
        for m in self.modules():
            if isinstance(m, nn.Conv1d):
                nn.init.kaiming_normal_(m.weight, mode='fan_out', nonlinearity='relu')
                if m.bias is not None:
                    nn.init.constant_(m.bias, 0)
            elif isinstance(m, nn.BatchNorm1d):
                if hasattr(m, 'weight') and m.weight is not None:
                    nn.init.constant_(m.weight, 1)
                if hasattr(m, 'bias') and m.bias is not None:
                    nn.init.constant_(m.bias, 0)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        """
        Args:
            x (torch.Tensor): Input time-series of shape `[batch_size, seq_len]` or
                              `[batch_size, in_channels, seq_len]`.

        Returns:
            torch.Tensor: Output feature map of shape `[batch_size, out_channels, final_seq_len]`.
        """
        if x.dim() == 2: 
            x = x.unsqueeze(1) 

        x = self.initial_conv(x)

        for i, block_module_list in enumerate(self.blocks):
            identity = x
            
            for module_idx, module in enumerate(block_module_list):
                x = module(x) 
            
            projected_identity = self.residual_projections[i](identity)
            x = x + projected_identity
            x = self.relu(x) 

            
            if i < len(self.downsamplers): 
                 x = self.downsamplers[i](x)
        
        x = self.final_bn(x) 
        return x
    
    
class MassRegressionHead(nn.Module):
    """
    A simple MLP regression head to predict Gravitational Wave parameters.

    This network takes flattened features from an encoder, passes them through
    a series of dense layers, and outputs the final regression values.

    Args:
        input_dim (int): The number of input features from the encoder.
        hidden_dims (list[int]): A list of hidden layer sizes. Defaults to [512, 256].
        dropout (float): The dropout rate to apply after each hidden layer. Defaults to 0.1.
    """

    def __init__(self, input_dim, hidden_dims=[512, 256], dropout=0.1):
        super().__init__()
        
        layers = []
        dims = [input_dim] + hidden_dims
        
        for i in range(len(dims)-1):
            layers.append(nn.Linear(dims[i], dims[i+1]))
            layers.append(nn.GELU())
            layers.append(nn.Dropout(dropout))
            
        final_linear = nn.Linear(dims[-1], 4) # do not use dropout at the end!! 4 parameters are predicted
        nn.init.kaiming_normal_(final_linear.weight) # this could be initialize differently
        nn.init.constant_(final_linear.bias, 0.001)
        
        layers.append(final_linear)
        self.network = nn.Sequential(*layers)
        
    def forward(self, x, constraint_type='raw'):
        """        
        Args:
            x: Input tensor
            constraint_type: One of 'raw', 'softplus'
        """

        check_nan(x, "mass_head_input")
        
        raw_masses = self.network(x)
        check_nan(raw_masses, "raw_masses_before_constraint") # test for nans, could happen in the training process
        
        #print(f"Output of regression head: {raw_masses}")
              
        if constraint_type == 'softplus': # output is only positive
            masses = nn.functional.softplus(raw_masses, beta=1)
             
        elif constraint_type == 'raw': # raw outputs
            masses = raw_masses
            
        else:
            raise ValueError(f"Unknown constraint type: {constraint_type}")
            
        return masses



class GraviBERT(nn.Module):
    """
    A Transformer model for inferring GW parameters, using a CNN feature extractor.

    This model implements a hybrid CNN-Transformer architecture.
    1.  An `InceptionTimeNetwork` acts as a patch embedding/feature extraction layer,
        processing the raw 1D time-series and downsampling it.
    2.  The extracted feature sequence is projected into the Transformer's embedding space.
    3.  A learnable `[CLS]` token is prepended to the sequence.
    4.  A standard Transformer Encoder processes the sequence of feature vectors.
    5.  The final output state of the `[CLS]` token is passed to an MLP (`MassRegressionHead`)
        to predict the final parameters.

    The model expects a configuration object (`config`) during initialization, from which
    it pulls all necessary hyperparameters.

    Expected `config.wandb.hyperparameters`:
        - d_model (int): The dimensionality of the Transformer's hidden state.
        - n_heads (int): The number of attention heads.
        - num_layers (int): The number of layers in the Transformer Encoder.
        - dim_feedforward (int): The dimension of the feed-forward network in the Transformer.
        - dropout (float): The dropout rate.
        - hidden_dims (list[int]): Hidden dimensions for the final MLP head.
        - initial_conv_out_channels (int): See `InceptionTimeNetwork`.
        - num_blocks (int): See `InceptionTimeNetwork`.
        - modules_per_block (int): See `InceptionTimeNetwork`.
        - bottleneck_channels_module (int): See `InceptionTimeNetwork`.
        - filters_per_branch_module (list[int]): See `InceptionTimeNetwork`.
        - kernel_sizes_module (list[int]): See `InceptionTimeNetwork`.
        - encoding (str): Type of positional encoding ('sinusoidal' or 'learnable').
        - mass_constraint (str): Output constraint for the regression head ('raw' or 'softplus').
    """
    
    def __init__(self, config, device):
        super().__init__()
        
        model_config = config.wandb.hyperparameters
        #set_seed(config.dataset.seed)


        # encoder and regression head
        self.default_seq_len = config.dataset.t_samples
        self.d_model = model_config.get("d_model", 256)
        self.device = device
        self.n_heads = model_config.get("n_heads", 8)
        self.num_layers = model_config.get("num_layers", 6)
        self.dim_feedforward = model_config.get("dim_feedforward", 1024)
        self.dropout_rate = model_config.get("dropout", 0.1)
        self.hidden_dims = model_config.get("hidden_dims", [64])

        # inception network configuration
        inception_initial_features = model_config.get("initial_conv_out_channels", 64)
        inception_num_blocks = model_config.get("num_blocks", 3)
        inception_modules_per_block = model_config.get("modules_per_block", 3)
        inception_bottleneck_channels = model_config.get("bottleneck_channels_module", 32)
        inception_filters_per_branch = model_config.get("filters_per_branch_module", [32, 48, 64])
        inception_kernel_sizes = model_config.get("kernel_sizes_module", (10, 20, 40)) 
        
        self.num_downsampling_layers = inception_num_blocks 

        self.feature_extractor = InceptionTimeNetwork(
            in_channels=1,
            initial_conv_out_channels=inception_initial_features,
            num_blocks=inception_num_blocks,
            modules_per_block=inception_modules_per_block,
            bottleneck_channels_module=inception_bottleneck_channels,
            filters_per_branch_module=list(inception_filters_per_branch),
            kernel_sizes_module=list(inception_kernel_sizes), 
            downsample_stride=2, 
            downsample_kernel=2  
        )

        self.downsample_stride = 2
        self.downsample_kernel = 2
        self.mask_downsampler = nn.Sequential(*[
            nn.MaxPool1d(
                kernel_size=self.downsample_kernel,
                stride=self.downsample_stride,
                padding=0,
                ceil_mode=True,
            )
            for _ in range(self.num_downsampling_layers)
        ])
        
        
        expected_reduced_seq_len = self.default_seq_len
        for _ in range(self.num_downsampling_layers):
            expected_reduced_seq_len = math.ceil(expected_reduced_seq_len / self.downsample_stride) 
            
        self.transformer_seq_len = int(expected_reduced_seq_len) + 1

        feature_out_channels = self.feature_extractor.out_channels

        self.cls_token = nn.Parameter(torch.randn(1, 1, self.d_model))
        #nn.init.normal_(self.cls_token, std=0.02)
          
        #self.projection = nn.Linear(1, self.d_model)
        self.projection = nn.Linear(feature_out_channels, self.d_model)
        
        nn.init.kaiming_normal_(self.projection.weight)
        nn.init.constant_(self.projection.bias, 0.001)
        
        encoding_type = model_config.get("encoding", "sinusoidal")
        
     
        self.pos_encoder = get_positional_encoding(
            encoding_type, 
            self.d_model, 
            self.dropout_rate, 
            self.transformer_seq_len, # we will cut the seq length in the positional_encodings file
        )
        
        encoder_layer = nn.TransformerEncoderLayer(
            d_model=self.d_model, 
            nhead=self.n_heads,
            dim_feedforward=self.dim_feedforward,
            dropout=self.dropout_rate,
            activation="gelu",
            batch_first=True 
        )
        
        self.transformer_encoder = nn.TransformerEncoder(
            encoder_layer=encoder_layer,
            num_layers=self.num_layers
        )
                
        mass_constraint = model_config.get("mass_constraint", "raw")
        
        self.mass_constraint = mass_constraint
        
        self.mass_head = MassRegressionHead(
            input_dim=int(self.d_model),
            hidden_dims=self.hidden_dims,
            dropout=self.dropout_rate
        )
        
    def forward(self, x, src_key_padding_mask = None):
        """
        Args:
            x (torch.Tensor): Input tensor of shape `[batch_size, seq_len]`.
            src_key_padding_mask (torch.Tensor, optional): Boolean mask for padding in `x`.
                                                           Shape `[batch_size, seq_len]`.
                                                           `True` indicates a real value

        Returns:
            torch.Tensor: Predicted masses of shape `[batch_size, 4]`.
        """
        # Extract features
        check_nan(x, "model_input")
        features = self.feature_extractor(x)
        check_nan(features, "features_after_extractor")

        features = features.transpose(1, 2) # now it is [b,s,channels], the transpose is because of the linear layer!
        #check_nan(features, "features_after_transpose")

        features = self.projection(features)
        check_nan(features, "features_after_projection")

        #features = features.transpose(1, 2)
        # Output shape: [B, L_out, D]
        check_nan(features, "features_after_transpose")
        batch_size, seq_len, _ = features.shape # Get L_out

        cls_tokens = self.cls_token.expand(batch_size,-1,-1)
        features = torch.cat((cls_tokens, features), dim=1)
        check_nan(features, "features_after_cls_concat")


        transformer_mask = None
        if src_key_padding_mask is not None:
            mask_float = src_key_padding_mask.float()
            mask_float = mask_float.unsqueeze(1) 

            downsampled_mask = self.mask_downsampler(mask_float)
            
            downsampled_mask = downsampled_mask.squeeze(1) 
            downsampled_mask_bool = downsampled_mask > 0.5 

            inverted_mask_bool = ~downsampled_mask_bool # True=Pad, False=Real
            cls_mask = torch.zeros(x.shape[0], 1, dtype=torch.bool, device=features.device) 
            transformer_mask = torch.cat((cls_mask, inverted_mask_bool), dim=1) 

        
        features = self.pos_encoder(features)
        check_nan(features, "features_after_pos_encoder")
        features = self.transformer_encoder(features,src_key_padding_mask=transformer_mask)
        check_nan(features, "features_after_transformer")

        pooled = features[:, 0] # this is CLS token
        check_nan(pooled, "pooled_features")

        masses = self.mass_head(pooled, constraint_type=self.mass_constraint)

        return masses
    
    
#---------------------------------------------------------------------------------------#

class TransformerEncoder(nn.Module):

    def __init__(self,config,device):

        super(TransformerEncoder, self).__init__()

        #set_seed(config.dataset.seed)


        input_length = 4096
        d_model = 128
        n_head = 4
        num_layers = 4
        dim_feedforward = 512
        dropout=0.1

        self.input_embedding = nn.Linear(1, d_model)
        self.pos_encoder = PositionalEncoding(d_model, input_length)

        encoder_layer = nn.TransformerEncoderLayer(d_model = d_model, nhead = n_head, dim_feedforward = dim_feedforward, dropout = dropout, batch_first = True)
        self.transformer_encoder = nn.TransformerEncoder(encoder_layer = encoder_layer, num_layers = num_layers)

        self.output_layer = nn.Sequential(
            nn.Linear(d_model, 64),
            nn.ReLU(),
            nn.Dropout(dropout),
            nn.Linear(64, 3))

    def forward(self, x):
        #print(x.shape)
        x = x.unsqueeze(-1)
        #print(x.shape)
        batch_size, seq_len, _ = x.shape # Unpack shape. Shape = (batch, channels=1, sequence)
        #x = x.permute(0, 1, 2)
        x = self.input_embedding(x)  # Shape = (batch, sequence, d_model)
        #print(x.shape)
        x = self.pos_encoder(x)
        x = self.transformer_encoder(x)
        #print(x.size())
        x = torch.mean(x, dim=1)  # Shape = (batch, d_model) # I take a simple average across the GW sequence as pooling(dim=1)
        #print(x.size())
        x = self.output_layer(x)  # Output [M1, M2] for each batch

        return x


#---------------------------------------------------------------------------------------#


class GWPretrainer(nn.Module):
    """
    A wrapper model for self-supervised pre-training.

    This class takes the components of a GraviBERT model and wires them
    together to perform a masked autoencoding task. The model is fed a corrupted
    (masked) waveform and is trained to predict the feature representations of the
    original, uncorrupted waveform for the masked-out segments.

    This objective forces the model to learn meaningful representations
    of the underlying signal structure without requiring any explicit labels.
    """

    def __init__(self,
                 gravibert_model: GraviBERT,
                 device: torch.device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
                 ):
        """
        Initializes the GWPretrainer.

        Args:
            gravibert_model (GraviBERT): Our GraviBERT model
            device (torch.device): The device to run the model on.
        """
        super().__init__()

        #self.feature_extractor = feature_extractor
        #self.d_model = projection_dim
        #if hasattr(feature_extractor, 'output_feature_size'):
        #     self.feature_out_channels = feature_extractor.output_feature_size
        #elif hasattr(feature_extractor, 'out_channels'):
        #     self.feature_out_channels = feature_extractor.out_channels
        #else:
        #     raise ValueError("Out feature channels missing from model!!")

        self.feature_extractor = gravibert_model.feature_extractor
        if hasattr(self.feature_extractor, 'output_feature_size'):
             self.feature_out_channels = self.feature_extractor.output_feature_size
        elif hasattr(self.feature_extractor, 'out_channels'):
             self.feature_out_channels = self.feature_extractor.out_channels
        else:
             raise ValueError("Out feature channels missing from model!!")
        
        #self.projection = gravibert_model.projection
        self.pos_encoder = gravibert_model.pos_encoder
        self.transformer_encoder = gravibert_model.transformer_encoder
        self.d_model = gravibert_model.d_model

        self.device = device

        self.projection = nn.Linear(self.feature_out_channels, self.d_model)
        #self.pos_encoder = pos_encoder

        #self.transformer_encoder = transformer_encoder

        self.prediction_head = nn.Linear(self.d_model, self.d_model, bias=True)

        # should match the downsampling factor of the GraviBERT
        self.mask_downsampler = nn.Sequential(
            nn.MaxPool1d(kernel_size=2, stride=2, ceil_mode=True), # nn.MaxPool1d(kernel_size=2, stride=2, ceil_mode=False)
            nn.MaxPool1d(kernel_size=2, stride=2, ceil_mode=True),
            nn.MaxPool1d(kernel_size=2, stride=2, ceil_mode=True)
        ).to(self.device)


        print(f"End-to-End Denoising Pretrainer initialized. Model d_model={self.d_model}")


    def forward(self,
                original_waveforms: torch.Tensor,
                masked_waveforms: torch.Tensor,
                padding_mask: torch.Tensor,
                loss_mask: torch.Tensor):
        """
        Performs the forward pass for the masked autoencoding task.

        Args:
            original_waveforms (torch.Tensor): The ground truth waveforms, shape `[B, L]`.
            masked_waveforms (torch.Tensor): The corrupted input waveforms with masked segments
                                             zeroed out, shape `[B, L]`.
            padding_mask (torch.Tensor): A boolean mask indicating real data vs. padding,
                                         shape `[B, L]`. `True` indicates a real value.
            loss_mask (torch.Tensor): A boolean mask indicating which tokens were masked
                                      and should be included in the loss calculation,
                                      shape `[B, L]`.

        Returns:
            torch.Tensor: A scalar tensor representing the final calculated loss.
        """

        B = original_waveforms.shape[0]


        if masked_waveforms.dim() == 2:
            masked_waveforms = masked_waveforms.unsqueeze(1)

        masked_cnn_features = self.feature_extractor(masked_waveforms) # [B, C, L_out]
        L_out = masked_cnn_features.shape[2]
        masked_cnn_features_permuted = masked_cnn_features.transpose(1, 2) # [B, L_out, C]
        masked_tokens = self.projection(masked_cnn_features_permuted)      # [B, L_out, D]
        masked_tokens_pe = self.pos_encoder(masked_tokens)

        # Downsample masks to match the feature sequence length (L_out)
        # Unsqueeze to add a channel dimension for MaxPool1d
        padding_mask_out = padding_mask.float().unsqueeze(1)
        loss_mask_out = loss_mask.float().unsqueeze(1)

        padding_mask_out = self.mask_downsampler(padding_mask_out)
        loss_mask_out = self.mask_downsampler(loss_mask_out)

        # Squeeze channel dim and convert back to boolean
        padding_mask_out = padding_mask_out.squeeze(1) > 0.5
        loss_mask_out = loss_mask_out.squeeze(1) > 0.5

        # Pass tokens through the Transformer
        # Transformer's `src_key_padding_mask` expects True for PADDED values, so we invert our mask.
        encoder_padding_mask = ~padding_mask_out
        encoded_masked_tokens = self.transformer_encoder(masked_tokens_pe, src_key_padding_mask=encoder_padding_mask)
        predicted_tokens = self.prediction_head(encoded_masked_tokens)

        # Generate the ground truth tokens from the original waveform (no gradients)
        with torch.no_grad():
            if original_waveforms.dim() == 2:
                original_waveforms = original_waveforms.unsqueeze(1)
            original_cnn_features = self.feature_extractor(original_waveforms)
            original_cnn_features_permuted = original_cnn_features.transpose(1, 2)
            target_tokens = self.projection(original_cnn_features_permuted)


        # Select only the masked tokens for loss calculation
        # The loss_mask_out tells us which positions in the sequence were originally masked.
        target = target_tokens[loss_mask_out]
        prediction = predicted_tokens[loss_mask_out]

        if target.numel() == 0:
            # Keep the zero loss connected to the model graph.  This is safer
            # for DDP than returning a new standalone tensor, because all ranks
            # still run a normal backward pass through the same parameter graph.
            loss = predicted_tokens.sum() * 0.0
        else:
            loss = F.mse_loss(prediction.float(), target.float())

        return loss



def get_model_by_name(config, device):
    """
    Get model instance based on architecture name in configuration. This is useful for fine-tuning tasks.
    
    Args:
        config: Configuration object
        device: PyTorch device
        
    Returns:
        Instantiated model
    """
    architecture = config.wandb.hyperparameters.get("architecture", "GraviBERT")
    
    models = {
        "GraviBERT": GraviBERT, # default model
        "toy": TransformerEncoder, # test toy model
    }
    
    model_class = models.get(architecture)
    
    if model_class is None:
        raise ValueError(f"Unknown model architecture: {architecture}")
    
    return model_class(config, device).to(device)
