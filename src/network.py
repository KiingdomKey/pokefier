import os
import PIL
import numpy as np

import torch
from torch.utils.data import Dataset
import lightning.pytorch as pl
from einops import rearrange


import torchvision
from torchvision.transforms import v2, InterpolationMode

from info_nce import InfoNCE, info_nce



class ConvLayer(pl.LightningModule):
    def __init__(self,
                 in_channels: int,
                 out_channels: int,
                 size: tuple[int, int],
                 stride: int,
                 **kwargs):
        super().__init__(**kwargs)

        self.conv_layer = torch.nn.Conv2d(in_channels, out_channels, size, stride)
        self.norm = torch.nn.BatchNorm2d(out_channels)
        self.activation = torch.nn.ReLU()

    def forward(self, x):
        y = x
        y = self.conv_layer(y)
        y = self.norm(y)
        y = self.activation(y)
        return y



class ConvStem(pl.LightningModule):
    def __init__(self,
                 in_channels: int,
                 size: tuple[int, int],
                 embedding_len: int,
                 **kwargs):
        super().__init__(**kwargs)

        layers = [ConvLayer(in_channels, in_channels, size, stride=2) for _ in range(4)]
        layers += [ConvLayer(in_channels, embedding_len, (1, 1), stride=1)]

        self.conv_layers = torch.nn.Sequential(*layers)

    def forward(self, x):
        y = x
        y = self.conv_layers(y)
        y = y.flatten(start_dim=2)
        #y = rearrange(y, "b e l -> b l e")
        y = y.permute(0, 2, 1)
        return y



# This function was taken from the following article (I did not care to figure out how to implement it myself): https://medium.com/data-science/vision-transformers-explained-a9d07147e4c8
def get_sinusoid_encoding(num_tokens, token_len):
    """ Make Sinusoid Encoding Table

        Args:
            num_tokens (int): number of tokens
            token_len (int): length of a token
            
        Returns:
            (torch.FloatTensor) sinusoidal position encoding table
    """

    def get_position_angle_vec(i):
        return [i / np.power(10000, 2 * (j // 2) / token_len) for j in range(token_len)]

    sinusoid_table = np.array([get_position_angle_vec(i) for i in range(num_tokens)])
    sinusoid_table[:, 0::2] = np.sin(sinusoid_table[:, 0::2])
    sinusoid_table[:, 1::2] = np.cos(sinusoid_table[:, 1::2]) 

    return torch.FloatTensor(sinusoid_table).unsqueeze(0)



class TransformerBlock(pl.LightningModule):
    def __init__(self,
                 embedding_len: int,
                 num_heads: int,
                 **kwargs):
        super().__init__(**kwargs)

        self.norm1 = torch.nn.LayerNorm(embedding_len)
        self.mha = torch.nn.MultiheadAttention(embed_dim=embedding_len, num_heads=num_heads)
        self.norm2 = torch.nn.LayerNorm(embedding_len)
        self.mlp = torch.nn.Linear(embedding_len, embedding_len)
        self.activation = torch.nn.GELU()

    def forward(self, x):
        y = x
        y = self.norm1(y)
        y = self.mha(y, y, y)[0]
        y = y + x
        x = y
        y = self.norm2(y)
        y = self.mlp(y)
        y = self.activation(y)
        return y + x



class Encoder(pl.LightningModule):
    def __init__(self,
                 embedding_len: int,
                 num_tokens: int,
                 num_blocks: int,
                 num_heads: int,
                 **kwargs):
        super().__init__(**kwargs)

        self.cls_token = torch.nn.Parameter(torch.zeros(1, 1, embedding_len))
        self.position_embedding = get_sinusoid_encoding(num_tokens+1, embedding_len)

        blocks = [TransformerBlock(embedding_len=embedding_len, num_heads=num_heads) for _ in range(num_blocks)]
        self.blocks = torch.nn.Sequential(*blocks)

    def forward(self, x):
        y = x
        y = torch.cat((y, self.cls_token.expand(y.shape[0], *self.cls_token.shape[1:])), dim=1)
        y = y + self.position_embedding
        y = self.blocks(y)
        return y

class ResidualLinearLayer(pl.LightningModule):
    def __init__(self,
                 size: int,
                 **kwargs):
        super().__init__(**kwargs)

        self.norm = torch.nn.LayerNorm(size)
        self.layer = torch.nn.Linear(size, size)
        self.activation = torch.nn.ReLU()

    def forward(self, x):
        y = x
        y = self.norm(y)
        y = self.layer(y)
        y = self.activation(y)
        return x + y

class ProjectionMLP(pl.LightningModule):
    def __init__(self,
                 input_size: int,
                 latent_size: int,
                 num_layers: int,
                 final_size: int,
                 **kwargs):
        super().__init__(**kwargs)

        self.projection = torch.nn.Linear(input_size, latent_size)

        layers = []
        for _ in range(num_layers):
            layers += [ResidualLinearLayer(latent_size)]
    
        self.layers = torch.nn.Sequential(*layers)

        self.output_layer = torch.nn.Linear(latent_size, final_size)

    def forward(self, x):
        y = x
        y = self.projection(y)
        y = self.layers(y)
        y = self.output_layer(y)
        return y


class Network(pl.LightningModule):
    def __init__(self,
                 k: int,
                 embedding_len: int = 128,
                 img_shape: tuple[int, int, int] = (3, 256, 256),
                 num_enc_blocks: int = 8,
                 num_enc_heads: int = 4,
                 instance_layer_size: int = 128,
                 cluster_layer_size: int = 128,
                 instance_temperature: float = 0.5,
                 cluster_temperature: float = 1.0,
                 num_instance_layers: int = 3,
                 num_cluster_layers: int = 3,
                 **kwargs):
        super().__init__(**kwargs)

        self.k = k

        self.stem = ConvStem(in_channels=img_shape[0], size=(3, 3), embedding_len=embedding_len)

        stem_output = self.stem(torch.zeros((2, *img_shape)))
        num_tokens = stem_output.shape[1]

        self.encoder = Encoder(embedding_len=embedding_len, num_tokens=num_tokens, num_blocks=num_enc_blocks, num_heads=num_enc_heads)
        encoder_output_size = self.encoder(stem_output).shape

        projection_input_len = encoder_output_size[1] * encoder_output_size[2]
        self.instance_mlp = ProjectionMLP(projection_input_len, instance_layer_size, num_instance_layers, instance_layer_size)
        self.cluster_mlp = ProjectionMLP(projection_input_len, cluster_layer_size, num_instance_layers, k)

        self.cluster_activation = torch.nn.Softmax(dim=1)

        self.instance_info_nce = InfoNCE(temperature=instance_temperature)
        self.cluster_info_nce = InfoNCE(temperature=cluster_temperature)


    def forward(self, x):
        y = x
        y = self.stem(y)
        y = self.encoder(y)
        y = y.flatten(start_dim=1)
        
        y_instance = self.instance_mlp(y)
        y_cluster = torch.clamp(self.cluster_activation(self.cluster_mlp(y)), min=1e-8)

        return (y_instance, y_cluster)

    def instance_loss(self, a, b):
        loss = (self.instance_info_nce(a, b) + self.instance_info_nce(b, a)) / 2
        return loss

    def cluster_loss(self, a, b):
        # We want to compare across each cluster
        a = rearrange(a, "b c -> c b")
        b = rearrange(b, "b c -> c b")

        nce_loss = self.cluster_info_nce(a, b) + self.cluster_info_nce(b, a)
        entropy_a = torch.distributions.Categorical(a).entropy().mean()
        entropy_b = torch.distributions.Categorical(b).entropy().mean()
        
        loss = nce_loss - entropy_a - entropy_b
        return loss

    def configure_optimizers(self):
        optimizer = torch.optim.AdamW(self.parameters(), lr=0.001)
        return optimizer


    def training_step(self, batch):
        x_a, x_b = batch

        instance_a, cluster_a  = self.forward(x_a)
        instance_b, cluster_b = self.forward(x_b)

        instance_loss = self.instance_loss(instance_a, instance_b)
        cluster_loss = self.cluster_loss(cluster_a, cluster_b)

        loss = instance_loss + cluster_loss

        self.log("loss", loss, on_epoch=True)
        self.log("instance_loss", instance_loss, on_epoch=True)
        self.log("cluster_loss", cluster_loss, on_epoch=True)

        return loss
