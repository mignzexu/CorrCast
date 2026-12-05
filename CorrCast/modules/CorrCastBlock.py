# refer to the code from PoolFormer, Thanks!
# https://github.com/sail-sg/poolformer/blob/main/models/poolformer.py

import torch
import torch.nn as nn
import torch.nn.functional as F
from timm.models.layers import DropPath, trunc_normal_


class GroupNorm(nn.GroupNorm):
    """
    Group Normalization with 1 group.
    Input: tensor in shape [B, C, H, W]
    """
    def __init__(self, num_channels, **kwargs):
        super().__init__(1, num_channels, **kwargs)

class MinPool2d(nn.Module):
    """
    最小池化操作的实现
    通过对输入取负，使用MaxPool2d，然后再取负来实现
    """
    def __init__(self, kernel_size, stride=None, padding=0):
        super().__init__()
        self.maxpool = nn.MaxPool2d(kernel_size, stride, padding)

    def forward(self, x):
        return -self.maxpool(-x)

class Channel_Pooling(nn.Module):   
    def __init__(self, dim):
        super().__init__()
        self.avg_pool = nn.AdaptiveAvgPool2d(1)
        self.fc = nn.Sequential(
            nn.Linear(dim, dim, bias=False), # reduction
            nn.ReLU(True),
            nn.Linear(dim , dim, bias=False), # expansion
            nn.Sigmoid()
        )
    def forward(self, x):
        b, c, _, _ = x.size()
        se_atten = self.avg_pool(x).view(b, c)
        se_atten = self.fc(se_atten).view(b, c, 1, 1)
        return se_atten
    
    
class MDSAModule(nn.Module):
    def __init__(self, dim):
        super().__init__()
        self.dim = dim
        self.Dconv_1 = nn.Conv2d(dim, dim, kernel_size=3, stride=1, padding="same", groups=dim, dilation=1)
        self.Dconv_2 = nn.Conv2d(dim, dim, kernel_size=3, stride=1, padding="same", groups=dim, dilation=2)   
        self.Dconv_3 = nn.Conv2d(dim, dim, kernel_size=3, stride=1, padding="same", groups=dim, dilation=3)   
        self.cat_conv1 = nn.Conv2d(dim * 3, dim * 16, kernel_size=1, stride=1, padding=0, groups=dim)
        self.cat_conv2 = nn.Conv2d(dim * 2, dim, kernel_size=1, stride=1, padding=0, groups=dim)

    def forward(self, x):
        
        x1 = self.Dconv_1(x)
        x2 = self.Dconv_2(x)
        x3 = self.Dconv_3(x)
        m = torch.stack([x1, x2, x3], dim=2)  # [B, C, 3, H, W]
        m = m.flatten(1,2)
        m = F.gelu(self.cat_conv1(m))  # [B, C*16, H, W]
        m = m.unflatten(1, (self.dim, 16))  # [B, C, 16, H, W]
        max_pool = torch.max(m, dim=2).values  # [B, C, H, W]
        avg_pool = torch.mean(m, dim=2) # [B, C, H, W]
        out = torch.stack([max_pool, avg_pool], dim=2)  # [B, C, 2, H, W]
        out = out.flatten(1,2)  # [B, C*2, H, W]
        out = F.sigmoid(self.cat_conv2(out))  # [B, C, H, W]
        x = x * out  # [B, C, H, W]
        return x



class STPModule(nn.Module):
    """
    Implementation of pooling for PoolFormer
    --pool_size: pooling size +o
    """
    def __init__(self, dim, pool_size=3):
        super().__init__()
        self.conv0 = nn.Conv2d(
            3 * dim, 16 * dim, kernel_size=1, stride=1, padding=0, groups=dim)
        self.conv1 = nn.Conv2d(
            16 * dim, dim, kernel_size=1, stride=1, padding=0, groups=dim)
        self.avg_pool = nn.AvgPool2d(
            pool_size, stride=1, padding=pool_size//2, count_include_pad=True)
        self.max_pool = nn.MaxPool2d(
            pool_size, stride=1, padding=pool_size//2)
        self.min_pool = MinPool2d(
            pool_size, stride=1, padding=pool_size//2)
        self.instnorm_1 = nn.InstanceNorm2d(16*dim, affine=True)
        self.instnorm_2 = nn.InstanceNorm2d(dim, affine=True)

    def forward(self, x):
        avg_x = self.avg_pool(x)
        max_x = self.max_pool(x)
        min_x = self.min_pool(x)
        # gate = torch.stack([max_x, min_x], dim=2)  # [B, C, 3, H, W]
        # gate = gate.mean(2)  # [B, C, H, W]
        # gate = F.sigmoid(self.instnorm_2(avg_x - gate))  # [B, C, H, W]
        att = torch.stack([max_x, avg_x, min_x], dim=2)  # [B, C, 3, H, W]
        att = att.flatten(1,2)  # [B, C*3, H, W]
        att = F.gelu(self.instnorm_1(self.conv0(att)))   # [B, C*3, H, W]
        # att = self.conv1(att) * gate   # [B, C, H, W]
        att = self.conv1(att)
        result = att - x
        return result


class STFModule(nn.Module):
    def __init__(self, in_features,  mlp_redio, hidden_features=None, 
                 out_features=None, act_layer=nn.GELU, drop=0.):
        super().__init__()
        out_features = out_features or in_features
        hidden_features = hidden_features or in_features
        self.fc1 = nn.Conv2d(in_features, hidden_features, 1)
        self.act = act_layer()
        self.fc2 = nn.Conv2d(hidden_features, out_features, 1)
        self.drop = nn.Dropout(drop)

        self.dwconv_up = nn.Conv2d(in_features, hidden_features, kernel_size=5, bias=False, groups=in_features, padding="same")
        self.avg_pool = nn.AdaptiveAvgPool2d(1)
        self.mlp_redio = int(mlp_redio)
        self.in_features = in_features

        self.apply(self._init_weights)

    def _init_weights(self, m):
        if isinstance(m, nn.Conv2d):
            trunc_normal_(m.weight, std=.02)
            if m.bias is not None:
                nn.init.constant_(m.bias, 0)

    def forward(self, x):

        mlp = self.fc1(x)
        dw_up = self.dwconv_up(x)
        mlp = self.act(mlp)
        dw_up = dw_up * F.sigmoid(self.avg_pool(mlp))

        dw_up = dw_up.unflatten(1, (self.in_features, self.mlp_redio))  #BCDHW
        dw_up = F.sigmoid(torch.mean(dw_up, dim=2)) # [B, C, H, W]
        mlp = self.fc2(mlp)
        mlp = mlp * dw_up

        return mlp



class CorrCastBlock(nn.Module):
   
    def __init__(self, dim, pool_size=3, mlp_ratio=4., drop=0., drop_path=0.,
                 init_value=1e-5, 
                #  act_layer=nn.SiLU, 
                 act_layer=nn.GELU,
                 norm_layer=GroupNorm):
        super().__init__()

        self.norm1 = norm_layer(dim)
        self.channel_pooling = Channel_Pooling(dim)
        self.msse = MDSAModule(dim)
        self.token_mixer = STPModule(dim, pool_size)
        self.norm2 = norm_layer(dim)
        mlp_hidden_dim = int(dim * mlp_ratio)
        self.mlp = STFModule(in_features=dim, mlp_redio=mlp_ratio, hidden_features=mlp_hidden_dim, 
                       act_layer=act_layer, drop=drop)
        self.drop_path = DropPath(drop_path) if drop_path > 0. else nn.Identity()
        self.layer_scale_1 = nn.Parameter(init_value * torch.ones((dim)), requires_grad=True)
        self.layer_scale_2 = nn.Parameter(init_value * torch.ones((dim)), requires_grad=True)

    def forward(self, x):

        m = self.msse(self.norm1(x))
        x = x + self.drop_path(
            self.layer_scale_1.unsqueeze(-1).unsqueeze(-1) * self.token_mixer(m) * self.channel_pooling(m))

        x = x + self.drop_path(
            self.layer_scale_2.unsqueeze(-1).unsqueeze(-1) * self.mlp(self.norm2(x)))
        return x
