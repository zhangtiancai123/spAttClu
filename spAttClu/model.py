import torch
import torch.nn as nn
import torch.nn.functional as F
from torch.nn.parameter import Parameter
from torch.nn.modules.module import Module
import math

class GATLayer(Module):
    def __init__(self, in_features, out_features, dropout=0.0, alpha=0.2, concat=True):
        super(GATLayer, self).__init__()
        self.in_features = in_features
        self.out_features = out_features
        self.dropout = dropout
        self.alpha = alpha
        self.concat = concat

        self.W = Parameter(torch.zeros(size=(in_features, out_features)))
        nn.init.xavier_uniform_(self.W.data, gain=1.414)
        
        self.a = Parameter(torch.zeros(size=(2 * out_features, 1)))
        nn.init.xavier_uniform_(self.a.data, gain=1.414)

        self.leakyrelu = nn.LeakyReLU(self.alpha)

    def forward(self, h, adj, dist_weight=None):
        Wh = torch.mm(h, self.W)  # h.shape: (N, in_features), Wh.shape: (N, out_features)
        e = self._prepare_attentional_mechanism_input(Wh)
        
        # Apply spatial distance weighting if provided
        if dist_weight is not None:
            e = e * dist_weight
        
        zero_vec = -9e15 * torch.ones_like(e)
        attention = torch.where(adj > 0, e, zero_vec)
        attention = F.softmax(attention, dim=1)
        attention = F.dropout(attention, self.dropout, training=self.training)
        h_prime = torch.matmul(attention, Wh)

        if self.concat:
            return F.elu(h_prime), attention
        else:
            return h_prime, attention

    def _prepare_attentional_mechanism_input(self, Wh):
        Wh1 = torch.matmul(Wh, self.a[:self.out_features, :])
        Wh2 = torch.matmul(Wh, self.a[self.out_features:, :])
        e = Wh1 + Wh2.T
        return self.leakyrelu(e)

class Discriminator(nn.Module):
    def __init__(self, n_h):
        super(Discriminator, self).__init__()
        self.f_k = nn.Bilinear(n_h, n_h, 1)

        for m in self.modules():
            self.weights_init(m)

    def weights_init(self, m):
        if isinstance(m, nn.Bilinear):
            torch.nn.init.xavier_uniform_(m.weight.data)
            if m.bias is not None:
                m.bias.data.fill_(0.0)

    def forward(self, c, h_pl, h_mi, s_bias1=None, s_bias2=None):
        c_x = c.expand_as(h_pl)  
        sc_1 = self.f_k(h_pl, c_x)
        sc_2 = self.f_k(h_mi, c_x)

        if s_bias1 is not None:
            sc_1 += s_bias1
        if s_bias2 is not None:
            sc_2 += s_bias2

        logits = torch.cat((sc_1, sc_2), 1)

        return logits
    
class AvgReadout(nn.Module):
    def __init__(self):
        super(AvgReadout, self).__init__()

    def forward(self, emb, mask=None):
        vsum = torch.mm(mask, emb)
        row_sum = torch.sum(mask, 1)
        row_sum = row_sum.expand((vsum.shape[1], row_sum.shape[0])).T
        global_emb = vsum / row_sum 
        return F.normalize(global_emb, p=2, dim=1) 
    
class Encoder(Module):
    def __init__(self, in_features, out_features, graph_neigh, dist_weight, dropout=0.0, act=F.relu):
        super(Encoder, self).__init__()
        self.in_features = in_features
        self.out_features = out_features
        self.graph_neigh = graph_neigh
        self.dist_weight = dist_weight
        self.dropout = dropout
        self.act = act
        
        # GAT layers for encoding and decoding
        self.gat_encoder = GATLayer(in_features, out_features, dropout)
        self.gat_decoder = GATLayer(out_features, in_features, dropout)
        
        self.disc = Discriminator(self.out_features)
        self.sigm = nn.Sigmoid()
        self.read = AvgReadout()
        
        # Flag to control sparse loss computation
        self.use_sparse_loss = True
        
    def compute_sparse_loss(self, emb, attention):
        """
        使用稀疏操作计算空间损失，避免创建全矩阵
        """
        if not self.use_sparse_loss:
            return torch.tensor(0.0).to(emb.device)
        
        # 获取邻接矩阵的非零元素索引
        indices = torch.nonzero(attention, as_tuple=False).t()
        if indices.size(1) == 0:
            return torch.tensor(0.0).to(emb.device)
        
        rows, cols = indices[0], indices[1]
        
        # 只计算非零位置的差异
        diff = emb[rows] - emb[cols]
        loss_per_edge = torch.sum(diff**2, dim=1)
        weighted_loss = attention[rows, cols] * loss_per_edge
        
        # 分批处理以进一步减少显存使用
        batch_size = 1024  # 根据显存调整
        num_edges = rows.size(0)
        total_loss = 0.0
        
        for i in range(0, num_edges, batch_size):
            end_idx = min(i + batch_size, num_edges)
            batch_rows = rows[i:end_idx]
            batch_cols = cols[i:end_idx]
            
            # 只计算当前批次的差异
            batch_diff = emb[batch_rows] - emb[batch_cols]
            batch_loss = torch.sum(batch_diff**2, dim=1)
            batch_weighted_loss = attention[batch_rows, batch_cols] * batch_loss
            total_loss += torch.sum(batch_weighted_loss)
        
        spatial_loss = total_loss / emb.size(0)
        return spatial_loss

    def forward(self, feat, feat_a, adj):
        # Encoder with GAT
        z, enc_attention = self.gat_encoder(feat, adj, self.dist_weight)
        hiden_emb = z
        
        # Decoder with GAT (symmetric)
        h, dec_attention = self.gat_decoder(z, adj, self.dist_weight)
        
        # Save attention weights for spatial loss
        self.dec_attention = dec_attention
        self.spatial_loss = self.compute_sparse_loss(z, dec_attention)
        
        emb = self.act(z)
        
        # For augmented features
        z_a, _ = self.gat_encoder(feat_a, adj, self.dist_weight)
        emb_a = self.act(z_a)
        
        # Context aggregation with attention weights
        g = self.read(emb, self.graph_neigh) 
        g = self.sigm(g)  

        g_a = self.read(emb_a, self.graph_neigh)
        g_a = self.sigm(g_a)  

        ret = self.disc(g, emb, emb_a)  
        ret_a = self.disc(g_a, emb_a, emb) 
        
        return hiden_emb, h, ret, ret_a
    
class Encoder_sparse(Module):
    """
    Sparse version of Encoder
    """
    def __init__(self, in_features, out_features, graph_neigh, dist_weight, dropout=0.0, act=F.relu):
        super(Encoder_sparse, self).__init__()
        self.in_features = in_features
        self.out_features = out_features
        self.graph_neigh = graph_neigh
        self.dist_weight = dist_weight
        self.dropout = dropout
        self.act = act
        
        # GAT layers for sparse data
        self.gat_encoder = GATLayer(in_features, out_features, dropout)
        self.gat_decoder = GATLayer(out_features, in_features, dropout)
        
        self.disc = Discriminator(self.out_features)
        self.sigm = nn.Sigmoid()
        self.read = AvgReadout()
        
        # Flag to control sparse loss computation
        self.use_sparse_loss = True
        
    def compute_sparse_loss(self, emb, attention):
        """
        使用稀疏操作计算空间损失，避免创建全矩阵
        """
        if not self.use_sparse_loss:
            return torch.tensor(0.0).to(emb.device)
        
        # 获取邻接矩阵的非零元素索引
        indices = torch.nonzero(attention, as_tuple=False).t()
        if indices.size(1) == 0:
            return torch.tensor(0.0).to(emb.device)
        
        rows, cols = indices[0], indices[1]
        
        # 只计算非零位置的差异
        diff = emb[rows] - emb[cols]
        loss_per_edge = torch.sum(diff**2, dim=1)
        weighted_loss = attention[rows, cols] * loss_per_edge
        
        # 分批处理以进一步减少显存使用
        batch_size = 1024  # 根据显存调整
        num_edges = rows.size(0)
        total_loss = 0.0
        
        for i in range(0, num_edges, batch_size):
            end_idx = min(i + batch_size, num_edges)
            batch_rows = rows[i:end_idx]
            batch_cols = cols[i:end_idx]
            
            # 只计算当前批次的差异
            batch_diff = emb[batch_rows] - emb[batch_cols]
            batch_loss = torch.sum(batch_diff**2, dim=1)
            batch_weighted_loss = attention[batch_rows, batch_cols] * batch_loss
            total_loss += torch.sum(batch_weighted_loss)
        
        spatial_loss = total_loss / emb.size(0)
        return spatial_loss

    def forward(self, feat, feat_a, adj):
        # Encoder with GAT
        z, enc_attention = self.gat_encoder(feat, adj, self.dist_weight)
        hiden_emb = z
        
        # Decoder with GAT
        h, dec_attention = self.gat_decoder(z, adj, self.dist_weight)
        
        # Save attention weights for spatial loss
        self.dec_attention = dec_attention
        self.spatial_loss = self.compute_sparse_loss(z, dec_attention)
        
        emb = self.act(z)
        
        # For augmented features
        z_a, _ = self.gat_encoder(feat_a, adj, self.dist_weight)
        emb_a = self.act(z_a)
        
        g = self.read(emb, self.graph_neigh)
        g = self.sigm(g)
        
        g_a = self.read(emb_a, self.graph_neigh)
        g_a =self.sigm(g_a)       
       
        ret = self.disc(g, emb, emb_a)  
        ret_a = self.disc(g_a, emb_a, emb)
        
        return hiden_emb, h, ret, ret_a     

class Encoder_sc(torch.nn.Module):
    def __init__(self, dim_input, dim_output, dropout=0.0, act=F.relu):
        super(Encoder_sc, self).__init__()
        self.dim_input = dim_input
        self.dim1 = 256
        self.dim2 = 64
        self.dim3 = 32
        self.act = act
        self.dropout = dropout
        
        self.weight1_en = Parameter(torch.FloatTensor(self.dim_input, self.dim1))
        self.weight2_en = Parameter(torch.FloatTensor(self.dim1, self.dim2))
        self.weight3_en = Parameter(torch.FloatTensor(self.dim2, self.dim3))
        
        self.weight1_de = Parameter(torch.FloatTensor(self.dim3, self.dim2))
        self.weight2_de = Parameter(torch.FloatTensor(self.dim2, self.dim1))
        self.weight3_de = Parameter(torch.FloatTensor(self.dim1, self.dim_input))
      
        self.reset_parameters()

    def reset_parameters(self):
        torch.nn.init.xavier_uniform_(self.weight1_en)
        torch.nn.init.xavier_uniform_(self.weight1_de)
        torch.nn.init.xavier_uniform_(self.weight2_en)
        torch.nn.init.xavier_uniform_(self.weight2_de)
        torch.nn.init.xavier_uniform_(self.weight3_en)
        torch.nn.init.xavier_uniform_(self.weight3_de)
        
    def forward(self, x):
        x = F.dropout(x, self.dropout, self.training)
        
        x = torch.mm(x, self.weight1_en)
        x = torch.mm(x, self.weight2_en)
        x = torch.mm(x, self.weight3_en)
        
        x = torch.mm(x, self.weight1_de)
        x = torch.mm(x, self.weight2_de)
        x = torch.mm(x, self.weight3_de)
        
        return x
    
class Encoder_map(torch.nn.Module):
    def __init__(self, n_cell, n_spot):
        super(Encoder_map, self).__init__()
        self.n_cell = n_cell
        self.n_spot = n_spot
          
        self.M = Parameter(torch.FloatTensor(self.n_cell, self.n_spot))
        self.reset_parameters()

    def reset_parameters(self):
        torch.nn.init.xavier_uniform_(self.M)
        
    def forward(self):
        x = self.M
        return x 