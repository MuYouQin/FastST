import torch
import torch.nn as nn
import torch.nn.functional as F 


class EmbeddingLayer(nn.Module):
    def __init__(self, in_dim=12, node_num=170, feature_num=2, n_feature=[288,7], n_emb=32, p=0.05):
        super().__init__()

        self.in_dim = in_dim
        self.feature_num = feature_num
        self.n_feature = n_feature
        self.node_num = node_num
        self.n_emb = n_emb
    
        self.emb_1 = nn.Parameter(torch.empty(n_feature[0], n_emb))
        self.emb_2 = nn.Parameter(torch.empty(n_feature[1], n_emb))
        nn.init.xavier_uniform_(self.emb_1)
        nn.init.xavier_uniform_(self.emb_2)

        self.emb_node = nn.Parameter(torch.empty(node_num, n_emb))
        nn.init.xavier_uniform_(self.emb_node)

        self.reg_layer = EmbeddingRegularization(p, n_emb)


    def forward(self, emb_x):       # b, T, N, f
        batch_size = emb_x.shape[0]

        tod_idx = (emb_x[:,-self.in_dim:,:,0] * self.n_feature[0])
        dow_idx = (emb_x[:,-self.in_dim:,:,1] * self.n_feature[1])
        
        emb_tod = self.emb_1[
            tod_idx.type(torch.LongTensor)
        ]
        emb_dow = self.emb_2[
            dow_idx.type(torch.LongTensor)
        ]
        emb_node = self.emb_node[:self.node_num]

        emb_node = self.reg_layer(emb_node)

        emb_t = emb_tod + emb_dow

        emb = emb_t + emb_node.expand(batch_size, self.in_dim, *emb_node.shape)

        return emb, emb_t, emb_node
    
    

class SpatialAttention(nn.Module):
    # Assume the input shape is (batch_size, temporal_dim, spatial_dim, feature_num)
    def __init__(self, in_dim=12, node_num=170, n_hid=128, dropout=0.02, feed_forward_dim=256):
        super().__init__()
        self.in_dim = in_dim
        self.n_hid = n_hid

        self.FC_Q = nn.Linear(n_hid, n_hid, bias=False)
        self.FC_K = nn.Linear(n_hid, n_hid, bias=False)
        self.FC_V = nn.Linear(n_hid, n_hid, bias=False)

        self.dropout1 = nn.Dropout(dropout)
        self.dropout2 = nn.Dropout(dropout)
        self.ln1 = nn.LayerNorm(n_hid)
        self.ln2 = nn.LayerNorm(n_hid)

        self.mlp = nn.Sequential(
            nn.Linear(n_hid, feed_forward_dim),
            nn.ReLU(),
            nn.Linear(feed_forward_dim, n_hid),
        )



    def forward(self, q, k, v):       # b, T, N, dh 
        residual = q

        query = self.FC_Q(q)     
        key = self.FC_K(k)
        value = self.FC_V(v)

        query = F.softmax(query / (self.n_hid ** 0.5), dim=-1)
        key = F.softmax(key / (self.n_hid ** 0.5), dim=-1)

        kv = torch.einsum("btnx,btny->btxy", (key, value))
        qkv = torch.einsum("btnx,btxy->btny", (query, (kv)))
        #k1 = key.transpose(-1,-2) @ torch.ones_like(value)
        #qk = query @ k1
        z = qkv #/ qk

        output = z + residual

        output = self.ln1(output)
        output = self.dropout1(output)

        residual = output
        output = self.mlp(output)     # b, T, N, dh 
        output = output + residual

        output = self.ln2(output)
        output = self.dropout2(output)

        return output

    

class GateFusionLayer(nn.Module):
    def __init__(self, n_hid=128):
        super().__init__()

        self.fc1 = nn.Linear(n_hid,n_hid)
        self.fc2 = nn.Linear(n_hid,n_hid)

        self.gate_fc = nn.Linear(2*n_hid, n_hid)
    
    def forward(self, h1, h2):
        gate1 = torch.tanh(self.fc1(h1))
        gate2 = torch.tanh(self.fc2(h2))
        gate = torch.cat([gate1, gate2], dim=-1)     # b, 1, N, 2hid
        gate = torch.sigmoid(self.gate_fc(gate))

        h = gate * h1 + (1-gate) * h2
        return h

    

class FastST(nn.Module):
    def __init__(self, in_dim=12, out_dim=12, node_num=170, n_hid=128, layers=1, feature_num=2, dropout=0.02, tod=288):
        super().__init__()
        self.layers = layers

        self.emb_block = EmbeddingBlock(
            in_dim=in_dim, n_hid=n_hid, node_num=node_num, 
            feature_num=feature_num, dropout=dropout, tod=tod,
        )

        self.cross_attns_1 = nn.ModuleList()
        self.cross_attns_2 = nn.ModuleList()
        
        for i in range(layers):
            self.cross_attns_1.append(SpatialAttention(
                in_dim=1, node_num=node_num, n_hid=n_hid, 
                feed_forward_dim=2*n_hid, dropout=dropout
            ))
            self.cross_attns_2.append(SpatialAttention(
                in_dim=1, node_num=node_num, n_hid=n_hid, 
                feed_forward_dim=2*n_hid, dropout=dropout
            ))
        
        self.out_block = OutputBlock(out_dim=out_dim, n_hid=n_hid)
        
        self.res_block = ResidualBlock(
            in_dim=in_dim, out_dim=out_dim, n_hid=n_hid, node_num=node_num, feature_num=feature_num
        )

        
    def forward(self, x):   # b, T, N, 1+f     
        h1, h2 = self.emb_block(x)
        residual = self.res_block(x)
    
        for i in range(self.layers):
            h1, h2 = self.cross_attns_1[i](h1, h2, h2), self.cross_attns_2[i](h2, h1, h1)
            #h1, h2 = self.cross_attns_1[i](h1,h1,h1), self.cross_attns_2[i](h2,h2,h2)

        output = self.out_block(h1, h2)

        output = output + residual      # b, 1, N, T 

        return output.permute(0,3,2,1)


class EmbeddingBlock(nn.Module):
    def __init__(self, in_dim=12, n_hid=128, node_num=170, feature_num=2, dropout=0.02, tod=288):
        super().__init__()

        self.emb_conv = nn.Linear(in_dim, n_hid)

        n_feature_list = [tod,7,30]
        self.emb_layer = EmbeddingLayer(
            in_dim=1, node_num=node_num,
            feature_num=feature_num, n_feature=n_feature_list[:feature_num],
            n_emb=n_hid, p=dropout
        )

        self.fc1 = nn.Linear(n_hid, n_hid)
        self.fc2 = nn.Linear(n_hid, n_hid)

    def forward(self, x):   # b, T, N, 1+f
        emb,_,_ = self.emb_layer(x[...,1:])                         # b, 1, N, nhid
        h = x[...,:1].permute(0,3,2,1)
        h = self.emb_conv(h)
        h = h + emb
        h1 = self.fc1(h)
        h2 = self.fc2(h)

        return h1, h2


class ResidualBlock(nn.Module):
    def __init__(self, in_dim=12, out_dim=12, n_hid=128, node_num=170, feature_num=2):
        super().__init__()
        self.in_dim = in_dim
        self.node_num = node_num
        self.feature_num = feature_num

        self.residual_layer = nn.Sequential(
            nn.Linear((feature_num+1)*in_dim, n_hid),
            nn.Linear(n_hid, n_hid),
            nn.Linear(n_hid, out_dim),
        )

    def forward(self, x):
        h = x.permute(0,2,1,3).contiguous()
        h = h.view(-1, self.node_num, self.in_dim*(self.feature_num+1))
        residual = self.residual_layer(h).unsqueeze(1)

        return residual


class OutputBlock(nn.Module):
    def __init__(self, out_dim=12, n_hid=128):
        super().__init__()

        self.gate_layer = GateFusionLayer(n_hid=n_hid)
        self.out_layer = nn.Linear(n_hid, out_dim)


    def forward(self, h1, h2):
        h = self.gate_layer(h1, h2)
        output = self.out_layer(h)

        return output



class EmbeddingRegularization(nn.Module):
    def __init__(self, p=0.1, d_model=256):
        super().__init__()
        self.p = p
        self.alpha = 0.1



    def forward(self, embeddings):
        if not self.training or self.p == 0:
            return embeddings
        
        node_num, emb_dim = embeddings.shape
        device = embeddings.device
        
        replace_mask = torch.rand(node_num, 1, device=device) < self.p
        
        random_idx = torch.randint(0, node_num, (node_num,), device=device)
        random_emb = embeddings[random_idx]
        
        return torch.where(replace_mask, random_emb, embeddings)


