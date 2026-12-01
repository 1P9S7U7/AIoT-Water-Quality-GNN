"""GRU and spatio-temporal GNN models."""
import torch
from torch import nn

class GraphConv(nn.Module):
    def __init__(self, in_features, out_features):
        super().__init__(); self.linear = nn.Linear(in_features, out_features)
    def forward(self, x, adj):
        return torch.relu(self.linear(torch.einsum('ij,btjf->btif', adj, x)))

class STGNN(nn.Module):
    def __init__(self, features=4, hidden=32, horizon=1):
        super().__init__(); self.gcn=GraphConv(features, hidden); self.gru=nn.GRU(hidden, hidden, batch_first=True); self.head=nn.Linear(hidden, features*horizon); self.horizon=horizon
    def forward(self, x, adj):
        z=self.gcn(x, adj); b,t,n,h=z.shape; z=z.permute(0,2,1,3).reshape(b*n,t,h); out,_=self.gru(z); y=self.head(out[:,-1]).reshape(b,n,self.horizon,-1); return y[:,:,-1]

class GRUBaseline(nn.Module):
    def __init__(self, features=4, hidden=32):
        super().__init__(); self.gru=nn.GRU(features, hidden, batch_first=True); self.head=nn.Linear(hidden, features)
    def forward(self, x, adj=None):
        # Average available nodes to produce a station-agnostic baseline.
        z=x.mean(dim=2); y,_=self.gru(z); return self.head(y[:,-1]).unsqueeze(1).expand(-1,x.shape[2],-1)
