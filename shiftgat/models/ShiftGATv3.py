from shiftgat.common import *
from shiftgat.models.EquivariantAttentionLayer import EquivariantAttentionLayer
from shiftgat.models._mlp import _mlp


class ShiftGATv3(nn.Module):
    def __init__(self, atom_dim=55, bond_dim=7, ring_dim=2, 
                 hidden_dim=128, heads=8, num_layers=6, dropout=0.25):
        super().__init__()
        
        # Input projections
        self.atom_proj = nn.Sequential(Linear(atom_dim, hidden_dim), nn.SiLU())
        self.ring_proj = nn.Sequential(Linear(ring_dim, hidden_dim), nn.SiLU())
        
        # Equivariant Transformer Blocks
        self.layers = nn.ModuleList([
            EquivariantAttentionLayer(hidden_dim, bond_dim, heads, dropout)
            for _ in range(num_layers)
        ])
        
        # Hierarchical Bipartite Communication (Atom <-> Ring)
        self.atom2ring_msg = nn.Sequential(Linear(hidden_dim, hidden_dim), nn.SiLU())
        self.ring2atom_msg = nn.Sequential(Linear(hidden_dim, hidden_dim), nn.SiLU())
        
        self.ring_update = nn.GRUCell(hidden_dim, hidden_dim)
        self.atom_cycle_update = nn.GRUCell(hidden_dim, hidden_dim)
        
        # Global context and MLP heads
        self.global_proj = nn.Sequential(Linear(hidden_dim, hidden_dim), nn.SiLU())

        # Extension 1: learnable projection of the physics ring-current bias scalar
        # onto the hidden message space.  The linear layer learns the effective
        # e²/4πmₑ scale and sign convention jointly with the rest of training.
        self.ring_physics_proj = Linear(1, hidden_dim, bias=False)

        self.head_1h = _mlp(hidden_dim * 2, (0.5, 0.25, 0.125), dropout)
        self.head_13c = _mlp(hidden_dim * 2, (0.5, 0.25, 0.125), dropout)

    def forward(self, batch):
        h = self.atom_proj(batch.x)
        pos = batch.pos
        
        # Project ring features if they exist in the batch
        if batch.ring_x.numel() > 0:
            h_ring = self.ring_proj(batch.ring_x)
        else:
            h_ring = torch.empty((0, h.size(-1)), device=h.device)

        from torch_scatter import scatter_mean, scatter_add

        # Main Message Passing Loop
        for layer in self.layers:
            # 1. Equivariant Atom-Atom Communication
            h, pos = layer(h, pos, batch.edge_index, batch.edge_attr)
            
            # 2. Hierarchical Cycle Communication (if rings exist)
            if h_ring.numel() > 0 and batch.edge_index_a2r.numel() > 0:
                src_a, dst_r = batch.edge_index_a2r
                src_r, dst_a = batch.edge_index_r2a
                
                # Atom -> Ring pooling (aggregates pi-electron systems)
                a2r_messages = self.atom2ring_msg(h[src_a])

                # ── Extension 1: inject the immutable ring-current physics bias ──
                # ring_physics_bias[e] = (1/r³)(3cos²θ−1) for each atom-ring pair.
                # Projecting it to hidden_dim lets the model learn the effective
                # McConnell constant while respecting the physical geometry exactly.
                if hasattr(batch, "ring_physics_bias") and batch.ring_physics_bias.numel() > 0:
                    physics_bias_h = self.ring_physics_proj(
                        batch.ring_physics_bias.unsqueeze(-1).float()
                    )                                            # [E_a2r, hidden_dim]
                    a2r_messages = a2r_messages + physics_bias_h

                pooled_to_ring = scatter_mean(a2r_messages, dst_r, dim=0, dim_size=h_ring.size(0))
                h_ring = self.ring_update(pooled_to_ring, h_ring)
                
                # Ring -> Atom broadcast (applies macroscopic ring current)
                r2a_messages = self.ring2atom_msg(h_ring[src_r])
                broadcast_to_atom = scatter_add(r2a_messages, dst_a, dim=0, dim_size=h.size(0))
                h = self.atom_cycle_update(broadcast_to_atom, h)

        # 3. Global Readout
        if hasattr(batch, 'batch') and batch.batch is not None:
            from torch_geometric.nn import global_mean_pool
            g = global_mean_pool(h, batch.batch)
            g_ctx = self.global_proj(g[batch.batch])
        else:
            g = h.mean(dim=0, keepdim=True)
            g_ctx = self.global_proj(g.expand_as(h))
            
        out = torch.cat([h, g_ctx], dim=-1)
        
        return self.head_1h(out).squeeze(-1), self.head_13c(out).squeeze(-1)

    @torch.no_grad()
    def get_embeddings(self, batch):
        h = self.atom_proj(batch.x)
        pos = batch.pos
        if batch.ring_x.numel() > 0:
            h_ring = self.ring_proj(batch.ring_x)
        else:
            h_ring = torch.empty((0, h.size(-1)), device=h.device)

        from torch_scatter import scatter_mean, scatter_add
        for layer in self.layers:
            h, pos = layer(h, pos, batch.edge_index, batch.edge_attr)
            if h_ring.numel() > 0 and batch.edge_index_a2r.numel() > 0:
                src_a, dst_r = batch.edge_index_a2r
                src_r, dst_a = batch.edge_index_r2a
                a2r_messages = self.atom2ring_msg(h[src_a])
                # Extension 1: physics bias (same as forward)
                if hasattr(batch, "ring_physics_bias") and batch.ring_physics_bias.numel() > 0:
                    physics_bias_h = self.ring_physics_proj(
                        batch.ring_physics_bias.unsqueeze(-1).float()
                    )
                    a2r_messages = a2r_messages + physics_bias_h
                pooled_to_ring = scatter_mean(a2r_messages, dst_r, dim=0, dim_size=h_ring.size(0))
                h_ring = self.ring_update(pooled_to_ring, h_ring)
                r2a_messages = self.ring2atom_msg(h_ring[src_r])
                broadcast_to_atom = scatter_add(r2a_messages, dst_a, dim=0, dim_size=h.size(0))
                h = self.atom_cycle_update(broadcast_to_atom, h)
        return h
