"""Temporal memory, sparse message aggregation and link scoring."""

import torch
import torch.nn as nn
import torch.nn.functional as F

# --- Global hyperparam for neighbor sampling ---
NUM_NEIGHBORS = 10


class TimeEncoder(nn.Module):
    """Encode a scalar time gap to a vector, later reduced to a scalar gate."""

    def __init__(self, time_dim: int):
        super().__init__()
        self.linear = nn.Linear(1, time_dim)

    def forward(self, t: torch.Tensor) -> torch.Tensor:
        return self.linear(t.unsqueeze(-1))


class Memory(nn.Module):
    def __init__(self, num_nodes: int, memory_dim: int):
        super().__init__()
        self.num_nodes = num_nodes
        self.memory_dim = memory_dim
        self.memory = nn.Parameter(torch.zeros((num_nodes, memory_dim)), requires_grad=False)
        self.last_update_time = nn.Parameter(torch.zeros(num_nodes), requires_grad=False)

    def get_memory(self, node_ids: torch.Tensor) -> torch.Tensor:
        return self.memory[node_ids, :]

    def set_memory(self, node_ids: torch.Tensor, memory_vectors: torch.Tensor):
        self.memory[node_ids, :] = memory_vectors.detach()

    def reset_state(self):
        self.memory.detach().zero_()
        self.last_update_time.detach().zero_()


class DynamicGraph:
    """Simple dynamic adjacency with optional directed mode."""

    def __init__(self, num_nodes: int, directed: bool = True):
        self.adj_list = [[] for _ in range(num_nodes)]
        self.num_nodes = num_nodes
        self.directed = directed

    def add_edge(
        self,
        source_node: torch.Tensor,
        dest_node: torch.Tensor,
        timestamp: torch.Tensor,
        edge_feature: torch.Tensor,
    ):
        ts = float(timestamp)
        ef = edge_feature.detach().cpu()
        s = int(source_node.item()) if isinstance(source_node, torch.Tensor) else int(source_node)
        d = int(dest_node.item()) if isinstance(dest_node, torch.Tensor) else int(dest_node)
        self.adj_list[s].append((d, ts, ef))
        if not self.directed:
            self.adj_list[d].append((s, ts, ef))

    def reset_state(self):
        self.adj_list = [[] for _ in range(self.num_nodes)]

    def sample_neighbors(self, node_id: int, num_neighbors: int, edge_feature_dim: int):
        """Return most recent neighbors. Pad with self if insufficient."""
        node_adj = self.adj_list[node_id]
        sorted_adj = sorted(node_adj, key=lambda x: x[1], reverse=True)
        tuples = sorted_adj[:num_neighbors]

        n_ids = [t[0] for t in tuples]
        n_ts = [t[1] for t in tuples]
        n_ef = [t[2] for t in tuples]

        if len(n_ids) < num_neighbors:
            pad = num_neighbors - len(n_ids)
            n_ids += [node_id] * pad
            n_ts += [0.0] * pad
            n_ef += list(torch.zeros(pad, edge_feature_dim))

        return (
            torch.tensor(n_ids, dtype=torch.long),
            torch.tensor(n_ts, dtype=torch.float32),
            torch.stack(n_ef),
        )


class MeanAggregator(nn.Module):
    def __init__(self):
        super().__init__()

    def forward(
        self,
        center_node_memory: torch.Tensor,
        neighbor_memories: torch.Tensor,
        neighbor_edge_features: torch.Tensor,
    ) -> torch.Tensor:
        B, K, M = neighbor_memories.shape
        E = neighbor_edge_features.shape[-1]
        center_expanded = center_node_memory.unsqueeze(1).expand(B, K, M)
        messages = torch.cat([center_expanded, neighbor_memories, neighbor_edge_features], dim=-1)
        return messages.mean(dim=1)


class ScaleFreeMessageAggregator(nn.Module):
    """Two masked linear layers with degree-biased initialization and optional rewiring."""

    def __init__(
        self,
        input_dim: int,
        output_dim: int,
        min_density: float = 0.02,
        max_density: float = 0.10,
        target_dr: float = 50.0,
        target_cv: float = 1.5,
    ):
        super().__init__()
        self.layer1 = nn.Linear(input_dim, output_dim * 2, bias=False)
        self.layer2 = nn.Linear(output_dim * 2, output_dim, bias=False)
        self.activation = nn.ReLU()

        # 核心参数：异质性目标（理论驱动）
        self.target_dr = float(target_dr)
        self.target_cv = float(target_cv)  # 强异质性：CV > 1.5

        # 约束参数：密度范围（效率考虑）
        self.min_density = float(min_density)  # 计算效率下限
        self.max_density = float(max_density)  # 初始化上限

        # 演化状态追踪
        self.evolution_step = 0
        self.current_dr = 0.0
        self.current_cv = 0.0

        self.init_sparse_weights()

        # 注册稀疏mask（不参与梯度计算）
        self.register_buffer("mask1", (self.layer1.weight.abs() > 1e-6).float())
        self.register_buffer("mask2", (self.layer2.weight.abs() > 1e-6).float())

        # 新增：初始化后立即计算异质性
        self._update_heterogeneity_metrics()

    def init_sparse_weights(self):
        """
        度异质性拓扑初始化

        策略：
        - 初始密度设为max_density（给演化留空间）
        - 使用优先连接生成初始异质性
        - 不做全局标准化（避免破坏度分布）
        """
        with torch.no_grad():
            for layer in [self.layer1, self.layer2]:
                W = layer.weight
                rows, cols = W.shape
                device = W.device

                # 1. 全零初始化
                W.zero_()

                # 2. 为每行（输出神经元）分配目标连接数（幂律分布）
                target_connections = self._powerlaw_connection_counts(
                    n=rows, total_edges=int(rows * cols * self.max_density), gamma=2.5
                )

                # 3. Bootstrap阶段：前m个节点随机连接（种子）
                m_init = min(10, rows)
                for i in range(m_init):
                    k = int(target_connections[i])
                    if k > 0:
                        idx = torch.randperm(cols, device=device)[:k]
                        W[i, idx] = torch.randn(len(idx), device=device) * 0.1

                # 4. 优先连接阶段：后续节点按输入节点度数概率连接
                for i in range(m_init, rows):
                    k = int(target_connections[i])
                    if k == 0:
                        continue

                    # 计算每个输入节点（列）的当前度数
                    in_degrees = (W[:i, :].abs() > 1e-9).sum(dim=0).float()

                    if in_degrees.sum() > 0:
                        # 优先连接：P(选择列j) ∝ degree(j) + 1
                        probs = (in_degrees + 1.0) / (in_degrees.sum() + cols)

                        try:
                            idx = torch.multinomial(probs, min(k, cols), replacement=False)
                        except RuntimeError:
                            idx = torch.randperm(cols, device=device)[:k]
                    else:
                        # Fallback：随机
                        idx = torch.randperm(cols, device=device)[:k]

                    # 赋予小随机权重
                    W[i, idx] = torch.randn(len(idx), device=device) * 0.1

                # 5. 轻量级Kaiming初始化（只调整尺度，不改变稀疏模式）
                nonzero_mask = W.abs() > 1e-9
                if nonzero_mask.sum() > 0:
                    fan_in = nonzero_mask.sum(dim=1).float().mean()
                    scale = (2.0 / (fan_in + 1e-6)) ** 0.5
                    W.mul_(scale)

    def _powerlaw_connection_counts(self, n: int, total_edges: int, gamma: float = 2.5):
        """
        生成幂律分布的连接数序列，总和约等于total_edges

        使用归一化的幂律分布：P(k) ∝ k^(-gamma)
        然后缩放到目标总边数
        """
        device = self.layer1.weight.device

        # 生成幂律分布的"权重"
        ranks = torch.arange(1, n + 1, dtype=torch.float32, device=device)
        weights = torch.pow(ranks, -gamma)

        # 归一化并缩放到目标总边数
        weights = weights / weights.sum() * total_edges

        # 转为整数，并确保至少为1
        connections = weights.round().long().clamp(min=1)

        # 微调以匹配总边数
        diff = connections.sum() - total_edges
        if diff > 0:
            # 减少最小的几个
            _, idx = torch.topk(connections, min(abs(int(diff)), n), largest=False)
            connections[idx] = (connections[idx] - 1).clamp(min=1)
        elif diff < 0:
            # 增加最大的几个
            _, idx = torch.topk(connections, min(abs(int(diff)), n), largest=True)
            connections[idx] = connections[idx] + 1

        return connections

    def forward(self, messages: torch.Tensor) -> torch.Tensor:
        # 使用masked weight计算（非in-place）
        w1 = self.layer1.weight * self.mask1
        w2 = self.layer2.weight * self.mask2

        # 手动线性变换
        x = torch.nn.functional.linear(messages, w1, self.layer1.bias)
        x = self.activation(x)
        x = torch.nn.functional.linear(x, w2, self.layer2.bias)
        x = self.activation(x)
        return x

    def _compute_degree_metrics(self):
        """
        计算拓扑的度异质性指标

        Returns:
            dict: {
                'degree_ratio': 度数比 (max/min)
                'cv': 变异系数 (std/mean)
                'avg_degree': 平均度数
                'max_degree': 最大度数
                'min_degree': 最小度数
            }
        """
        degrees_list = []

        for layer in [self.layer1, self.layer2]:
            W = layer.weight
            # 计算每个神经元的度数（入度+出度）
            in_degrees = (W.abs() > 1e-9).sum(dim=0)  # 列：输入度
            out_degrees = (W.abs() > 1e-9).sum(dim=1)  # 行：输出度
            degrees = torch.cat([in_degrees, out_degrees])
            degrees_list.append(degrees)

        all_degrees = torch.cat(degrees_list).float()

        # 过滤掉度数为0的节点（孤立节点）
        all_degrees = all_degrees[all_degrees > 0]

        if len(all_degrees) == 0:
            return {
                "degree_ratio": 1.0,
                "cv": 0.0,
                "avg_degree": 0.0,
                "max_degree": 0,
                "min_degree": 0,
            }

        max_deg = all_degrees.max().item()
        min_deg = all_degrees.min().item()
        mean_deg = all_degrees.mean().item()
        std_deg = all_degrees.std().item()

        degree_ratio = max_deg / (min_deg + 1e-6)
        cv = std_deg / (mean_deg + 1e-6)

        return {
            "degree_ratio": degree_ratio,
            "cv": cv,
            "avg_degree": mean_deg,
            "max_degree": max_deg,
            "min_degree": min_deg,
        }

    def _update_heterogeneity_metrics(self):
        """
        更新当前度异质性指标

        计算并更新：
        - self.current_dr: 度数比（最大度/最小度）
        - self.current_cv: 变异系数（标准差/均值）

        这两个指标用于判断拓扑是否达到目标异质性
        """
        degrees = []

        # 统计两层的度数分布
        for layer in [self.layer1, self.layer2]:
            W = layer.weight
            if W.dim() == 2:
                # 入度：每行的非零连接数
                in_degree = (W.abs() > 1e-6).sum(dim=1).float()
                # 出度：每列的非零连接数
                out_degree = (W.abs() > 1e-6).sum(dim=0).float()

                degrees.extend(in_degree.tolist())
                degrees.extend(out_degree.tolist())

        # 过滤掉度数为0的节点
        degrees = [d for d in degrees if d > 0]

        if len(degrees) == 0:
            self.current_dr = 0.0
            self.current_cv = 0.0
            return

        # 转换为tensor便于计算
        degrees_tensor = torch.tensor(
            degrees, dtype=torch.float32, device=self.layer1.weight.device
        )

        # 计算统计指标
        max_deg = float(degrees_tensor.max().item())
        min_deg = float(degrees_tensor.min().item())
        mean_deg = float(degrees_tensor.mean().item())
        std_deg = float(degrees_tensor.std().item())

        # 更新当前指标
        self.current_dr = max_deg / (min_deg + 1e-6)  # 度数比
        self.current_cv = std_deg / (mean_deg + 1e-6)  # 变异系数

    @torch.no_grad()
    def evolve_topology(self, verbose: bool = False):
        """Prune low-magnitude weights and regrow links using degree-based sampling."""
        self.evolution_step += 1

        # 1. 更新度异质性指标
        self._update_heterogeneity_metrics()

        # 2. 根据异质性状态决定演化策略（不跳过，只改变强度）
        if self.current_dr < self.target_dr or self.current_cv < self.target_cv:
            # 异质性不足：激进演化
            evolution_mode = "aggressive"
            density_reduction = 0.85  # 剪枝到当前密度的85%
            regrow_frac = 0.05  # 回生5%
        else:
            # 异质性达标：稳定维持（轻微演化）
            evolution_mode = "stable"
            density_reduction = 0.98  # 轻微剪枝到98%
            regrow_frac = 0.01  # 回生1%

        if verbose:
            print(
                f"  [Evolution {self.evolution_step}] Mode={evolution_mode}, "
                f"DR={self.current_dr:.1f}, CV={self.current_cv:.2f}"
            )

        # 3. 对每一层执行演化
        for layer in [self.layer1, self.layer2]:
            W = layer.weight
            rows, cols = W.shape
            num = W.numel()

            # 计算当前密度
            current_density = (W.abs() > 1e-9).sum().float() / num

            # 计算目标密度：在min_density和当前密度之间
            target_density = max(self.min_density, float(current_density * density_reduction))

            keep = int(num * target_density)

            # 4. 剪枝：保留top-k最大权重
            flat = W.abs().flatten()
            # Retain exactly the requested number, even when magnitudes tie.
            keep = min(max(1, keep), int((flat > 1e-9).sum()))
            retained = torch.topk(flat, keep).indices
            mask = torch.zeros_like(flat, dtype=torch.bool)
            mask[retained] = True
            mask = mask.view_as(W)

            W.mul_(mask.float())

            # 5. 优先回生：富者更富
            zero_mask = ~mask
            n_zero = zero_mask.sum().item()

            if n_zero > 0:
                # 计算回生数量
                n_regrow = int(max(1, num * target_density * regrow_frac))
                n_regrow = min(n_regrow, n_zero)

                # 计算列度数（输入节点度数）
                col_degrees = (W.abs() > 1e-9).sum(dim=0).float() + 1.0

                # 为每个零位置计算回生概率
                zero_indices = zero_mask.nonzero(as_tuple=False)  # [n_zero, 2]

                if len(zero_indices) > 0:
                    # P(i,j) = P(row=i) × P(col=j|列度数)
                    # 行均匀，列按度数（优先连接）
                    col_probs = col_degrees[zero_indices[:, 1]]
                    probs = col_probs / (col_probs.sum() + 1e-6)

                    try:
                        selected = torch.multinomial(probs, n_regrow, replacement=False)
                        positions = zero_indices[selected]

                        # 回生：赋予小随机权重
                        for pos in positions:
                            W[pos[0], pos[1]] = (torch.rand(1, device=W.device) - 0.5).item() * 0.02
                    except RuntimeError:
                        # Fallback：随机回生
                        selected = zero_indices[
                            torch.randperm(len(zero_indices), device=W.device)[:n_regrow]
                        ]
                        for pos in selected:
                            W[pos[0], pos[1]] = (torch.rand(1, device=W.device) - 0.5).item() * 0.02

        # 演化完成后，更新mask
        self.mask1 = (self.layer1.weight.abs() > 1e-6).float()
        self.mask2 = (self.layer2.weight.abs() > 1e-6).float()


class MemoryUpdater(nn.Module):
    def __init__(self, memory_dim: int, message_dim: int):
        super().__init__()
        self.gru = nn.GRUCell(input_size=message_dim, hidden_size=memory_dim)

    def forward(self, old_memory: torch.Tensor, aggregated_message: torch.Tensor) -> torch.Tensor:
        return self.gru(aggregated_message, old_memory)


class LinkPredictor(nn.Module):
    def __init__(self, memory_dim: int):
        super().__init__()
        self.mlp = nn.Sequential(
            nn.Linear(memory_dim * 2, memory_dim), nn.ReLU(), nn.Linear(memory_dim, 1)
        )

    def forward(self, src_emb: torch.Tensor, dst_emb: torch.Tensor) -> torch.Tensor:
        x = torch.cat([src_emb, dst_emb], dim=1)
        return self.mlp(x)


class CNT_DGNN(nn.Module):
    """Main model with time decay gate and optional structured neighbor dropout."""

    def __init__(
        self,
        num_nodes: int,
        memory_dim: int,
        time_dim: int,
        edge_feature_dim: int,
        directed: bool = True,
        struct_drop_p: float = 0.0,
        time_decay_init: float = 1.0,
    ):
        super().__init__()
        self.num_nodes = num_nodes
        self.memory_dim = memory_dim
        self.edge_feature_dim = edge_feature_dim
        self.struct_drop_p = float(struct_drop_p)

        self.memory = Memory(num_nodes, memory_dim)
        self.time_encoder = TimeEncoder(time_dim)
        self.dynamic_graph = DynamicGraph(num_nodes, directed=directed)

        # aggregator + SFMA
        self.aggregator = MeanAggregator()
        sfma_in = memory_dim * 2 + edge_feature_dim
        self.sfma = ScaleFreeMessageAggregator(input_dim=sfma_in, output_dim=sfma_in)
        self.memory_updater = MemoryUpdater(memory_dim, sfma_in)
        self.link_predictor = LinkPredictor(memory_dim)

        # time decay gate τ > 0 (softplus)
        self._tau = nn.Parameter(torch.tensor(float(time_decay_init)))

    def _time_gate(self, delta_t: torch.Tensor) -> torch.Tensor:
        enc = self.time_encoder(delta_t)
        gate = torch.sigmoid(enc.mean(dim=-1, keepdim=True))
        tau = F.softplus(self._tau) + 1e-6
        expd = torch.exp(-delta_t.unsqueeze(-1) / tau)
        return gate * expd

    def compute_embeddings(
        self,
        source_nodes: torch.Tensor,
        dest_nodes: torch.Tensor,
        timestamps: torch.Tensor,
        edge_features: torch.Tensor,
    ):
        """Compute src/dst embeddings using most-recent neighbors + time gate + SFMA."""
        device = source_nodes.device
        B = source_nodes.shape[0]
        all_nodes = torch.cat([source_nodes, dest_nodes], dim=0)

        neigh_ids, neigh_ts, neigh_ef = [], [], []
        for nid in all_nodes.detach().cpu().numpy().tolist():
            n_id, n_t, n_e = self.dynamic_graph.sample_neighbors(
                nid, NUM_NEIGHBORS, self.edge_feature_dim
            )
            neigh_ids.append(n_id)
            neigh_ts.append(n_t)
            neigh_ef.append(n_e)
        neigh_ids = torch.stack(neigh_ids).to(device)
        neigh_ts = torch.stack(neigh_ts).to(device)
        neigh_ef = torch.stack(neigh_ef).to(device)

        center_mem = self.memory.get_memory(all_nodes).to(device)
        neigh_mem = self.memory.get_memory(neigh_ids.view(-1)).view(
            2 * B, NUM_NEIGHBORS, self.memory_dim
        )

        cur_ts = timestamps.to(device)
        cur_ts_all = torch.cat([cur_ts, cur_ts], dim=0).unsqueeze(-1).expand(2 * B, NUM_NEIGHBORS)
        delta_t = (cur_ts_all - neigh_ts).clamp_min(0.0)
        gate = self._time_gate(delta_t)
        neigh_mem = neigh_mem * gate
        neigh_ef = neigh_ef * gate

        if self.training and self.struct_drop_p > 0.0:
            drop_mask = (
                torch.rand((2 * B, NUM_NEIGHBORS, 1), device=device) > self.struct_drop_p
            ).float()
            neigh_mem = neigh_mem * drop_mask
            neigh_ef = neigh_ef * drop_mask

        agg = self.aggregator(center_mem, neigh_mem, neigh_ef)
        robust = self.sfma(agg)
        updated = self.memory_updater(center_mem, robust)

        src_emb = updated[:B]
        dst_emb = updated[B:]
        return src_emb, dst_emb

    def update_memory_banks(
        self,
        source_nodes: torch.Tensor,
        dest_nodes: torch.Tensor,
        source_embeddings: torch.Tensor,
        dest_embeddings: torch.Tensor,
    ):
        self.memory.set_memory(source_nodes, source_embeddings)
        self.memory.set_memory(dest_nodes, dest_embeddings)
