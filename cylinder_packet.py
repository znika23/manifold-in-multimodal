from __future__ import annotations
from collections import defaultdict, deque
from dataclasses import dataclass
from functools import cache, partial
from heapq import heappop, heappush
from math import exp, floor, isfinite, sin, sqrt
from typing import Iterator, Sequence
import numpy as np
from scipy.linalg import orth
from scipy.spatial import KDTree
from scipy.special import expit
if __package__:
    from .cylinder import Cylinder, FloatArray, _paper_keywords
else:
    from cylinder import Cylinder, FloatArray, _paper_keywords


# 从无限（柱心-中央截面方向）组合中得到相对优解，形成柱包的四种搜索方法
METHODS = ("leaf", "pair", "cover", "propagate")
# SKIP 表示跳过柱心，UNDECIDED 表示待选择
SKIP, UNDECIDED = -1, -2

# 用于浮点边界比较
_EPS = np.finfo(float).eps
# 两倍柱的外接球半径为 2√2·τ̄，因此两柱可能相交的最大中心距为 4√2·τ̄
_PAIR_DISTANCE_FACTOR = 4 * sqrt(2)
# 每条截面轴上的四个检查位置，以基本半径 τ̄ 为单位
_PROBES = np.array([-2., -1., 1., 2.])[:, None, None]
_PROBES.setflags(write=False)

# (p, h) 描述一根邻柱可用于覆盖的位置，p 是切向投影 (d,)，h 是切向可移半径
# 以 τ̄ 为单位，对齐后的中心 y 满足 ‖y − p‖ < h，n 表示环境维数，d 表示截面维数
_Site = tuple[FloatArray, float]


def _bump(s):
    """式 (98) 的径向权重及对归一化切向距离 s 的前两阶导数，支持整批位置。"""
    # t 在过渡带从 0 到 1。端点附近指数已小于浮点精度，截断只用于避开倒数的奇点。
    t = np.clip((s - 0.25) / 0.75, 1e-4, 1 - 1e-4)
    left, right = 1 / t, 1 / (1 - t)
    w = expit(left - right)
    slope = -(left ** 2 + right ** 2) / 0.75
    bend = 2 * (left ** 3 - right ** 3) / 0.75 ** 2
    product = w * expit(right - left)
    return w, product * slope, product * (bend + (1 - 2 * w) * slope ** 2)


def _local_frame(offsets, bases):
    """将单位柱内的相对柱心和切向基写入它们共同张成的正交空间，返回该空间的基及两组坐标。"""
    frame = orth(np.column_stack((offsets.T, *bases)))
    return frame, offsets @ frame, frame.T @ bases


def _field_derivatives(points, centers, bases):
    """
    在单位柱的局部正交坐标中计算式 (99) 完整商式的梯度和 Hessian。
    输入
        points              基本柱并集内的位置 (b,k)
        centers, bases      可能对这些点有贡献的柱心 (m,k) 与切向基 (m,k,d)
    返回
        梯度 (b,k) 和对称 Hessian (b,k,k)
    """
    delta = points[:, None, :] - centers
    u = np.einsum("bmk,mkd->bmd", delta, bases)
    tangent = np.einsum("bmd,mkd->bmk", u, bases)
    normal = delta - tangent
    squared = np.einsum("bmk,bmk->bm", normal, normal)
    length = np.linalg.norm(u, axis=2)
    w, dw, ddw = _bump(length / 2)
    inside = squared < 4
    w *= inside
    total = w.sum(axis=1)
    value = (w * squared).sum(axis=1) / total
    difference = squared - value[:, None]

    # 径向权重的梯度是 a·t，Hessian 是 a·BBᵀ + b·ttᵀ。平台区内两项均为零。
    distance = np.maximum(length, 0.5)
    a = inside * dw / (2 * distance)
    b = (inside * ddw / 4 - a) / distance ** 2
    weight_grad = a[:, :, None] * tangent
    grad = (2 * w[:, :, None] * normal + difference[:, :, None] * weight_grad).sum(axis=1) / total[:, None]

    # 对 Σwᵢfᵢ = F·Σwᵢ 求两次导数，分子和分母都随查询点变化
    projectors = bases @ bases.transpose(0, 2, 1)
    hess = np.einsum("bm,mkl->bkl", difference * a - 2 * w, projectors)
    hess += np.einsum("bmk,bml->bkl", (difference * b)[:, :, None] * tangent, tangent)
    cross = 2 * np.einsum("bmk,bml->bkl", weight_grad, normal)
    cross -= grad[:, :, None] * weight_grad.sum(axis=1)[:, None, :]
    hess += cross + cross.transpose(0, 2, 1)
    return grad, hess / total[:, None, None] + 2 * np.eye(points.shape[1])


@dataclass(frozen=True, eq=False, init=False)
class CylinderPacket:
    """
    柱包类
    is_valid 校验已选组合，iter_valid 从候选组中搜索合法柱包
    """
    __slots__ = ("cylinders", "τ", "V", "c12", "cap")

    # 用于构造柱包的柱列表，按包内编号排列
    cylinders: tuple[Cylinder, ...]
    # 流形 reach 的下界
    τ: float | None
    # 流形的 d 维体积上界
    V: float | None
    # 尺度比 c12 = τ̄/τ，见式 (80)
    c12: float | None
    # 最大柱数 ⌊V/τᵈ⌋
    cap: int | float | None

    @_paper_keywords
    def __init__(self, cylinders: Sequence[Cylinder], *, τ: float, V: float):
        """
        校验所选柱并构造柱包，所选组合无法成包时抛出 ValueError
        输入
            cylinders           从同一批候选中每个柱心最多选一根，顺序决定包内编号
            τ                   流形 reach 的下界，单位与坐标相同
            V                   流形的 d 维体积上界，单位为长度的 d 次方
        """
        chosen = tuple(cylinders)
        if chosen:
            c12, cap = self._limits(chosen[0], τ=τ, V=V)
            if len(chosen) <= cap and self._valid_selection(chosen, c12=c12):
                self._store(chosen, τ, V, c12, cap)
                return
        raise ValueError("所选柱子无法组成满足几何条件的柱包")

    @staticmethod
    def _limits(first: Cylinder, *, τ: float, V: float) -> tuple[float, int | float]:
        """
        计算尺度比 τ̄/τ 和柱数上限 ⌊V/τᵈ⌋，V 为正无穷时柱数不限
        """
        bound = V / τ ** first.d
        return first.τ̄ / τ, floor(bound) if isfinite(bound) else bound

    def _store(self, cylinders, τ, V, c12, cap):
        """按原顺序保存入选柱，并记录 τ、V、尺度比 c12 和柱数上限 cap"""
        object.__setattr__(self, "cylinders", tuple(cylinders))
        object.__setattr__(self, "τ", τ)
        object.__setattr__(self, "V", V)
        object.__setattr__(self, "c12", c12)
        object.__setattr__(self, "cap", cap)

    def __getstate__(self):
        """将柱包成员和构造参数整理成存档列表 [cylinders, τ, V, c12, cap]"""
        return [self.cylinders, self.τ, self.V, self.c12, self.cap]

    def __setstate__(self, state):
        """从存档恢复柱包，旧格式只保存柱序列，缺少的四个构造参数填为 None"""
        # 早期存档只保存柱序列，用 None 补齐四个构造参数
        if len(state) == 1:
            state = [state[0], None, None, None, None]
        self._store(*state)

    @property
    def d(self) -> int:
        """包内各柱共同的中央截面维数"""
        return self.cylinders[0].d

    @property
    def n(self) -> int:
        """包内各柱所在环境空间的维数"""
        return self.cylinders[0].n

    ambient_dim = n

    @property
    def N̄(self) -> int:
        """当前柱包中的柱数，对应论文第 10 节的 N̄"""
        return len(self.cylinders)

    @property
    def τ̄(self) -> float:
        """包内各柱在切向和法向上共用的基本半径"""
        return self.cylinders[0].τ̄

    @classmethod
    @_paper_keywords
    def is_valid(cls, cylinders: Sequence[Cylinder], *, τ: float, V: float) -> bool:
        """
        检查一组已经选定方向的柱能否成包
        输入
            cylinders           从同一批候选中每个柱心最多选一根，顺序决定包内编号
            τ                   流形 reach 的下界，单位与坐标相同
            V                   流形的 d 维体积上界
        返回
            通过柱数、柱对相容性和截面覆盖检查时返回 True，其余情况返回 False，求解未决时抛出 RuntimeError
        """
        if not cylinders:
            return False
        c12, cap = cls._limits(cylinders[0], τ=τ, V=V)
        return len(cylinders) <= cap and cls._valid_selection(cylinders, c12=c12)

    @classmethod
    def _valid_selection(cls, cylinders, *, c12):
        """
        检查柱心是否位于开单位球内、相交柱对是否相容，以及每个中央截面是否被覆盖
        输入
            cylinders           非空的已选柱序列，顺序决定包内编号
            c12                 本次构造的尺度比 τ̄/τ
        返回
            所有几何条件满足时返回 True，任一条件失败时返回 False
        """
        first = cylinders[0]
        d, τ̄ = first.d, first.τ̄
        # 柱心 (m, n)
        centers = np.array([c.x_i for c in cylinders])
        # 直接读取的样本坐标仍可能落在开单位球外
        if np.any(np.linalg.norm(centers, axis=1) >= 1):
            return False
        # sites[i] 收集第 i 根柱截面上可用于覆盖的邻柱位置
        sites = [[] for _ in cylinders]
        pair_relation = cls._alignment(τ̄, c12)                          # 相交柱对的相容性检查
        cover_check = cls._cover(d)                                     # 单独做覆盖检查
        for i, j in sorted(KDTree(centers).query_pairs(_PAIR_DISTANCE_FACTOR * τ̄)):
            relation = pair_relation(cylinders[i], cylinders[j])
            if relation is False:
                return False
            if relation is not None:
                sites[i].append(relation[0])
                sites[j].append(relation[1])
        # 每根入选柱的中央截面都必须被覆盖
        return all(cover_check(local) for local in sites)

    def value_at(self, z) -> float:
        """
        计算点 z 到各中央平面的加权距离平方 F(z)，参考原文 Def 15
        输入
            z     查询点的环境坐标，(n,)
        返回
            各中央平面法向距离平方的加权平均，单位为长度平方
        """
        if not any(c.contains(z) for c in self.cylinders):
            raise ValueError("查询点位于基本柱并集之外")
        numerator = denominator = 0.0
        for c in self.cylinders:
            #
            if c.contains(z, scale=2):
                t_crd, n_vec = c.decompose(z)
                t = (np.linalg.norm(t_crd) / (2 * self.τ̄) - 0.25) / 0.75
                if t >= 1:
                    continue
                if t <= 0:
                    θ_i = 1.0
                else:
                    # 过渡区内权重从 1 平滑下降到 0
                    b = exp(-1 / (1 - t))
                    θ_i = b / (exp(-1 / t) + b)
                numerator += θ_i * float(n_vec @ n_vec)
                denominator += θ_i
        return numerator / denominator

    def derivatives_at(self, z):
        """返回基本柱并集内一点 z 处 F 的梯度 (n,) 和 Hessian (n,n)，坐标单位与 value_at 一致。"""
        offsets = (np.asarray([c.x_i for c in self.cylinders]) - z) / self.τ̄
        near = np.flatnonzero(np.linalg.norm(offsets, axis=1) < 2 * sqrt(2))
        bases = np.asarray([self.cylinders[j].basis for j in near])
        frame, centers, bases = _local_frame(offsets[near], bases)
        k = frame.shape[1]
        grad, hess = _field_derivatives(np.zeros((1, k)), centers, bases)
        # 在局部空间的正交补上，F 只增加法向距离平方，其 Hessian 恒为 2I。
        ambient_hess = frame @ (hess[0] - 2 * np.eye(k)) @ frame.T
        ambient_hess[np.diag_indices(self.n)] += 2
        return self.τ̄ * (frame @ grad[0]), ambient_hess

    @classmethod
    @_paper_keywords
    def iter_valid(cls, groups: Sequence[Sequence[Cylinder]], *, τ: float, V: float,
                   method: str = "propagate", skip_cost: int | Sequence[int | None] | None = None,
                   node_budget: int | None = None,
                   stats: dict | None = None) -> Iterator[CylinderPacket]:
        """
        从每个柱心的候选方向中选出合法柱包，按总代价从小到大枚举
        输入
            groups              各柱心对应的候选柱
            τ                   流形 reach 的下界，单位与坐标相同
            V                   流形的 d 维体积上界，用于计算柱数上限
            method              四类柱包搜索算法
            skip_cost           跳过柱心的代价，None 表示每组必选，非负整数为所有组指定同一代价
                                也可传长度为 m 的序列，各项分别指定该组的代价，None 表示该组必选
            node_budget         允许从最小堆弹出的最大节点数，None 表示不限节点
            stats               统计量
        返回
            逐个生成通过校验的 CylinderPacket，搜索穷尽或节点预算用完时停止，原因记录在 stats["stop"] 中
        """
        # 四类搜索方法
        try:
            search = {
                "leaf": cls._search_leaf, "pair": cls._search_pair,
                "cover": cls._search_cover, "propagate": cls._search_propagate,
            }[method]
        except (KeyError, TypeError):
            raise ValueError(f"搜索方法应为 {METHODS} 之一") from None
        if stats is None:
            stats = {}

        # 记录统计量
        # nodes 最小堆算法弹出的柱心个数， leaves 算法得到的解集数量
        # pairs 检查了多少次对齐条件， coverage 检查了多少次覆盖条件
        stats.update(nodes=0, leaves=0, pairs=0, coverage=0, stop="exhausted", cost=None)
        m = len(groups)
        if m == 0:
            return
        # 决策代价，优先级越高的候选方向代价越低，None 表示柱心必选
        penalties = list(skip_cost) if isinstance(skip_cost, Sequence) else [skip_cost] * m
        required = penalties.count(None)
        # 超参数，柱心坐标及潜在邻居
        first = groups[0][0]
        c12, cap = cls._limits(first, τ=τ, V=V)
        centers = np.array([group[0].x_i for group in groups])
        neighbors = cls._potential_neighbors(centers, first.τ̄)
        if cap < max(1, required):
            return

        # 构造一个基础柱包解
        domains = [list(range(len(group))) for group in groups]
        for domain, penalty in zip(domains, penalties):
            if penalty is not None:
                domain.append(SKIP)
        # 创建一个生成器，按代价下界返回一个未进行校验的解集
        walk = partial(cls._ranked_states, domains, penalties, cap, node_budget, stats)

        # 创建对齐+覆盖检查，同时缓存检查结果
        alignment_check, check = cls._search_checks(groups, neighbors, c12, stats)

        # 执行搜索+检查
        if method == "leaf":
            results = search(domains, walk, check)
        elif method == "propagate":
            cover = partial(cls._search_cover, domains, walk, neighbors, alignment_check, check)
            probe_support = partial(cls._probe_support, d=first.d, τ̄=first.τ̄, c12=c12)
            results = search(groups, centers, domains, neighbors, alignment_check, probe_support, cover,
                             mixed_skip=0 < required < m)
        else:
            results = search(domains, walk, neighbors, alignment_check, check)
        for state, cost in results:
            # state 中的非负编号对应已选柱，按柱心顺序保存通过校验的组合
            selected = [group[a] for group, a in zip(groups, state) if a >= 0]
            packet = object.__new__(cls)
            packet._store(selected, τ, V, c12, cap)
            stats.update(stop="yielded", cost=cost)
            yield packet

    @staticmethod
    def _search_leaf(domains, walk, check):
        """
        先选包，再做对齐和覆盖检查
        输入
            domains             各柱心对应的候选方向（包括SKIP）
            walk                得到一个柱包解集的生成器函数
            check               对齐和覆盖检查
        返回
            逐个生成 (state, cost)，state 是各柱心的最终选项，cost 是总代价
        """
        base = [domain[0] if len(domain) == 1 else UNDECIDED for domain in domains]
        for state, cost in walk(base):
            # 完整组合的每个参考截面都通过检查时，才产出该组合
            if all(check(i, state) for i in range(len(state))):
                yield state, cost

    @classmethod
    def _search_pair(cls, domains, walk, neighbors, alignment_check, check):
        """
        选包时先排除不通过对齐检验的方向，再做覆盖检查
        输入
            domains             各柱心对应的候选方向（包括SKIP）
            walk                得到一个柱包解集的生成器函数
            neighbors           各柱心的邻接表
            alignment_check     单独做对齐检查
            check               对齐和覆盖检查
        返回
            按总代价逐个生成 (state, cost)，分别为通过检查的完整选项列表和总代价
        """
        base = [domain[0] if len(domain) == 1 else UNDECIDED for domain in domains]
        # 先检查已经确定的柱对，任一冲突就能排除整个搜索
        if any(alignment_check(i, a, j, base[j]) is False for i, a in enumerate(base) if a >= 0
               for j in neighbors[i] if j < i and base[j] >= 0):
            return
        # 扩展分支时检查新选项与已选邻柱，组合完整后检查各截面的覆盖
        for state, cost in walk(base, partial(cls._pair_options, domains, neighbors, alignment_check)):
            if all(check(i, state) for i in range(len(state))):
                yield state, cost

    @classmethod
    def _search_cover(cls, domains, walk, neighbors, alignment_check, check):
        """
        选包时直接排除不通过对齐和覆盖检查的方向
        输入
            domains             各柱心对应的候选方向（包括SKIP）
            walk                得到一个柱包解集的生成器函数
            neighbors           各柱心的邻接表
            alignment_check     单独做对齐检查
            check               对齐和覆盖检查
        返回
            按总代价逐个生成 (state, cost)，分别为通过检查的完整选项列表和总代价
        """
        base = [domain[0] if len(domain) == 1 else UNDECIDED for domain in domains]
        due = defaultdict(list)
        for i, js in enumerate(neighbors):
            last = max((j for j in (i, *js) if base[j] == UNDECIDED), default=None)
            due[last].append(i)
        if not all(check(i, base) for i in due[None]):
            return
        # 还有待选柱心时，先排除已确定柱心之间的冲突
        if UNDECIDED in base and any(
            alignment_check(i, a, j, base[j]) is False for i, a in enumerate(base) if a >= 0
            for j in neighbors[i] if j < i and base[j] >= 0
        ):
            return

        def options(i, state):
            """依次尝试柱心 i 的相容选项，写入 state[i] 后仅产出使本步已确定邻域通过覆盖检查的编号"""
            for a in cls._pair_options(domains, neighbors, alignment_check, i, state):
                if all(check(j, state) for j in due[i]):
                    yield a

        yield from walk(base, options)

    @staticmethod
    def _search_propagate(groups, centers, domains, neighbors, alignment_check, probe_support, cover, *, mixed_skip):
        """
        用 propagate 方法先排除必然漏盖或失去相容邻柱选项的方向，再用 cover 搜索
        输入
            groups              各柱心对应的候选柱
            centers             柱心坐标矩阵，形状 (m, n)，第 i 行对应第 i 组
            domains             各柱心对应的候选方向（包括SKIP）
            neighbors           各柱心的邻接表
            alignment_check     单独做对齐检查
            probe_support       判断哪些邻柱心可能覆盖各轴向检查点的函数，返回形状 (4d, k) 的布尔表
            cover               用筛选后的选项列表执行覆盖搜索的函数
            mixed_skip          同一次搜索中既有必选柱心，也有可跳过的柱心
        返回
            按总代价逐个生成 (state, cost)，分别为通过检查的完整选项列表和总代价，筛出无解时直接结束
        """
        for i, domain in enumerate(domains):
            js = neighbors[i]
            nearby = centers[js]
            # 统一跳过设置或参考柱可跳过时，只筛掉必然漏盖的方向
            if not mixed_skip or domain[-1] == SKIP:
                domains[i] = [a for a in domain if a == SKIP
                              or probe_support(groups[i][a], nearby).any(axis=1).all()]
                if not domains[i]:
                    return
                continue

            # 混合设置下，为这个必选柱心的每个可行方向记录唯一能盖到某个检查点的邻柱
            forced_by_option = {}
            for a in domain:
                support = probe_support(groups[i][a], nearby)
                counts = support.sum(axis=1)
                if counts.all():
                    forced_by_option[a] = {js[k] for k in np.nonzero(support[counts == 1])[1]}
            if not forced_by_option:
                return
            domains[i] = list(forced_by_option)
            # 对所有方向都必需的邻柱必须入选，SKIP 总在选项末尾
            for j in set.intersection(*forced_by_option.values()):
                if domains[j][-1] == SKIP:
                    domains[j].pop()
                    if not domains[j]:
                        return

        # 有向边 (i, j) 表示用邻柱 j 的剩余选项筛选柱心 i 的选项
        queue = deque((i, j) for i, domain in enumerate(domains) if len(domain) > 1 for j in neighbors[i])
        while queue:
            i, j = queue.popleft()
            # 保留在 j 的选项中至少有一个相容搭配的 a，分离也属于可行搭配
            kept = [a for a in domains[i] if any(alignment_check(i, a, j, b) is not False for b in domains[j])]
            if len(kept) == len(domains[i]):
                continue
            if not kept:
                return
            domains[i] = kept
            # 柱心 i 的选项减少后，让其他邻居重新检查能否与 i 搭配
            queue.extend((k, i) for k in neighbors[i] if k != j)
        # 用筛选后的候选组执行 cover 搜索
        yield from cover()

    @staticmethod
    def _pair_options(domains, neighbors, alignment_check, i, state):
        """
        逐个尝试柱心 i 的方向，保留与已选邻柱相容的方向和允许的跳过选项
        输入
            domains             各柱心对应的候选方向（包括SKIP）
            neighbors           各柱心的邻接表
            alignment_check     单独做对齐检查
            i                   待选柱心的编号
            state               各柱心当前项目，非负编号表示选定方向，SKIP 表示跳过，UNDECIDED 表示待选
        返回
            逐个生成允许的选项 a，每次生成时 state[i] 已经等于 a
        """
        for a in domains[i]:
            if a == SKIP or all(alignment_check(i, a, j, state[j]) is not False
                                for j in neighbors[i] if state[j] >= 0):
                state[i] = a
                yield a

    @classmethod
    def _search_checks(cls, groups, neighbors, c12, stats):
        """
        为本次搜索建立柱对检查和局部覆盖检查，同一组选择只计算一次
        输入
            groups              各柱心对应的候选柱
            neighbors           各柱心的邻接表
            c12                 本次构造的尺度比 τ̄/τ
            stats               统计量
        返回
            alignment_check     单独做对齐检查
            check               对齐和覆盖检查
        """
        first = groups[0][0]
        local_cache = {}    # 记录圆柱（柱心 i 截面方向 a）

        alignment_check = cls._alignment(first.τ̄, c12, groups=groups, stats=stats)
        cover_check = cls._cover(first.d)

        def check(i, state):
            """
            检查一个已确定的邻域是否满足柱对相容和截面覆盖条件
            输入
                i                   参考柱的柱心编号
                state               当前解集
            返回
                参考柱已跳过，或所有相交邻柱相容且能够盖满参考截面时返回 True，其余情况返回 False
            """
            a = state[i]
            if a == SKIP:
                return True
            # 参考方向和邻柱的全部选项共同决定局部检查结果
            key = i, a, tuple(state[j] for j in neighbors[i])
            if key not in local_cache:
                sites = []
                for j in neighbors[i]:
                    cell = alignment_check(i, a, j, state[j])
                    # 只要有一对实际相交的柱冲突，这个邻域就无法通过
                    if cell is False:
                        local_cache[key] = False
                        return False
                    if cell is not None:
                        # cell[0] 使用参考柱 i 的截面坐标
                        sites.append(cell[0])
                stats["coverage"] += 1
                local_cache[key] = cover_check(sites)
            return local_cache[key]

        return alignment_check, check

    @staticmethod
    def _ranked_states(domains, penalties, cap, node_budget, stats, base, options=None):
        """
        得到各柱心对应截面方向（称之为一个解）的核心算法，用最小堆按总代价从小到大枚举决策组合
        输入
            domains             各柱心对应的候选方向（包括SKIP）
            penalties           各柱心的跳过代价，None 表示必选
            cap                 最大柱数
            node_budget         允许从最小堆弹出的最大节点数，None 表示不限节点
            stats               统计量
            base                各柱心的初始决策状态，存在多个候选截面方向时设为 UNDECIDED
            options(i, state)   可选的分支筛选函数，省略时遍历第 i 组的全部选项
        返回
            创建一个生成器，逐个生成 (state, cost)
            state 是解集，cost 是总代价
        """
        # 按编号记录尚未决策的柱心
        order = [i for i, a in enumerate(base) if a == UNDECIDED]
        minima = [min(penalties[i] if a == SKIP else a for a in domain) for i, domain in enumerate(domains)]
        # 最小堆弹出的评判次序（代价下界，取负的分支深度，分支决策）
        heap = [(sum(minima), 0, ())]
        while heap:
            # 弹出的节点数量太多了
            if node_budget is not None and stats["nodes"] >= node_budget:
                stats["stop"] = "budget"
                return
            bound, _, choices = heappop(heap)
            stats["nodes"] += 1
            # 用 state 记录当前分支下的部分解
            state = base.copy()
            for i, a in zip(order, choices):
                state[i] = a
            step = len(choices)
            # 每个柱心都确定解后（截面方向/跳过），生成器返回当前分支的全部解
            if step == len(order):
                stats["leaves"] += 1
                if 0 < len(state) - state.count(SKIP) <= cap:
                    yield state, bound
                continue
            i = order[step]
            # options 非空则选择通过对齐校验的候选方向，否则将所有方向压入堆中
            candidates = domains[i] if options is None else options(i, state)
            for a in candidates:
                cost = penalties[i] if a == SKIP else a
                heappush(heap, (bound + cost - minima[i], -step - 1, choices + (a,)))
        stats["stop"] = "exhausted"

    @staticmethod
    def _potential_neighbors(centers: FloatArray, τ̄: float) -> list[list[int]]:
        """按柱心坐标 (m, n) 建立对称邻接表，列出距每个柱心不超过 4√2·τ̄ 的其他柱心编号"""
        neighbors = [[] for _ in centers]
        for i, j in sorted(KDTree(centers).query_pairs(_PAIR_DISTANCE_FACTOR * τ̄)):
            neighbors[i].append(j)
            neighbors[j].append(i)
        return neighbors

    @staticmethod
    def _alignment(τ̄: float, c12: float, *, groups=None, stats=None):
        """
        构造两根柱的对齐检查函数
        输入
            τ̄                  柱的基本半径
            c12                 本次构造的尺度比 τ̄/τ
            groups              各柱心对应的候选柱
            stats               统计量
        返回
            pair_relation       直接检查两个柱对象 first、second
            alignment_check     传入 groups 时，按柱心和方向编号 i、a、j、b 检查并缓存结果
        """
        def pair_relation(first: Cylinder, second: Cylinder):
            """
            判断两根候选柱能否同时入选，并计算相交时可用于覆盖的邻柱位置
            先判断相交，再做旋转和对齐检查
            输入
                first               第一根候选柱，决定参考坐标系
                second              第二根候选柱
            返回
                None                两倍柱分离，彼此不存在覆盖关系
                False               两倍柱相交，无法满足旋转和平移约束
                (site₁, site₂)      两倍柱相交且相容，按 first、second 的顺序返回对方柱心的投影和可移半径
            """
            # 从第一根柱心指向第二根柱心的位移 (n,)
            delta = second.x_i - first.x_i
            delta_nrm = np.linalg.norm(delta)
            # 中心距小于 4τ̄ 时两倍柱必相交，需要单独判断中心距在 [4τ̄,4√2τ̄] 的情况
            if delta_nrm >= 4 * τ̄:
                delta_unt = delta / delta_nrm
                t_n_nrm, directions = 0.0, []
                for cylinder in (first, second):
                    # 延参考系做坐标分解 t_crd 切向坐标 (d,)，t_vec 切向量 (n,)， n_vec 法向量 (n,)
                    t_crd = cylinder.basis.T @ delta_unt
                    t_vec = cylinder.basis @ t_crd
                    n_vec = delta_unt - t_vec
                    t_nrm, n_nrm = np.linalg.norm(t_crd), np.linalg.norm(n_vec)
                    # 沿柱心连线的最大投影长度是 2τ̄·(t_nrm + n_nrm)
                    t_n_nrm += 2 * τ̄ * (t_nrm + n_nrm)
                    directions.append(t_vec / (t_nrm or 1.0) + n_vec / (n_nrm or 1.0))
                # 中心距超过两柱最大投影长度之和时，判定为两柱分离
                if delta_nrm > t_n_nrm + 32 * _EPS * τ̄:
                    return None
                # 两柱各取一个朝对方投影最远的边界点，检查两点的中点是否在两柱内
                witness = (first.x_i + second.x_i) / 2 + τ̄ * (directions[0] - directions[1])
                # 中点落在两根开柱内就确认相交，否则用通用求交函数进一步检查
                if not (first.contains(witness, scale=2) and second.contains(witness, scale=2)
                        or first._intersects_larger(second, scale=2)):
                    return None

            # 旋转条件 (2c) 要求 sin(θ/2) < c12
            if c12 <= sqrt(0.5) and sin(first.angle_to(second) / 2) >= c12:
                return False
            sites = []
            for reference, other in ((first, second), (second, first)):
                t_crd, n_vec = reference.decompose(other.x_i)
                # 切向法向均以 τ̄ 为单位
                p = t_crd / τ̄
                n_nrm = np.linalg.norm(n_vec) / τ̄
                # 对齐条件要求截面对齐需要的总位移小于 c12 (2d)，且对齐后的柱心间距至少为 1/3 (2a)
                if not (np.hypot(n_nrm, max(0.0, 1 / 3 - np.linalg.norm(p))) < c12):
                    return False
                # 记录条件约束下，切向上剩余的可移空间 h = √(c12² − n_nrm²) 供条件 (2b) 检查覆盖
                sites.append((p, sqrt((c12 - n_nrm) * (c12 + n_nrm))))
            return sites[0], sites[1]

        if groups is None:
            return pair_relation

        pair_cache = {}     # 记录圆柱（柱心 i 截面方向 a）与圆柱（柱心 j 截面方向 b）之间的对齐关系
        def alignment_check(i, a, j, b):
            """
            查询柱心 i 选方向 a、柱心 j 选方向 b 时的柱对关系
            输入
                i                   第一根候选柱的柱心编号
                a                   柱心 i 的方向编号，SKIP 表示跳过
                j                   第二根候选柱的柱心编号
                b                   柱心 j 的方向编号，SKIP 表示跳过
            返回
                None                跳过其中一根柱，或两倍柱分离，两柱彼此没有覆盖贡献
                False               两倍柱相交且方向或柱心位置冲突，这对选项不能同时入选
                (site_i, site_j)    两倍柱相交且相容，依次给出在 i、j 各自截面上的邻柱心投影和可移半径
            """
            if a == SKIP or b == SKIP:
                return None
            reverse = i > j
            # 缓存一律按较小柱心编号在前的顺序保存，同一柱对的正反查询共用一项
            if reverse:
                i, a, j, b = j, b, i, a
            key = i, a, j, b
            if key not in pair_cache:
                stats["pairs"] += 1
                pair_cache[key] = pair_relation(groups[i][a], groups[j][b])
            cell = pair_cache[key]
            # 反向查询时交换两个截面的位置记录，分离和冲突标记仍适用于两个顺序
            return cell[::-1] if reverse and isinstance(cell, tuple) else cell
        return alignment_check

    @staticmethod
    @cache
    def _cover(d: int):
        """
        按截面维数 d 缓存检查函数，用于判断各邻柱能否盖满参考截面
        返回
            cover_check         单独做覆盖检查
        """
        # 同一截面维数共用轴端点坐标，首次通过柱数下界后再分配
        endpoints = None

        def symbolic_cover(sites: list[_Site], *, fixed: bool = False, expanded: bool = False) -> bool:
            """
            用 Z3 求解并检查固定或可移动的邻柱心能否覆盖整个参考截面
            输入
                sites               每项 (p, h) 是邻柱心的 d 维切向投影和可移半径，均以 τ̄ 为单位
                fixed               True 将邻柱心固定在投影位置，False 为每根邻柱选择一个允许的位置
                expanded            True 则将邻柱覆盖半径放宽到 1/2 + h
            返回
                固定中心时返回该组覆盖球是否盖满截面，可移动时返回是否存在一组能盖满截面的位置
                求解器返回 unknown 时抛出 RuntimeError
            """
            import z3
            def sq(vector):
                return z3.Sum([x * x for x in vector])

            def real(x):
                return z3.RealVal(repr(float(x)))

            # 用非线性实数算术求解距离平方和覆盖约束
            solver = z3.SolverFor("NRA")
            # positions 的第一项是固定在原点的参考柱心，其余项是各根邻柱的中心
            positions = [[real(0)] * d]
            for j, (point, travel) in enumerate(sites):
                p, h = [real(x) for x in point], real(travel)
                if fixed:
                    positions.append(p)
                    continue
                y = [z3.Real(f"y_{j}_{k}") for k in range(d)]
                # 求解器先加入对齐约束以求解具体 y 值（1）|y|^2 >= 1/9 (2) |y-p|^2 < h^2
                solver.add(sq([a - b for a, b in zip(y, p)]) < h ** 2,
                           sq(y) >= z3.Q(1, 9))
                positions.append(y)

            # 构造开球 (-2,2) 内的任意一点
            q = [z3.Real(f"q_{k}") for k in range(d)]
            if fixed:
                radii = [z3.Q(1, 2)] + [z3.Q(1, 2) + (real(h) if expanded else 0) for _, h in sites]
                # 只要有一个邻柱心到点 q 的距离小于自己的覆盖半径
                hit = z3.Or([sq([a - b for a, b in zip(q, y)]) < radius ** 2
                             for y, radius in zip(positions, radii)])
                solver.add(sq(q) < 4, z3.Not(hit))
            else:
                # 对任意点 q， positions 中必须至少有一个柱心 y 满足 τ̄/2-网的覆盖条件
                hit = z3.Or([z3.And(sq(y) < 4, sq([a - b for a, b in zip(q, y)]) < z3.Q(1, 4))
                             for y in positions])
                solver.add(z3.ForAll(q, z3.Implies(sq(q) < 4, hit)))
            result = solver.check()
            if result == z3.unknown:
                raise RuntimeError(f"连续覆盖求解未决：{solver.reason_unknown()}")
            return result == (z3.unsat if fixed else z3.sat)

        def cover_check(sites: list[_Site]) -> bool:
            """
            在范围内移动附近邻柱，判断能否实现（2b）中要求的覆盖条件
            输入
                sites      每项 (p, h) 是以 τ̄ 为单位，相邻柱心的 d 维切向投影和可移半径
            返回
                存在一组允许的中心位置，使半径 1/2 的开球盖满半径 2 的开截面时返回 True，其余情况返回 False
            """
            nonlocal endpoints
            # 只保留在允许切向移动范围内能进入半径为 2 开截面的邻柱心 (2b)
            relevant = [(p, h) for p, h in sites if np.linalg.norm(p) - h < 2]
            # 邻柱心构成的体积和至少要大于当前截面体积，即至少需要 (2/(1/2))ᵈ = 4ᵈ 个中心
            if len(relevant) + 1 < 4 ** d:
                return False
            # 每个维度取正、负边界点，共 2d 个
            if endpoints is None:
                pos_t_crd = 2 * np.eye(d)
                endpoints = np.stack((pos_t_crd, -pos_t_crd), axis=1).reshape(2 * d, d)
            for q in endpoints:
                # 所有邻柱心即使平移后仍没有覆盖当前点 q，且距离超过 1/2 时直接返回检验错误 （2b）
                if all(np.linalg.norm(q - p) - h > 0.5 for p, h in relevant):
                    return False

            # 取 1/3 <= ‖p‖ < 2 的邻柱心投影
            # （1）固定位置 p 即能盖满即检验成功（2）覆盖半径扩大盖不满则检验失败（3）纯遍历求解
            if symbolic_cover([(p, h) for p, h in relevant if 1 / 3 <= np.linalg.norm(p) < 2], fixed=True):
                return True
            if not symbolic_cover(relevant, fixed=True, expanded=True):
                return False
            return symbolic_cover(relevant)
        return cover_check

    @staticmethod
    def _probe_support(reference: Cylinder, centers: FloatArray, *, d: int, τ̄: float, c12: float):
        """
        找出每个轴向检查点可能由哪些邻柱心覆盖
        输入
            reference           参考柱，其截面基给出 d 条检查轴
            centers             潜在邻柱心坐标，形状 (k, n)，每行是一个候选邻柱的柱心
        返回
            形状 (4d, k) 的布尔表，行按 −2、−1、1、2 四个位置依次排列，每个位置含 d 条轴，列对应邻柱心
            True 表示该柱心有机会覆盖该点，某行全为 False 表示该参考方向必然漏盖
        """
        # 将各邻柱心换算为以参考柱心为原点、以 τ̄ 为长度单位的坐标
        delta = (centers - reference.x_i) / τ̄
        # 到轴向点 s·e 的距离平方为 ‖delta‖² + s² − 2s〈delta, e〉，结果按位置、轴、邻柱心排列
        distance_sq = (np.einsum("ij,ij->i", delta, delta) + _PROBES ** 2
                       - 2 * _PROBES * (delta @ reference.basis).T)
        # 邻柱覆盖半径 1/2，加上最大平移 c12，是它能覆盖该点的距离上界，比较时保留边界和舍入余量
        return (distance_sq <= (0.5 + c12) ** 2 + 64 * _EPS).reshape(4 * d, len(centers))
