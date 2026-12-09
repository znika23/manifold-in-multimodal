from __future__ import annotations
from dataclasses import dataclass
from functools import reduce
from itertools import combinations_with_replacement
from math import ceil, sqrt
import numpy as np
from scipy import sparse
from scipy.interpolate import NdBSpline
from scipy.spatial import KDTree
if __package__:
    from .cylinder import Cylinder, FloatArray, _paper_keywords
    from .sample import SampleSet
else:
    from cylinder import Cylinder, FloatArray, _paper_keywords
    from sample import SampleSet


@dataclass(eq=False)
class ManifoldPatch:
    """
    一根柱内的局部流形片。用单位柱中的三次样条表示向量函数 f，再按式 (114) 恢复物理尺度。
    辅助网格控制系数共同确定各代表点的二阶 Taylor 数据和它们之间的 C² 延拓。
    """
    cylinder: Cylinder
    # 以下默认以 τ̄ 为单位
    sites: FloatArray                       # (m, d)      每组代表点的切向坐标
    weights: FloatArray                     # (m,)        每组样本占柱内所有样本比例
    targets: FloatArray                     # (m, n)      每组平均法向位移
    spline: NdBSpline                       # (d,) → (k,) 由切向坐标计算各法向位移分量
    directions: FloatArray                  # (k, n)      每行是一个法向分量在环境空间中对应的方向
    @classmethod
    @_paper_keywords
    def fit(cls, cylinder: Cylinder, samples: SampleSet, *, τ: float, tol: float) -> ManifoldPatch:
        """
        取基本柱内的样本，求受 C² 范数约束的局部图（式 (113)）。
        输入
            cylinder, samples   当前柱、同一环境坐标系下的样本集
            τ                   流形 reach 下界
            tol                 单位柱内的局部误差预算，同时用作切向分组半径
        返回
            可在本柱坐标中查询的流形片，同一数据、柱和拟合参数可以跨包复用
        """
        radius = cylinder.τ̄
        ids = samples.indices_in_ball(cylinder.x_i, sqrt(2) * radius)
        offsets = (samples.points[ids] - cylinder.x_i) / radius
        tangent = offsets @ cylinder.basis
        normal = offsets - tangent @ cylinder.basis.T
        inside = (np.linalg.norm(tangent, axis=1) < 1) & (np.linalg.norm(normal, axis=1) < 1)
        sites, weights, targets = cls._group_samples(tangent[inside], normal[inside], tol)
        if len(sites) == 0:
            # 空柱没有残差项，取中央截面作为零位移图
            knots = (np.repeat([-1., 1.], 4),) * cylinder.d
            spline = NdBSpline(knots, np.zeros((4,) * cylinder.d + (1,)), 3)
            return cls(cylinder, sites, weights, targets, spline, np.zeros((1, cylinder.n)))

        # 目标全在这些法向量张成的空间内，正交投影保持可行并使平方残差只减不增
        _, singular, vectors = np.linalg.svd(targets, full_matrices=False)
        threshold = np.finfo(float).eps * max(targets.shape) * max(1., singular[0])
        directions = vectors[:max(1, np.count_nonzero(singular > threshold))]
        spline = cls._solve_jets(sites, weights, targets @ directions.T, 2 * radius / τ, tol)
        return cls(cylinder, sites, weights, targets, spline, directions)

    @staticmethod
    def _group_samples(tangent, normal, tol):
        """按原行序选代表点，把半径 tol 内尚未分组的行归入该组，返回式 (110) 的三项数据。"""
        tree = KDTree(tangent)
        assigned = np.zeros(len(tangent), dtype=bool)
        representatives, counts, means = [], [], []
        radius = np.nextafter(tol, 0.)
        for i, point in enumerate(tangent):
            if not assigned[i]:
                near = np.asarray(tree.query_ball_point(point, radius), dtype=np.intp)
                group = near[~assigned[near]]
                assigned[group] = True
                representatives.append(i)
                counts.append(len(group))
                means.append(normal[group].mean(axis=0))
        return (tangent[representatives], np.asarray(counts, dtype=float) / len(tangent),
                np.asarray(means).reshape(-1, normal.shape[1]))

    @staticmethod
    def _solve_jets(sites, weights, targets, bound, tol):
        """
        在有限三次 B 样条空间中求解 §13.3 的加权平方残差。
        输入
            sites, weights      单位柱中的代表点 (m,d) 及其频率 (m,)
            targets             各组的平均法向位移 (m,k)，用 k 个法向坐标表示
            bound               式 (113) 的 2τ̄/τ，同时约束各输出分量合成的向量范数
        返回
            拟合样条，其值、一阶和二阶导数给出一份相容的 Whitney 场
        """
        import clarabel

        m, d = sites.shape
        k = targets.shape[1]
        # 网格随代表点数量细分。每轴的三次样条在内部结点保持二阶连续。
        cells = ceil(m ** (1 / d))
        knots = np.r_[[-1.] * 3, np.linspace(-1., 1., cells + 1), [1.] * 3]
        width = cells + 3
        shape = (width,) * d
        design = NdBSpline.design_matrix(sites, (knots,) * d, (3,) * d)
        design.resize((m, width ** d))

        # 某一阶导数仍是非负基函数的单位分解。只要该导数的各控制向量长度 ≤ bound，
        # 整个单位柱都满足同一上界。下列稀疏差分分别产生原函数、一阶、二阶的控制系数。
        one_dim = [sparse.eye(width, format="csr")]
        for order in (1, 2):
            count = width - order
            span = knots[4:4 + count] - knots[order:order + count]
            diff = sparse.diags((-np.ones(count), np.ones(count)), (0, 1), shape=(count, count + 1))
            one_dim.append(sparse.diags((4 - order) / span) @ diff @ one_dim[-1])
        blocks = []
        for order in range(3):
            for axes in combinations_with_replacement(range(d), order):
                factors = [one_dim[axes.count(j)] for j in range(d)]
                blocks.append(reduce(sparse.kron, factors).tocsr())
        operator = sparse.vstack(blocks, format="csr")
        limits = np.full(operator.shape[0], bound)
        limits[:width ** d] = min(1., bound)

        # 每个控制位置一个二阶锥，k 个法向分量共同占用同一个范数上限
        cone_map = sparse.vstack([sparse.csr_matrix((1, k)), sparse.eye(k)], format="csc")
        constraints = -sparse.kron(operator, cone_map, format="csc")
        rhs = np.zeros((len(limits), k + 1))
        rhs[:, 0] = limits
        cones = [clarabel.SecondOrderConeT(k + 1)] * len(limits)

        weighted = design.multiply(weights[:, None])
        gram = weighted.T @ design
        # 数据同样贴合时偏好曲率小的延拓。这项对可行目标的贡献至多为 tol 的千分之一。
        curvature = sparse.vstack(blocks[1 + d:], format="csr")
        gram += (0.001 * tol / (curvature.shape[0] * bound ** 2)) * (curvature.T @ curvature)
        quadratic = sparse.triu(2 * sparse.kron(gram, sparse.eye(k)), format="csc")
        linear = -2 * np.asarray(weighted.T @ targets).ravel()
        settings = clarabel.DefaultSettings()
        settings.verbose = False
        solution = clarabel.DefaultSolver(quadratic, linear, constraints, rhs.ravel(), cones, settings).solve()
        if solution.status not in (clarabel.SolverStatus.Solved, clarabel.SolverStatus.AlmostSolved):
            raise RuntimeError(f"局部流形片求解未收敛：{solution.status}")
        return NdBSpline((knots,) * d, np.asarray(solution.x).reshape(shape + (k,)), 3)

    @property
    def loss(self) -> float:
        """第 13.3 节的组均值加权残差 ζ，乘 τ̄² 恢复为原坐标的距离平方。"""
        residual = self.targets - self.spline(self.sites) @ self.directions
        return float(self.weights @ np.sum(residual ** 2, axis=1)) * self.cylinder.τ̄ ** 2

    def graph_point(self, u: FloatArray) -> FloatArray:
        """将本柱切向坐标 (..., d) 映射为局部图上的点 (..., n)，输入和输出均为原始尺度。"""
        c = self.cylinder
        u = np.asarray(u)
        return c.x_i + u @ c.basis.T + c.τ̄ * (self.spline(u / c.τ̄) @ self.directions)

    def jet(self, u: FloatArray, orders: tuple[int, ...]) -> FloatArray:
        """给出物理坐标 u 处法向函数的指定偏导，orders 的总阶取 0、1 或 2。"""
        radius = self.cylinder.τ̄
        coefficients = self.spline(np.asarray(u) / radius, nu=orders)
        return radius ** (1 - sum(orders)) * (coefficients @ self.directions)
