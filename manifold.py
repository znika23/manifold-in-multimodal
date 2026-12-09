from __future__ import annotations
from functools import lru_cache
from math import sqrt
from typing import Iterable, Iterator
import numpy as np
from scipy.spatial import KDTree
if __package__:
    from .cylinder_packet import CylinderPacket, _bump, _field_derivatives, _local_frame
    from .manifold_patch import ManifoldPatch
    from .sample import SampleSet
else:
    from cylinder_packet import CylinderPacket, _bump, _field_derivatives, _local_frame
    from manifold_patch import ManifoldPatch
    from sample import SampleSet


# 坐标迭代在单位柱内进行，这一精度与环境坐标的量级无关
_ROOT_TOL = 1e-10


class Manifold:
    """
    一个柱包对应的一张流形。patches[i] 是第 i 根柱自己的图，共同纤维和拼接权重由当前包决定。
    point 查询式 (121) 给出的流形点，squared_distances 逐样本估计到这张流形的距离平方。
    """
    def __init__(self, packet: CylinderPacket, patches: tuple[ManifoldPatch, ...]):
        self.packet = packet
        self.patches = tuple(patches)
        self.centers = np.asarray([c.x_i for c in packet.cylinders])
        neighbors = packet._potential_neighbors(self.centers, packet.τ̄)
        self.charts = [self._chart(i, [i, *others]) for i, others in enumerate(neighbors)]

    def _chart(self, i, members):
        """以第 i 根柱为原点，将邻柱的柱心和切向基表示在它们共同张成的正交空间中。"""
        offsets = (self.centers[members] - self.centers[i]) / self.packet.τ̄
        bases = np.asarray([self.packet.cylinders[j].basis for j in members])
        frame, centers, bases = _local_frame(offsets, bases)
        return members, frame, centers, bases

    def _base_and_fiber(self, i, tangent):
        """
        固定参考柱的切向坐标 tangent (b,d)，求基底点和纤维方向（式 (89)、(115)）。
        返回单位柱坐标中的基底点 (b,k) 和 Hessian 最低 d 个特征方向 (b,k,d)。
        这些低特征方向的正交补就是纤维，无须构造环境空间的 n−d 根法向轴。
        """
        _, _, centers, bases = self.charts[i]
        reference = bases[0]
        base = tangent @ reference.T
        if reference.shape[0] == self.packet.d:
            # 所有邻柱都在同一仿射平面上，基底就是这个平面
            return base, np.broadcast_to(reference, (len(base), *reference.shape))
        for _ in range(50):
            grad, hess = _field_derivatives(base, centers, bases)
            low = np.linalg.eigh(hess)[1][:, :, :self.packet.d]
            high_grad = grad - np.einsum("bkd,bd->bk", low, np.einsum("bkd,bk->bd", low, grad))
            if np.max(np.linalg.norm(high_grad, axis=1), initial=0.) <= _ROOT_TOL:
                return base, low
            # 平方法向距离的 Hessian 为 2I，沿参考柱的法空间修正，切向坐标始终固定
            base -= 0.5 * (high_grad - (high_grad @ reference) @ reference.T)
        raise RuntimeError("基底方程 Π_hi(p)∇F(p)=0 未收敛")

    def _section_on_fiber(self, j, base, low, frame):
        """
        对每个基底点求第 j 张局部图与其纤维的交点（式 (117)）。
        base 是环境坐标，low 是局部正交基 frame 中的 d 个低特征方向。
        """
        patch = self.patches[j]
        c = patch.cylinder
        low_t = low.transpose(0, 2, 1)
        matrix = low_t @ (frame.T @ c.basis)
        rhs = low_t @ (((base - c.x_i) @ frame)[:, :, None])
        tangent = np.linalg.solve(matrix, rhs)[:, :, 0]
        for _ in range(30):
            point = patch.graph_point(tangent)
            residual = low_t @ (((point - base) @ frame)[:, :, None])
            if np.max(np.linalg.norm(residual[:, :, 0], axis=1)) <= c.τ̄ * _ROOT_TOL:
                return point
            tangent -= np.linalg.solve(matrix, residual)[:, :, 0]
        raise RuntimeError("局部流形片与纤维的交点未收敛")

    def point(self, i, u):
        """
        从第 i 张图的切向坐标求最终流形点。u 的形状为 (...,d)，半径及输出均为原始尺度。
        同一基点上的各交点按基本柱尺度 τ̄ 的权重拼接（式 (118)–(121)）。
        """
        u = np.asarray(u)
        radius = self.packet.τ̄
        members, frame, centers, bases = self.charts[i]
        base, low = self._base_and_fiber(i, u.reshape(-1, self.packet.d) / radius)
        delta = base[:, None, :] - centers
        tangent = np.einsum("bmk,mkd->bmd", delta, bases)
        normal = delta - np.einsum("bmd,mkd->bmk", tangent, bases)
        weights = _bump(np.linalg.norm(tangent, axis=2))[0] * (np.linalg.norm(normal, axis=2) < 1)
        weights /= weights.sum(axis=1, keepdims=True)
        base = self.centers[i] + radius * (base @ frame.T)
        points = np.zeros_like(base)
        for column in np.flatnonzero(np.any(weights > 0, axis=0)):
            rows = np.flatnonzero(weights[:, column] > 0)
            local = self._section_on_fiber(members[column], base[rows], low[rows], frame)
            points[rows] += weights[rows, column, None] * local
        return points.reshape(u.shape[:-1] + (self.packet.n,))

    def _distances_in_chart(self, i, points):
        """
        用柱平面上的投影作初值，在第 i 张图的 d 维切向球内求局部最近点。
        各行分别保留迄今最小的平方距离，返回数值搜索得到的距离估计。
        """
        c = self.packet.cylinders[i]
        radius = c.τ̄

        def in_ball(u):
            return u / np.maximum(1., np.linalg.norm(u, axis=1, keepdims=True) / (1 - 1e-8))

        u = in_ball(((points - c.x_i) @ c.basis) / radius)
        current = self.point(i, radius * u)
        squared = np.sum((current - points) ** 2, axis=1)
        active = np.arange(len(points))
        # 每次只对仍有改进的行计算 d 个切向导数，靠近球面时向内作差分
        for _ in range(12):
            z = u[active]
            h = np.where(z > 0, -1e-5, 1e-5)
            probes = z[:, None, :] + h[:, :, None] * np.eye(c.d)
            jac = (self.point(i, radius * probes) - current[active, None, :]) / h[:, :, None]
            residual = points[active] - current[active]
            step = np.linalg.solve(jac @ jac.transpose(0, 2, 1), jac @ residual[:, :, None])[:, :, 0]
            trial = in_ball(z + step)
            updated = self.point(i, radius * trial)
            trial_loss = np.sum((updated - points[active]) ** 2, axis=1)
            improved = trial_loss < squared[active]
            rows = active[improved]
            squared[rows], u[rows], current[rows] = trial_loss[improved], trial[improved], updated[improved]
            active = active[improved & (np.linalg.norm(trial - z, axis=1) > 1e-8)]
            if not len(active):
                break
        return squared

    def squared_distances(self, X):
        """
        输入原始样本矩阵 (N,n)，返回每一行到流形的平方距离估计 (N,)，包括基本柱外的样本。
        由已知流形点给出上界，然后逐张图缩小上界，各图重叠时按样本行号取最小值。
        """
        X = np.asarray(X)
        origins = np.array([self.point(i, np.zeros(self.packet.d)) for i in range(self.packet.N̄)])
        best = KDTree(origins).query(X)[0] ** 2
        # 基点和第 j 个局部交点同处基本柱 j，相距至多 2√2τ̄。基点距本图柱心至多 √2τ̄。
        chart_radius = 3 * sqrt(2) * self.packet.τ̄
        for i, center in enumerate(self.centers):
            rows = np.flatnonzero(np.linalg.norm(X - center, axis=1) < np.sqrt(best) + chart_radius)
            for start in range(0, len(rows), 128):
                batch = rows[start:start + 128]
                best[batch] = np.minimum(best[batch], self._distances_in_chart(i, X[batch]))
        return best


def fit_packets(packets: Iterable[CylinderPacket], samples: SampleSet, *, epsilon: float = 1e-4,
                cache_size: int = 256) -> Iterator[Manifold]:
    """
    逐个将合法柱包拟合成流形。epsilon 为原坐标下的均方误差预算，缓存仅属于本次遍历。
    每根柱分得 epsilon/N̄，换算到单位柱的平方距离后再用于分组和局部求解（式 (145)）。
    """
    @lru_cache(maxsize=cache_size)
    def fit_one(cylinder, τ, tol):
        return ManifoldPatch.fit(cylinder, samples, τ=τ, tol=tol)

    for packet in packets:
        tol = epsilon / (packet.N̄ * packet.τ̄ ** 2)
        patches = tuple(fit_one(c, packet.τ, tol) for c in packet.cylinders)
        yield Manifold(packet, patches)
