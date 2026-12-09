from __future__ import annotations
from functools import cached_property
from math import isfinite
import numpy as np
from numpy.typing import ArrayLike, NDArray
from scipy.spatial import KDTree


class SampleSet:
    """按原行序保存样本，提供邻域查询和基于几何位置的柱心选择。"""

    def __init__(self, points: ArrayLike) -> None:
        """
        按原行序保存样本坐标的只读副本
        输入
            points              有限实数矩阵 (N, n)，N 为样本数，n 为环境维数
        """
        if np.iscomplexobj(points):
            raise ValueError("样本坐标必须为实数")
        data = np.asarray_chkfinite(points, dtype=np.float64)
        if data.ndim != 2 or data.shape[1] == 0:
            raise ValueError("points 应为形状 (N, n) 的矩阵，且环境维数 n 至少为 1")
        # 用独立的只读缓冲区保存坐标，使样本点与后续建立的空间索引始终对应
        self._points = np.frombuffer(data.tobytes(), dtype=data.dtype).reshape(data.shape)

    @property
    def points(self) -> NDArray[np.float64]:
        """按原行序排列的只读样本坐标 (N, n)"""
        return self._points.view()

    def __len__(self) -> int:
        """样本数 N"""
        return self._points.shape[0]

    @property
    def n(self) -> int:
        """样本所在环境空间的维数"""
        return self._points.shape[1]

    ambient_dim = n

    @cached_property
    def support(self) -> SampleSet:
        """按坐标排序的不同观测位置，供选柱心和估计局部方向共用。"""
        return SampleSet(np.unique(self._points, axis=0))

    @cached_property
    def _tree(self) -> KDTree:
        """首次查询时由样本坐标建立的 KDTree，树中编号与原始行号一致"""
        return KDTree(self._points)

    def select_centers(self, radius: float) -> NDArray[np.float64]:
        """从样本的不同观测位置选取候选柱心，返回坐标矩阵 (m, n)。

        radius 是基本柱半径。优先选邻域内位置多、靠近邻域均值的点，得分相同时按坐标顺序。
        代表点按坐标顺序返回，任意两个代表点的距离大于 0.39 × radius。
        """
        radius = self._radius(radius)
        separation = 0.39 * radius
        support = self.support
        points = support._points
        counts = np.empty(len(points), dtype=np.intp)
        offsets = np.empty(len(points))
        for i, point in enumerate(points):
            neighbors = support._query_ball(point, separation)
            counts[i] = len(neighbors)
            offsets[i] = np.linalg.norm((points[neighbors] - point).mean(axis=0))

        # 按几何得分选点，用同一棵支撑点树标记已经覆盖的位置。
        covered = np.zeros(len(points), dtype=bool)
        selected = np.zeros(len(points), dtype=bool)
        for i in np.lexsort((offsets, -counts)):
            if not covered[i]:
                selected[i] = True
                covered[support._query_ball(points[i], separation)] = True

        return points[selected]

    def indices_in_ball(self, center: ArrayLike, radius: float) -> NDArray[np.intp]:
        """
        查询以 center 为球心的欧氏闭球
        输入
            center              球心在样本坐标系中的位置 (n,)
            radius              闭球半径，与样本坐标同单位，允许为零
        返回
            距球心不超过 radius 的样本行号 (k,)，按原行序排列
        """
        if np.iscomplexobj(center):
            raise ValueError("球心坐标必须为实数")
        center = np.asarray_chkfinite(center, dtype=np.float64)
        if center.shape != (self.ambient_dim,):
            raise ValueError("球心的维数必须与样本的环境维数相同")
        return self._query_ball(center, self._radius(radius))

    def _query_ball(self, center: NDArray[np.float64], radius: float) -> NDArray[np.intp]:
        """
        先用外接方盒选出候选样本，再按欧氏距离筛选
        输入
            center              球心的环境坐标 (n,)
            radius              已确定的有限非负半径
        返回
            闭球内的原始行号 (k,)，按升序排列
        """
        # 闭球内每个坐标差的绝对值至多为 radius，先按最大坐标偏差查树
        try:
            indices = self._tree.query_ball_point(center, radius, p=np.inf, return_sorted=True)
        except ValueError:
            # 极大坐标可能使树查询溢出，逐行应用同一个方盒条件
            with np.errstate(over="ignore"):
                max_offset = np.max(np.abs(self._points - center), axis=1)
            indices = np.flatnonzero(max_offset <= radius)
        indices = np.asarray(indices, dtype=np.intp)

        # hypot 逐坐标计算欧氏距离，避免先平方造成溢出
        with np.errstate(over="ignore"):
            offsets = self._points[indices] - center
            distances = np.hypot.reduce(offsets, axis=1, initial=0.0)
        return indices[distances <= radius]

    @staticmethod
    def _radius(value: float) -> float:
        """将有限非负的实标量 value 转为浮点半径"""
        if np.ndim(value) != 0 or np.iscomplexobj(value):
            raise ValueError("半径必须为有限非负实数")
        value = float(value)
        if not isfinite(value) or value < 0:
            raise ValueError("半径必须为有限非负实数")
        return value
