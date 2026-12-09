from __future__ import annotations
from dataclasses import dataclass
from functools import wraps
from math import hypot, sqrt
import numpy as np
from numpy.typing import ArrayLike, NDArray
from scipy.linalg import norm, subspace_angles
from scipy.optimize import minimize


FloatArray = NDArray[np.float64]
# 开柱边界的相对舍入余量
_CONTACT_RTOL = 64 * np.finfo(np.float64).eps
# 旧关键字与论文参数名的对应关系
_OLD_NAMES = {
    "center": "x_i", "tau_bar": "τ̄", "tau": "τ", "volume_bound": "V",
    "r": "τ̄", "radius": "τ̄", "ratio": "c12",
}


def _readonly(value: ArrayLike) -> FloatArray:
    """将柱心或截面基复制为同形状的只读 float64 数组"""
    array = np.asarray(value, dtype=np.float64)
    return np.frombuffer(array.tobytes(), dtype=array.dtype).reshape(array.shape)


def _split(offset: FloatArray, basis: FloatArray) -> tuple[FloatArray, FloatArray]:
    """用正交基 basis (n, d) 将位移 offset (n,) 分解为切向坐标 (d,) 和法向位移 (n,)"""
    t_crd = basis.T @ offset
    return t_crd, offset - basis @ t_crd


def _paper_keywords(function):
    """包装 function，使旧关键字和对应的论文参数名都可用于调用"""
    @wraps(function)
    def call(*args, **kwargs):
        """将旧关键字换成论文符号，返回原函数的结果，重复指定同一参数时抛出 TypeError"""
        for key in kwargs.keys() & _OLD_NAMES.keys():
            value = kwargs.pop(key)
            kwargs = dict(**kwargs, **{_OLD_NAMES[key]: value})
        return function(*args, **kwargs)
    return call


@dataclass(frozen=True, eq=False, init=False)
class Cylinder:
    """
    开柱由柱心、中央截面的正交基和基本半径确定
    切向截面和法向截面分别是 d 维和 n−d 维开球
    """
    __slots__ = ("_x_i", "_basis", "_d", "_n", "τ̄")

    # 柱心的环境坐标 (n,)
    x_i: FloatArray
    # 中央截面的正交基 (n, d)，每列是一个单位切向量
    basis: FloatArray
    # 切向和法向共用的基本半径 τ̄ = c₁₂τ，见期刊版式 (80)
    τ̄: float

    @_paper_keywords
    def __init__(self, x_i: ArrayLike, basis: ArrayLike, τ̄: float) -> None:
        """
        构造开柱，保存只读坐标并记录截面维数 d 和环境维数 n
        输入
            x_i                 柱心的环境坐标 (n,)
            basis               中央截面的正交基 (n, d)
            τ̄                  基本柱的切向半径和法向半径，单位与坐标相同
        """
        object.__setattr__(self, "_x_i", _readonly(x_i))
        object.__setattr__(self, "_basis", _readonly(basis))
        object.__setattr__(self, "_d", self._basis.shape[1])
        object.__setattr__(self, "_n", self._x_i.size)
        object.__setattr__(self, "τ̄", float(τ̄))

    @property
    def x_i(self) -> FloatArray:
        """柱心的只读坐标视图 (n,)"""
        return self._x_i.view()

    @property
    def basis(self) -> FloatArray:
        """中央截面正交基的只读视图 (n, d)"""
        return self._basis.view()

    @property
    def d(self) -> int:
        """中央截面的维数"""
        return self._d

    @property
    def n(self) -> int:
        """柱所在环境空间的维数"""
        return self._n

    ambient_dim = n

    @property
    def center(self) -> FloatArray:
        """柱心 x_i 的旧属性名"""
        return self.x_i

    @property
    def tau_bar(self) -> float:
        """基本半径 τ̄ 的旧属性名"""
        return self.τ̄

    def __getstate__(self):
        """将柱的几何参数整理成存档列表 [x_i, basis, τ̄]"""
        return [self.x_i, self.basis, self.τ̄]

    def __setstate__(self, state):
        """从存档 [x_i, basis, τ̄] 恢复柱心、截面基和基本半径"""
        self.__init__(*state)

    def decompose(self, x: ArrayLike) -> tuple[FloatArray, FloatArray]:
        """
        将柱心指向点 x 的位移分解到中央截面和法空间
        输入
            x                   查询点的环境坐标 (n,)
        返回
            t_crd               切向坐标 (d,)，其环境向量为 basis @ t_crd
            n_vec               法向位移 (n,)，满足 x − x_i = basis @ t_crd + n_vec
        """
        return _split(np.asarray(x, dtype=np.float64) - self._x_i, self._basis)

    def contains(self, x: ArrayLike, *, scale: float = 1) -> bool:
        """
        判断点 x 是否位于放大后的开柱内
        输入
            x                   查询点的环境坐标 (n,)
            scale               切向半径和法向半径共用的放大倍数
        返回
            切向和法向位移长度均严格小于 scale·τ̄ 时返回 True
        """
        t_crd, n_vec = self.decompose(x)
        return max(norm(t_crd, check_finite=False), norm(n_vec, check_finite=False)) / self.τ̄ < scale

    def angle_to(self, other: Cylinder) -> float:
        """
        计算两根柱中央截面之间的最大主角，见期刊版 §12 定义 18
        输入
            other               同一环境空间中的另一根柱
        返回
            最大主角，单位为弧度，取值在 [0, π/2]
        """
        # subspace_angles 按主角从大到小排列
        return float(subspace_angles(self._basis, other._basis)[0])

    def intersects(self, other: Cylinder, *, scale: float = 1) -> bool:
        """
        判断两根开柱按相同倍数放大后是否有公共内点
        输入
            other               同一环境空间中的另一根柱，两柱的基本半径和截面维数可分别取值
            scale               同时作用于两根柱的半径倍数，成包时取 2
        返回
            有公共内点时返回 True，分离或仅边界接触时返回 False，数值求解未决时抛出 RuntimeError
        """
        small, large = (self, other) if self.τ̄ <= other.τ̄ else (other, self)
        return small._intersects_larger(large, scale)

    def _intersects_larger(self, other: Cylinder, scale: float) -> bool:
        """
        用小柱的内切球与外接球判断相交，剩余情况交给数值求解
        输入
            other               基本半径大于或等于当前柱的另一根柱
            scale               两根柱共用的半径放大倍数
        返回
            两柱有公共内点时返回 True，分离或仅接触时返回 False，求解未决时抛出 RuntimeError
        """
        delta = other._x_i - self._x_i
        t_crd, n_vec = _split(delta, other._basis)
        # 去掉共同的放大倍数，计算两柱心位移在切向和法向各超出大柱半径多少
        t_gap = norm(t_crd, check_finite=False) / scale - other.τ̄
        n_gap = norm(n_vec, check_finite=False) / scale - other.τ̄
        if np.array_equal(self._basis, other._basis):
            # 共用截面基时，两对开球在各自空间中都相交即可
            return max(t_gap, n_gap) < self.τ̄

        # 小柱心到大柱闭包的距离，与小柱的内切球半径 τ̄ 和外接球半径 √2·τ̄ 比较
        distance = hypot(max(t_gap, 0.0), max(n_gap, 0.0))
        roundoff = _CONTACT_RTOL * other.τ̄
        if distance < self.τ̄ - roundoff:
            return True
        if distance >= sqrt(2) * self.τ̄ + roundoff:
            return False

        # 以放大后的大柱半径为单位，分两次相除以免 scale·τ̄ 溢出或下溢
        delta = (delta / max(scale, other.τ̄)) / min(scale, other.τ̄)
        return _intersect_oriented(self._basis, other._basis, delta, self.τ̄ / other.τ̄)


def _intersect_oriented(first: FloatArray, second: FloatArray, delta: FloatArray, ratio: float) -> bool:
    """
    寻找同时满足两根开柱切向和法向半径约束的点
    输入
        first               小柱的截面正交基 (n, d₁)
        second              大柱的截面正交基 (n, d₂)
        delta               从小柱心指向大柱心的位移 (n,)，以放大后的大柱半径为单位
        ratio               小柱与大柱的半径比，取值在 (0, 1]
    返回
        找到公共内点时返回 True，判为分离或仅接触时返回 False，求解未决时抛出 RuntimeError
    """
    # 用包含两组截面基和柱心位移的 k 维空间求交，k = min(n, d₁ + d₂ + 1)
    # 正交投影保留切向坐标，法向距离只会减小或保持
    if delta.size > first.shape[1] + second.shape[1] + 1:
        frame, _ = np.linalg.qr(np.column_stack((first, second, delta)))
        first, second, delta = frame.T @ first, frame.T @ second, frame.T @ delta

    def components(point: FloatArray) -> FloatArray:
        """将小柱坐标 point (k,) 分解到两根柱，返回小柱切向、法向及大柱切向、法向位移 (4, k)"""
        # 每根柱以自身半径为单位，ratio·point − delta 为同一点在大柱下的坐标
        other_point = ratio * point - delta
        first_t_vec = first @ (first.T @ point)
        second_t_vec = second @ (second.T @ other_point)
        return np.stack((first_t_vec, point - first_t_vec, second_t_vec, other_point - second_t_vec))

    def squared_lengths(point: FloatArray) -> FloatArray:
        """返回点 point (k,) 的四项位移长度平方 (4,)，顺序与 components 的四行一致"""
        parts = components(point)
        return np.einsum("ij,ij->i", parts, parts)

    def slack(variables: FloatArray) -> FloatArray:
        """对变量 (point, t) 返回四项约束的余量 t − 位移长度平方，形状为 (4,)"""
        return variables[-1] - squared_lengths(variables[:-1])

    def slack_jacobian(variables: FloatArray) -> FloatArray:
        """返回余量对 (point, t) 的雅可比矩阵 (4, k+1)，最后一列为对上界 t 的导数"""
        gradients = -2 * components(variables[:-1])
        # 大柱的位移对小柱坐标求导还需乘半径比
        gradients[2:] *= ratio
        return np.column_stack((gradients, np.ones(4)))

    # 起点在柱心连线上，到两端的距离之比等于两柱半径之比
    start = delta / (1 + ratio)
    peak = max(squared_lengths(start))
    # 四项长度平方都小于 1 即为公共内点，向内留出舍入余量以区分边界接触
    interior = 1 - _CONTACT_RTOL
    if peak < interior:
        return True

    # SLSQP 最小化四项长度平方的共同上界 t，首轮未决时从所得点再求解一次
    objective_gradient = np.r_[np.zeros_like(start), 1.0]
    for tolerance in (1e-13, 1e-11):
        result = minimize(
            lambda variables: variables[-1], np.r_[start, peak],
            jac=lambda variables: objective_gradient,
            constraints={"type": "ineq", "fun": slack, "jac": slack_jacobian},
            method="SLSQP", options={"ftol": tolerance, "maxiter": 200},
        )
        start = result.x[:-1]
        peak = max(squared_lengths(start))
        if peak < interior:
            return True
        if result.success:
            return False
    raise RuntimeError(f"相交判定未收敛：{result.message}")
