"""从 token 隐状态构造柱包、拟合局部流形片，按样本均方距离比较拼接后的流形。"""

from __future__ import annotations
import argparse
from itertools import islice
from math import ceil, sqrt
import numpy as np
from scipy.linalg import subspace_angles
from scipy.spatial import KDTree
if __package__:
    from .sample import SampleSet
    from .cylinder import Cylinder, _paper_keywords
    from .cylinder_packet import CylinderPacket, METHODS
    from .manifold import fit_packets
else:
    from sample import SampleSet
    from cylinder import Cylinder, _paper_keywords
    from cylinder_packet import CylinderPacket, METHODS
    from manifold import fit_packets


# 判断局部位移矩阵数值秩时使用的浮点精度
_EPS = np.finfo(float).eps


def hidden_state_scene(seed=0, ambiguous=6, *, width=128, tokens=128, gap=0):
    """
    将圆环嵌入隐状态空间，在每个 token 位置生成 11 个上下文的样本
    输入
        seed                随机种子，决定嵌入方向、环的起点和上下文扰动
        ambiguous           加入较强干扰方向的 token 位置数
        width               隐状态的通道数 n，嵌入需要至少 5 个通道
        tokens              完整圆环上的 token 位置数
        gap                 从环上连续删去的位置数，0 表示完整圆环
    返回
        states              合成隐状态 (11, T, n)，T = tokens − gap
        t_unt               各保留位置的真实单位切线 (T, n)，供实验核对方向
        τ̄                  基本柱的切向半径和法向半径
        τ                   合成圆环的 reach 下界
    """
    rng = np.random.default_rng(seed)
    radius = 0.60
    # 将相邻位置的弦长设为 0.82τ̄，reach 下界取圆半径的十分之一
    τ̄ = 2 * radius * np.sin(np.pi / tokens) / 0.82
    τ = radius / 10

    # 先为每个通道抽取尺度，再取五个正交方向，前两个方向张成圆平面
    channel_scale = np.exp(rng.normal(0, 0.5, width))
    axes, _ = np.linalg.qr(rng.normal(size=(width, 5)) * channel_scale[:, None])
    positions = np.arange(tokens)
    phase = positions * (2 * np.pi / tokens) + rng.uniform(0, 2 * np.pi)
    if gap:
        start = rng.integers(tokens)
        phase = phase[(positions - start) % tokens >= gap]

    # 每个位置的径向和切向单位向量 (T, n)，沿第五个方向平移整个圆环
    cos_phase, sin_phase = np.cos(phase)[:, None], np.sin(phase)[:, None]
    n_unt = cos_phase * axes[:, 0] + sin_phase * axes[:, 1]
    t_unt = -sin_phase * axes[:, 0] + cos_phase * axes[:, 1]
    anchors = 0.22 * axes[:, 4] + radius * n_unt

    # strength 以 τ̄ 为单位，relative 是干扰幅度与切向幅度之比
    count = len(phase)
    strength = rng.uniform(0.17, 0.21, count)
    relative = np.full(count, 0.07)
    locations = rng.choice(count, size=ambiguous, replace=False)
    # 歧义位置有 55% 的概率让干扰强于切线，局部 SVD 会将干扰排在前面
    relative[locations] = np.where(rng.random(ambiguous) < 0.55, rng.uniform(1.22, 1.52, ambiguous),
                                   rng.uniform(0.63, 0.84, ambiguous))
    t_vec = τ̄ * strength[:, None] * t_unt
    distractor_n_vec = τ̄ * (strength * relative)[:, None] * axes[:, 2]
    residual_n_vec = τ̄ * rng.uniform(0.002, 0.009, (count, 1)) * axes[:, 3]

    # 一个中心样本加五对对称扰动，保留每个 token 的真实切线用于评分
    offsets = (t_vec, distractor_n_vec, 0.7 * t_vec, 0.7 * distractor_n_vec, residual_n_vec)
    states = np.stack([anchors] + [anchors + sign * v for v in offsets for sign in (1, -1)])
    return states, t_unt, τ̄, τ


def candidate_bases(offsets, nearby_centers, d, direction_net=None):
    """
    生成一个柱心的候选中央截面，并按其与局部样本参考面的最大夹角排序
    输入
        offsets             邻域样本相对当前柱心的位移 (k, n)
        nearby_centers      邻近柱心相对当前柱心的位移 (s, n)，使用公共方向网时可为 None
        d                   中央截面的维数
        direction_net       公共方向网 (K, n, d)，每个基的列正交归一，None 表示从数据估计
    返回
        候选正交基列表，每项形状为 (n, d)，样本秩不足 d 时保留候选的原顺序
    """
    _, singular, vh = np.linalg.svd(offsets, full_matrices=False)
    if direction_net is None:
        # 邻近柱心位移的前 d 个右奇异向量给出较大邻域上的截面
        _, coarse_s, coarse_vh = np.linalg.svd(nearby_centers, full_matrices=False)
        options = []
        if len(coarse_s) >= d and coarse_s[d - 1] > _EPS * max(nearby_centers.shape) * coarse_s[0]:
            options.append(coarse_vh[:d].T)

        # 局部样本最多提供两组连续的 d 个方向，组内最小奇异值须超过最大奇异值的 45%
        for start, end in ((0, d), (d, 2 * d)):
            if end <= len(singular) and singular[end - 1] > 0.45 * singular[0]:
                basis = vh[start:end].T
                # 与每个已有截面的最大主角均超过 3° 时，保留这个方向
                if all(subspace_angles(basis, other)[0] > np.deg2rad(3) for other in options):
                    options.append(basis)
    else:
        options = list(direction_net)

    # 局部样本有 d 个独立方向时，取前 d 个右奇异向量作为排序的参考面
    if len(singular) < d or singular[d - 1] <= _EPS * max(offsets.shape) * singular[0]:
        return options
    reference = vh[:d].T
    return sorted(options, key=lambda basis: subspace_angles(reference, basis)[0])


def lattice_centers(n, spacing):
    """
    逐个枚举开单位球中的格点，用作完整格点模式的候选柱心（Def 19）
    输入
        n                   环境空间的维数
        spacing             每条坐标轴上的格距，与样本坐标同单位
    返回
        逐个生成环境坐标 (n,)，每个坐标分量均为 spacing 的整数倍
    """
    def extend(prefix, squared):
        """补全整数格坐标前缀 prefix，squared 是前缀的平方和，逐个生成完整格点 (n,)"""
        if len(prefix) == n:
            yield spacing * np.asarray(prefix, dtype=float)
            return
        # 给定前缀后，下一维整数 k 必须满足 (squared + k²)·spacing² < 1
        bound = ceil(sqrt(max(0.0, spacing ** -2 - squared)))
        for k in range(-bound, bound + 1):
            total = squared + k * k
            if total * spacing ** 2 < 1:
                yield from extend((*prefix, k), total)

    yield from extend((), 0)


@_paper_keywords
def prepare_groups(states, τ̄, *, d=1, grid_spacing=None, direction_net=None, full_lattice=False):
    """
    从隐状态构造样本集，选取柱心，并在每个柱心处生成候选柱
    输入
        states              开单位球内的隐状态 (..., n)，末轴是通道，其余轴按原序展平为 N 行
        τ̄                  基本柱的切向半径和法向半径，单位与坐标相同
        d                   中央截面的维数
        grid_spacing        格点间距，用于将代表点吸附到格点或枚举完整格点
        direction_net       公共方向网 (K, n, d)，None 表示用附近的样本和柱心估计方向
        full_lattice        True 枚举开单位球中的所有格点
    返回
        samples             保存原始样本矩阵 (N, n) 的 SampleSet
        centers             至少有一个候选方向的柱心坐标 (m, n)
        groups              长度为 m 的列表，groups[i] 是 centers[i] 处按偏好排序的候选柱元组
    """
    data = np.asarray(states)
    samples = SampleSet(data.reshape(-1, data.shape[-1]))
    centers = None if full_lattice else samples.select_centers(τ̄)
    centers, groups = groups_at_centers(samples.support, centers, τ̄, d=d, grid_spacing=grid_spacing,
                                        direction_net=direction_net)
    return samples, centers, groups


def groups_at_centers(support, centers, τ̄, *, d, grid_spacing, direction_net):
    """在给定柱心处用 support 的邻域估计候选方向，返回保留的柱心和对应柱组。

    centers 为 None 时枚举完整格点。给定柱心和格距时，先把柱心吸附到格点上。
    """
    points = support.points
    if centers is None:
        centers = np.array(list(lattice_centers(support.n, grid_spacing)))
    elif grid_spacing is not None:
        snapped = np.rint(centers / grid_spacing) * grid_spacing
        _, indices = np.unique(snapped, axis=0, return_index=True)
        centers = snapped[np.sort(indices)]
    if grid_spacing is not None:
        # 吸附可能把柱心移到球面或球外
        centers = centers[np.linalg.norm(centers, axis=1) < 1]

    tree = KDTree(centers) if direction_net is None else None
    kept, groups = [], []
    for i, x_i in enumerate(centers):
        # 半径 0.45τ̄ 内的样本给出局部方向，最多 2d+1 个邻近柱心（含自身）给出较大邻域的方向
        ids = support.indices_in_ball(x_i, 0.45 * τ̄)
        offsets = points[ids] - x_i
        nearby = None
        if tree is not None:
            _, indices = tree.query(x_i, k=min(len(centers), 2 * d + 1))
            nearby = centers[np.atleast_1d(indices)] - x_i
        bases = candidate_bases(offsets, nearby, d, direction_net)
        if bases:
            kept.append(i)
            groups.append(tuple(Cylinder(x_i, basis, τ̄) for basis in bases))
    return centers[kept], groups


def main():
    """
    从命令行运行样本构造、柱包搜索、流形拟合与逐样本评分
    返回
        已评估候选中均方距离最小的 Manifold，未产出候选时返回 None
    """
    parser = argparse.ArgumentParser(description=__doc__)
    # 输入数据与合成场景
    parser.add_argument("--input", help="单位球坐标下的隐状态 .npy")
    parser.add_argument("--net", help="公共截面方向网 .npy，形状 (K, n, d)")
    parser.add_argument("--seed", type=int, default=7)
    parser.add_argument("--ambiguous", type=int, default=8)
    parser.add_argument("--width", type=int, default=128)
    # 几何参数与格点选心
    parser.add_argument("--d", type=int, default=1)
    parser.add_argument("--τ̄", "--tau-bar", dest="τ̄", type=float)
    parser.add_argument("--τ", "--tau", dest="τ", type=float)
    parser.add_argument("--V", "--volume", dest="V", type=float, help="体积上界 V，默认允许所有代表柱心入选")
    parser.add_argument("--grid-spacing", type=float)
    parser.add_argument("--full-lattice", action="store_true", help="枚举整个单位球的格点，适用于低维")
    # 柱包搜索方法、跳过代价、结果数和节点预算
    parser.add_argument("--skip-cost", type=int, help="跳过一个有候选方向的柱心的代价。默认使用全部代表柱心，完整格点模式默认代价为 1")
    parser.add_argument("--method", choices=METHODS, default="propagate")
    parser.add_argument("--top", type=int, default=1)
    parser.add_argument("--nodes", type=int)
    parser.add_argument("--epsilon", type=float, default=1e-4, help="原坐标下用于局部拟合的均方误差预算")
    args = parser.parse_args()

    if args.full_lattice and args.grid_spacing is None:
        parser.error("完整格点枚举需要 --grid-spacing")
    if args.input:
        if args.τ is None or args.τ̄ is None:
            parser.error("外部激活需要在其坐标尺度下指定 --tau 和 --tau-bar")
        states, τ̄, τ = np.load(args.input), args.τ̄, args.τ
    else:
        # 合成场景提供默认尺度，命令行可分别指定 τ̄ 和 τ
        states, _, τ̄, τ = hidden_state_scene(args.seed, args.ambiguous, width=args.width)
        τ̄ = τ̄ if args.τ̄ is None else args.τ̄
        τ = τ if args.τ is None else args.τ

    net = np.load(args.net) if args.net else None
    samples, centers, groups = prepare_groups(states, τ̄, d=args.d, grid_spacing=args.grid_spacing,
                                             direction_net=net, full_lattice=args.full_lattice)
    # 默认让柱数上限 ⌊V/τᵈ⌋ 等于柱心数
    V = args.V if args.V is not None else (len(centers) + 0.5) * τ ** args.d
    print(f"隐状态 {states.shape}，样本 {len(samples)}，柱心 {len(centers)}，"
          f"有多个候选方向的柱心 {sum(len(g) > 1 for g in groups)}")

    # 完整格点模式默认允许以代价 1 跳过柱心
    skip_cost = 1 if args.full_lattice and args.skip_cost is None else args.skip_cost
    stats = {}
    packets = CylinderPacket.iter_valid(groups, τ=τ, V=V, method=args.method,
                                       skip_cost=skip_cost, node_budget=args.nodes, stats=stats)
    best, best_loss = None, np.inf
    for k, model in enumerate(fit_packets(islice(packets, args.top), samples, epsilon=args.epsilon), start=1):
        loss = float(model.squared_distances(samples.points).mean())
        print(f"柱包 {k}：{model.packet.N̄} 根柱，总代价 {stats['cost']}，样本均方距离 {loss:.8g}")
        if loss < best_loss:
            best, best_loss, best_index = model, loss, k
    if best is not None:
        outcome = "达标" if best_loss <= args.epsilon else "未达标"
        print(f"已评估候选中最优为柱包 {best_index}，样本均方距离 {best_loss:.8g}，"
              f"相对目标 {args.epsilon:g} {outcome}")
    else:
        print("本轮未评估到候选流形")
    if stats:
        print(f"已展开 {stats['nodes']} 个节点，计算 {stats['pairs']} 个方向搭配，"
              f"连续覆盖检查 {stats['coverage']} 次，搜索状态 {stats['stop']}")
    return best


if __name__ == "__main__":
    main()
