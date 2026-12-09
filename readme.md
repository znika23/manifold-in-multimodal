# 多模态隐状态的流形拟合

## 先跑一个例子

在 `main.py` 所在目录，用 Python 3.10 运行下面两条命令。程序会生成一组圆环样本，拟合后打印样本到流形的均方距离。

```bash
python -m pip install numpy "scipy>=1.13" "clarabel>=0.9,<1" z3-solver
python main.py
```

## 拟合自己的数据

用 NumPy 的 `np.save("states.npy", states)` 保存样本。最简单的形状是 `(样本数, 坐标数)`，也可以传入 `(批次, token 数, 坐标数)`。每个样本的欧氏范数应小于 1。

```bash
python main.py --input states.npy --d 1 --tau-bar 0.036 --tau 0.06
```

`--d` 是要拟合的维数，曲线填 `1`，曲面填 `2`。`--tau-bar` 是局部柱的半径，`--tau` 是流形的 reach 下界，即在该距离内最近点唯一。上面的两个数值用于圆环示例，换数据时请按实际尺度设置。
