# MicroDinosaur　长尾控制核心

[下载控制核心](https://github.com/eugenewang5425/MicroDinosaur/releases/download/control-1.1.0-preview.1/MicroDinosaur-Control.zip)　·　[项目首页](README.md)　·　[仿真示例](results/README.md)

本包对应 2.0 长尾原型机和 Demo 1 的 17 轴策略。适合检查反馈输入、动作切换和输出约束。只使用 NumPy，示例完全离线。

```sh
python -m pip install -r requirements.txt
python demo.py low
python demo.py squat
```

示例以 20 ms 为一个控制周期，用合成的关节反馈和直立姿态依次经过启动、站立、指定动作、回到站立。支持 `low`、`mid`、`high`、`squat` 和 `fold`。程序检查 17 维输出、行程和总线轴序往返。它不模拟接触、重力和跌倒。

## 接口

每次会话新建 `Motion(Policy())`。`step` 接收动作请求、模型坐标系下的电机角和上次实际采用的目标角、机体坐标系中的世界向上单位向量、角速度、相对航向，以及观测年龄。角度用弧度，角速度用弧度每秒，年龄用控制周期数。返回 17 个模型关节目标角。可用 `view()` 查看状态。

- `motion17.py` 管理状态切换和目标约束。
- `phases17.py` 与 `motions.npz` 提供动作阶段、下蹲和起身逻辑。
- `policy.py` 与 `R45_R47.npz` 提供策略、姿态反馈和双总线相对角映射。`to_bus` 输出 A0–A11、B0–B4 的相对角。
- `demo.py` 给出最小调用示例。

本包没有设备发现、硬件发送、个体零偏、实机监护或紧急停机服务。原型机尚未通过连续走停验收。请勿将离线输出直接送入舵机。

## 接到原型机之前

长尾原型机以 50 Hz 运行控制循环。躯干 IMU 给出机身姿态和角速度，控制器结合关节反馈计算每个目标角，主机再按两条总线的次序发送。实机还要处理样本重复、写入时差、零位和保护停机。当前优先核对撤令时的承重转移与关节跟随。

| 模块 | 仓库内容 |
| --- | --- |
| [IMU](hardware/imu/README.md) | 传感器读取与台架程序 |
| [S288](hardware/head_hat/software/README.md) | 主机协议与双总线适配 |
| [头部 HAT](hardware/head_hat/README.md) | KiCad 审阅版，实板联调待验证 |
| [感知](software/perception/README.md) | 相机、深度估计和板载推理示例 |

这些模块各有自己的硬件版本和使用说明。部署前需要按实际接线、供电和安装方向重新核对。
