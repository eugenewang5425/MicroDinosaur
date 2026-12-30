# MicroDinosaur　MuJoCo 步态示例

[下载仿真包](https://github.com/eugenewang5425/MicroDinosaur/releases/download/simulation-1.0/MicroDinosaur-Simulation.zip)　·　[项目首页](../README.md)　·　[控制核心](../PROJECT_STATUS.md)

解压进入 `MicroDinosaur-Simulation`。用 Python 3.12 创建独立环境并激活，然后运行下列命令。

```sh
python -m pip install -r requirements.txt
python run.py 2.0
```

2.0 是长尾，2.1 是无尾，2.2 是短尾。没有图形环境时运行 `python run.py 2.1 --headless`。macOS 图形窗口使用 `mjpython run.py 2.0`。完整模型计算量较大，播放速度取决于 CPU。等待出现 `Done` 或关闭窗口退出。

## 运行流程

示例从零位引导到起步姿态，先撤去辅助，再前进 20 秒、停车 12 秒。每个控制周期为 20 ms，内部执行 64 个物理子步。每次运行固定一个起点。不同平台的数值积分会有差异。

- `models/MD2.*.xml` 包含整机、惯量、碰撞、接触和关节。保留同目录下的 `visual`，它是渲染用的轻量网格，打印请用机械包。
- `run.py` 负责起步、传感器反馈、S288 齿隙与弹性传动和窗口。直接打开 XML 只能检查模型，完整传动和策略需要运行脚本。
- `policy.py` 加载 `R45_R47.npz`，`gait.py` 叠加各机型的反馈和停车策略。`gaits.json` 包含名义传动参数、姿态与步态参数。

本包演示已有策略的闭环推理。策略按各自机构单独调节，仿真使用同步控制和已知航向。这里没有训练集、完整训练框架或实机接口。

## 从哪里开始改

| 目标 | 修改位置 |
| --- | --- |
| 修改机身结构 | 先用[机械包](../CURRENT_DESIGN.md)看装配，再同步对应 MJCF 的关节、碰撞、质量与惯量 |
| 检查脚底与地面接触 | `run.py` 中的 `Robot.reset` 和 `Robot.step` |
| 改变换向间隙和弹性 | `gaits.json` 的 `transmission`，依次是半齿隙、刚度、阻尼 |
| 改变前进与停车时长 | `gait.py` 中的 `seconds` 和 `stop` |

模型显示网格和物理碰撞体分离。直接改变外观不会改变质量或接触。每次先确认改动的机型与步态配置一致。切换到另一种构型时重新启动示例。

[上游模型说明](../source/microduck_rl/MODEL_LICENSE_NOTE.md)
