<h1 align="center">MicroDinosaur</h1>

<p align="center">
  <strong>一款双足机器人，三种身体构型</strong><br>
  <em>A small biped with three body designs, built around S288 servos and MuJoCo.</em>
</p>

<p align="center">
  <a href="https://github.com/eugenewang5425/MicroDinosaur/releases/download/mechanics-2.x/MicroDinosaur-Mechanics.zip"><b>机械 ↓</b></a>　·　<a href="https://github.com/eugenewang5425/MicroDinosaur/releases/download/simulation-1.0/MicroDinosaur-Simulation.zip"><b>仿真 ↓</b></a>　·　<a href="https://github.com/eugenewang5425/MicroDinosaur/releases/download/control-1.1.0-preview.1/MicroDinosaur-Control.zip"><b>控制 ↓</b></a>　·　<a href="https://github.com/eugenewang5425/MicroDinosaur/releases">版本</a>
</p>

<picture>
  <source media="(prefers-reduced-motion: reduce)" srcset="results/pier-walk.png">
  <img src="results/pier-walk.webp" alt="三台红色 MicroDinosaur 沿海边木栈桥行走，从左到右为无尾、短尾和长尾" width="100%">
</picture>

*从左至右为 2.1 无尾、2.2 短尾、2.0 长尾。步态由 MuJoCo 计算，Blender Cycles 渲染。为便于循环，三个片段分别调整了播放速度和整体位移，不能据此比较步速。*

MicroDinosaur 从 [Pollen Robotics 的 Microduck](https://github.com/pollen-robotics/microduck) 出发，保留双足与可动头颈，重新设计了适配 S288 的躯干、竖置电池仓和双关节尾巴。把同一套头和腿装到三种身体上，就能试试尾巴如何影响迈步、换重和停车。

## 先让它走起来

下载 [MuJoCo 仿真包](https://github.com/eugenewang5425/MicroDinosaur/releases/download/simulation-1.0/MicroDinosaur-Simulation.zip)，解压后进入 `MicroDinosaur-Simulation`。推荐使用 Python 3.12 的独立环境。示例自带步态权重，在 CPU 上运行。

```sh
python -m pip install -r requirements.txt
python run.py 2.0
```

窗口中会看到长尾龙从初始姿态站起、向前走、减速停下。把最后的 `2.0` 换成 `2.1` 或 `2.2` 就能换一台。没有图形环境时加 `--headless`。 [仿真使用说明 →](results/README.md)

## 选一副身体

| 机型 | 结构 | 适合用来做什么 |
| --- | --- | --- |
| **2.0 长尾** | 17 台舵机，尾根可左右摆、上下抬 | 从现有原型机出发，研究头尾协调和重心转移 |
| **2.1 无尾** | 去掉尾部两轴，颈根靠近髋部，保留下巴舵机并固定闭嘴 | 和原鸭式布局对照，观察双腿如何独立维持平衡 |
| **2.2 短尾** | 保留 17 轴，缩短躯干与尾梁，整机比长尾短约 66.5 mm | 对比相近重心下，机身长度和质量分布对步态的影响 |

三款共用一批头部和腿部零件。机械包按机型分好 STL，附可编辑的 Blender 装配、躯干和尾部打印工程，以及长尾专用的 R9 零位架。[装配与打印指南 →](CURRENT_DESIGN.md)

## 从仿真到原型机

<picture>
  <source media="(prefers-reduced-motion: reduce)" srcset="results/pier-stop.png">
  <img src="results/pier-stop.webp" alt="左为长尾仿真停车，右为长尾实机试走后向后倾倒" width="100%">
</picture>

*左为 MuJoCo 闭环仿真的 Blender 回放，右为 17 轴长尾原型机试走。两段记录未做时间同步。*

**仿真**把舵机转子和关节输出分开，模拟换向时的齿隙、弹性和扭矩限制。每种机型都配有自己的步态和停车参数。

**实机**由 Radxa ZERO 3W、躯干 IMU 和两路舵机总线组成控制链。长尾原型机已经能低速迈步，撤掉前进指令时仍有后倒问题。公开的 [17 轴控制核心](https://github.com/eugenewang5425/MicroDinosaur/releases/download/control-1.1.0-preview.1/MicroDinosaur-Control.zip) 可离线检查动作切换和目标角约束，暂不提供整机上电运行包。

## 继续开发

| 我想做的事 | 入口 |
| --- | --- |
| 改躯干、选打印件、安装零位架 | [机械设计](CURRENT_DESIGN.md) |
| 换构型、修改步态或传动参数 | [MuJoCo 模型和仿真入口](results/README.md) |
| 理解站立、行走、下蹲和起身的切换 | [控制核心与反馈接口](PROJECT_STATUS.md) |
| 查看传感器、双总线和头板 | [IMU](hardware/imu/README.md) · [S288 接口](hardware/head_hat/software/README.md) · [KiCad](hardware/head_hat/README.md) |
| 运行板载深度感知 | [相机与 RKNN](software/perception/README.md) |
| 查找早期 OS-M02 的八盘工程 | [旧机械包](current/README.md) |

## 来源与许可

感谢 [Microduck](https://github.com/pollen-robotics/microduck)、[Microduck RL](https://github.com/pollen-robotics/microduck_rl) 和 [BAM](https://github.com/Rhoban/bam)。模型、代码和第三方硬件的许可分别见 [NOTICE](NOTICE.md)。本项目使用 AI 辅助开发。
