<h1 align="center">MicroDinosaur</h1>

<p align="center">
  <strong>小型双足机器人机构设计、仿真强化学习与实机运动控制</strong><br>
  <em>Mechanical design, reinforcement learning and locomotion control for a small bipedal robot</em>
</p>

<picture>
  <source media="(prefers-reduced-motion: reduce)" srcset="results/pier-walk.png">
  <img src="results/pier-walk.webp" alt="三台红色 MicroDinosaur 沿海边木栈桥行走，从左到右为无尾、短尾和长尾" width="100%">
</picture>

<p align="center">
  <sub>从左到右为无尾、短尾、长尾。MuJoCo 步态经 Blender 渲染，播放节奏已调整。</sub>
</p>

<p align="center">
  <a href="https://github.com/eugenewang5425/MicroDinosaur/releases/tag/mechanics-2.x"><b>CAD 与打印件</b></a>　·　<a href="https://github.com/eugenewang5425/MicroDinosaur/releases/tag/simulation-1.0"><b>MuJoCo 示例</b></a>　·　<a href="https://github.com/eugenewang5425/MicroDinosaur/releases/tag/control-1.1.0-preview.1"><b>控制器预览</b></a>
</p>

MicroDinosaur 是基于 [Microduck](https://github.com/pollen-robotics/microduck) 二次开发的小型双足机器人。针对 S288 舵机重新设计了躯干、电池仓及尾部传动机构，目前已完成长尾、短尾和无尾三种构型的设计。

## 仿真研究

在 MuJoCo 中分别训练三种构型的步态，研究机身结构与执行器性能对持续行走速度上限的影响。每组对比中，三种构型采用相同的舵机参数。

采用标称参数时，长尾构型的步幅更大，行走速度高于短尾构型。仅提高力矩上限时，两者的速度排序没有变化。提高传动系统的响应速度后，短尾构型的步频更高，行走速度超过了长尾构型。

## 实机控制

根据 S288 舵机的实测数据标定动力学模型，考虑传动弹性、齿隙和力矩限制，开展步态训练与实机迁移。长尾原型机通过双总线控制 17 个关节，结合躯干姿态与关节反馈，已实现低速迈步。公开的控制器预览版仅供离线运行。

## 运行仿真示例

解压 [MuJoCo 示例包](https://github.com/eugenewang5425/MicroDinosaur/releases/download/simulation-1.0/MicroDinosaur-Simulation.zip)，在 `MicroDinosaur-Simulation` 目录中使用 Python 3.12 运行。示例自带步态权重，可在 CPU 上运行。

```sh
python -m pip install -r requirements.txt
python run.py 2.0
```

把 `2.0`（长尾）换成 `2.1`（无尾）或 `2.2`（短尾）即可切换机身。三种示例均使用标称传动参数。

[装配与打印](CURRENT_DESIGN.md)　·　[控制器接口](PROJECT_STATUS.md)　·　[硬件设计](hardware/head_hat/README.md)　·　[板载感知](software/perception/README.md)

## 来源与许可

感谢 [Microduck](https://github.com/pollen-robotics/microduck)、[Microduck RL](https://github.com/pollen-robotics/microduck_rl) 和 [BAM](https://github.com/Rhoban/bam)。模型、代码和第三方硬件的许可分别见 [NOTICE](NOTICE.md)。本项目使用 AI 辅助开发。
