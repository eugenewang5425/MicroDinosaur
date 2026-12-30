<h1 align="center">MicroDinosaur</h1>

<p align="center">
  <strong>同一双腿，三种机身。尾巴会让双足机器人走得更快吗？</strong><br>
  <em>A small biped built to study how body shape and actuator response affect walking speed.</em>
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

MicroDinosaur 从 [Microduck](https://github.com/pollen-robotics/microduck) 出发，保留可动头颈和双腿，为 S288 舵机重新设计了躯干、电池仓和双关节尾巴。三种构型都能在 MuJoCo 中起步、前进和停下。长尾原型机已能在地面低速迈步。

## 速度上限与实机行走

**仿真研究**　我们在 MuJoCo 中模拟舵机齿隙、传动弹性和力矩限制，分别优化三种机身的步态，探索持续直行的速度上限。使用标称参数时，长尾比短尾步幅更大、速度更快。换用一组响应更快的传动参数后，短尾的步频更高，速度反超长尾。仅提高力矩上限时，排名没有反转。

**实机控制**　长尾原型机结合躯干 IMU 和关节反馈，通过两路总线控制 17 个关节。目前的重点是让机器人在减速时平稳地把重量移回双脚。公开的控制器预览可离线运行。

## 在电脑上试走

解压 [MuJoCo 示例包](https://github.com/eugenewang5425/MicroDinosaur/releases/download/simulation-1.0/MicroDinosaur-Simulation.zip)，在 `MicroDinosaur-Simulation` 目录中使用 Python 3.12 运行。示例自带步态权重，可在 CPU 上运行。

```sh
python -m pip install -r requirements.txt
python run.py 2.0
```

把 `2.0`（长尾）换成 `2.1`（无尾）或 `2.2`（短尾）即可切换机身。三种示例均使用标称传动参数。

[装配与打印](CURRENT_DESIGN.md)　·　[控制器接口](PROJECT_STATUS.md)　·　[硬件设计](hardware/head_hat/README.md)　·　[板载感知](software/perception/README.md)

## 来源与许可

感谢 [Microduck](https://github.com/pollen-robotics/microduck)、[Microduck RL](https://github.com/pollen-robotics/microduck_rl) 和 [BAM](https://github.com/Rhoban/bam)。模型、代码和第三方硬件的许可分别见 [NOTICE](NOTICE.md)。本项目使用 AI 辅助开发。
