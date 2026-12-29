# MicroDinosaur

MicroDinosaur 是一台基于 Microduck 改型的小型双足机器人，使用 S288 舵机和 Radxa ZERO 3W。改变躯干和尾巴的设计，会让它走得更快吗？前进指令归零时，它能站稳吗？

[三种构型的走停对照](results/README.md) · [仿真数据 CSV](results/gait.csv) · [项目状态](PROJECT_STATUS.md) · [机械与打印](CURRENT_DESIGN.md)

![MuJoCo 中并排直行的无尾、短尾和长尾机器人，以及各自的左右脚承重曲线](results/walk.png)

*慢响应档仿真，单轴限扭 0.36 N·m。画面取自第 6.58 秒。上方是各自这一次前进 20 秒的均速，下方是最近 1.6 秒的双脚承重。*

## 2026 年 12 月 29 日进展

- **构型仿真**　在 S288 名义模型下，长尾、无尾和短尾的直行速度中位数分别为 **17.22、17.01 和 13.00 cm/s**。三套参数在各自的 24 种测试条件下都能完成直行和停车。换用假设的增强舵机后，短尾在 1.80 N·m 档达到 22.75 cm/s。
- **长尾实机**　第二次试走低速前进约 5 秒，指令归零时向后倒。当前重点是复现实机反馈延迟和撤令时的姿态变化，验证能否连续站稳、起步、停车。

## 硬件与软件

这里提供 **OS-M02** 机械文件。上面的三种 2.x 研究构型只发布对照结果，下载的 CAD 和打印工程仍配套 11 月的 OS-M02。

| 内容 | 入口 | 发布时的检查结果 |
| --- | --- | --- |
| 整机 CAD | [MicroDinosaur_Current.blend](current/MicroDinosaur_Current.blend) | 11 月 2 日版，150 个对象、124 个网格、6 条保留驱动 |
| 打印工程 | [MicroDinosaur_Print.3mf](current/MicroDinosaur_Print.3mf) | 8 盘 30 件 |
| 整机零位校准架 | [三件夹具、两盘工程与示意图](current/calibration_fixture/README.md) | 11 月 8 日版，两盘切片通过，实物配合与承载待验 |
| 头部集成板 | [KiCad 工程与说明](hardware/head_hat/README.md) | 65 × 30 mm 六层，DRC 无错误、警告或未连接项，待实板验证 |
| S288 主机接口 | [双总线适配代码](hardware/head_hat/software/README.md) | 帧编码、CRC、端口绑定与 EEPROM 工具，待实板联调 |
| IMU | [接线、读取程序与数据](hardware/imu/README.md) | F411 与 ZERO 3W 基础读取通过，保留异常跳点记录 |
| 板载感知 | [源码、模型与复测说明](software/perception/README.md) | 相机与 NPU 已完成功能复测，持续运行性能待验 |

## 获取与检查

```sh
git lfs install
git clone https://github.com/eugenewang5425/MicroDinosaur.git
cd MicroDinosaur
git lfs pull
python scripts/verify_current.py
```

CAD 和 RKNN 权重通过 Git LFS 保存。直接下载 ZIP 时，请确认大文件已完整下载。用 Blender 4.5 打开整机，用 Bambu Studio 打开原生 3MF，打印前核对机型、材料和工艺。检查脚本只读取文件。

OS-M02 有 19 个舵机参照实例，当前只保留 6 条驱动，完整运动链和实物装配仍需验证。旧版 v07 的质量、驱动和仿真结果仅适用于该版本。

默认分支保留当前公开交付文件和精选验证结果，历史版本可从 Git 提交记录查看。项目开发使用 AI 辅助，来源与许可见 [NOTICE](NOTICE.md)。
