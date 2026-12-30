# MicroDinosaur

**仿真能停稳，真机为什么向后倒？**

MicroDinosaur 是从 Microduck 改造而来的小型双足机器人，使用 S288 舵机和 Radxa ZERO 3W。我们在 MuJoCo 里改变尾巴、躯干和传动参数，研究步速与稳定性。再用 17 轴原型机的试走录像和控制记录，检查仿真漏掉了什么。

[仿真研究](results/README.md) · [实机复盘](PROJECT_STATUS.md) · [机械与打印](CURRENT_DESIGN.md) · [复算](results/README.md#数据与复算)

<picture>
  <source media="(prefers-reduced-motion: reduce)" srcset="results/walk-stop.png">
  <img src="results/walk-stop.gif" alt="左侧长尾仿真减速并站稳，右侧长尾原型机在低速试走后向后倒" width="100%">
</picture>

*左为长尾仿真，右为 12 月 26 日长尾原型机第二次试走。两段独立录像按原速节选，末帧停留。控制条件不同，画面没有同步。*

## 仿真　尾巴如何改变步态？

使用同一套 S288 名义模型，单轴限扭 0.60 N·m。每次直行 20 秒，再用 12 秒检查能否停稳。每种构型都通过了本批 24 次走停测试。**长尾走得最快，无尾迈步最频繁。**

![0.60 N·m 名义档直行速度中位数。无尾 16.97、短尾 14.50、长尾 18.70 cm/s，均通过 24 次走停](results/bodies.png)

长尾和短尾每秒只差 0.1 步，但长尾同一只脚两次落地之间前进约 **62 mm**，短尾约 **47 mm**。

两者的驱动力矩峰值都触及 0.60 N·m。看负荷最高的一秒，长尾的力矩均方根为 **0.247 N·m**，短尾为 **0.201 N·m**。长尾连续触及限扭的最长时间约为短尾的三倍。

换到更快的假设驱动，短尾在 1.80 N·m 档走到 **22.51 cm/s**，却有一次没停稳。48 组里有 34 组通过本批全部走停，连同历史和补充检查都通过的有 29 组。

[看 48 组速度与停车结果 →](results/README.md)　[下载 1,152 次试验数据](results/trials.csv)

## 实机　撤令后的 0.9 秒

第二次试走时，原型机站住后向前迈步约 5 秒。指令归零 **0.24 秒**后，躯干只后倾约 **4°**，却已经以 **32.7°/秒** 向后转。此前它曾安静地站在约 6° 的后倾角上。单看角度，很容易错过这次失稳的开端。

![第二次实机试走的控制器读数。撤令后约 0.90 秒，俯仰角达到负 24.13 度，角速度达到负 85.02 度每秒](results/brake.png)

把实测收发时序带回仿真，长尾追加训练后的通过样本中位速度从 9.23 升到 9.48 cm/s，走停通过数却从 **47/96 降到 41/96**。下一轮先查反馈何时到达、脚踝在负载下实际转了多少，再验证连续站立、起步和停车。**原型机尚未通过稳定走停验收。**

[看两次后倒和 288 对时序回放 →](PROJECT_STATUS.md)　[下载撤令前后 66 帧读数](results/braking.csv)

## 硬件与软件

**公开机械包为 OS-M02。** 下载内容包括 11 月的整机设计、配套打印工程和硬件代码。上面的 2.x 研究构型目前只公开实验结果。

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

使用 Git LFS 和 Python 3.11 或更高版本。

```sh
git lfs install
git clone https://github.com/eugenewang5425/MicroDinosaur.git
cd MicroDinosaur
git lfs pull
python scripts/verify_current.py
python results/verify.py
```

CAD 和 RKNN 权重通过 Git LFS 保存。直接下载 ZIP 时，请确认大文件已完整下载。用 Blender 4.5 打开整机，用 Bambu Studio 打开原生 3MF，打印前核对机型、材料和工艺。两个脚本分别校验发布文件、复算实验统计，都只读取文件。

OS-M02 有 19 个舵机参照实例，当前只保留 6 条驱动，完整运动链和实物装配仍需验证。旧版 v07 的质量、驱动和仿真结果仅适用于该版本。

实验更新于 2026 年 12 月 30 日。默认分支保留当前公开交付文件和精选验证结果，历史版本可从 Git 提交记录查看。项目开发使用 AI 辅助，来源与许可见 [NOTICE](NOTICE.md)。
