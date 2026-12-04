# 可选的昇腾 NPU 后端

[English](README.md) | 中文

toy 装配配置提供可选的昇腾渲染器和 SAM 3 分割服务。库存场景使用单张昇腾卡输出带纹理的 RGB、米制深度和几何体 ID。仿真进程与加速卡工作进程可以使用独立的 Python 环境。

## 组成

- `renderer/kernels.py`：盒子/圆柱求交、分块候选剔除、RGB 着色、深度、物体编号、立方体纹理采样。
- `renderer/dynamic_renderer.py`：MuJoCo 适配与工作进程管理。
- `renderer/render_worker.py`：在独立 Python 进程里执行 NPU 张量计算。
- `perception/sam3_api_srv.py`：可配置的 SAM 3 文本提示分割服务，支持 CUDA 或 NPU。
- `perception/graph_accel.py`、`decoder_meta.py`：可选的 NPU 图回放和主机侧元数据缓存，用开关显式启用。

物理和场景元数据仍在 CPU 上；像素求交、阴影、光照和纹理采样在 NPU 上执行。

## 依赖和安装

验证环境：910B3 64 GiB、CANN 8.5.2、Python 3.11、torch/torch_npu 2.10.0，
模拟端 MuJoCo 3.17.0。分割端还需 SAM 3 和本地 `sam3.pt`。
先按机器实际环境准备 CANN、动态库、匹配的 PyTorch/NPU 依赖；本包不会自动升级这些。
SAM 需要四处兼容改动：固定官方版本与补丁见 `dependencies/README.md` 和[版本清单](dependencies/sam3-pin.json)，
补丁的前后文件哈希也已记录。不要直接用任意未修改的 SAM 安装代替。

在需要导入本包的 Python 环境中执行（依赖已准备好时）：

```sh
python -m pip install --no-deps -e /path/to/this/directory
```

模拟进程与 NPU 工作进程可以使用不同 Python 环境，两边均需安装本包或配置 `PYTHONPATH`。
模拟端需要原 Steward 和 MuJoCo；工作进程需要 NumPy、torch、torch_npu。

## 启用渲染

```sh
export STEWARD_ASSEMBLY_PROFILE=toy
export NPU_DEVICE=0
export STEWARD_NPU_PYTHON=/path/to/npu/environment/bin/python
python -m steward_npu --help
```

把 `--help` 换成原来传给 `python -m steward.cli` 的参数即可。入口默认开启已测量的
A800 深度采样对齐（`STEWARD_NPU_MATCH_A800_DEPTH=1`）；仅支持 0/4 采样模式。
显卡编号是物理卡号，工作进程内部映射为逻辑 0 号。
可调参数：`STEWARD_NPU_RENDER_TILE=512`、`STEWARD_NPU_RENDER_THREADS=4`、
`STEWARD_NPU_RENDER_MEMORY_FRACTION=0.25`。显存比例是分配器上限，不是实测占用，
也不代表预留了整张卡。每个实验进程启动一个渲染工作进程，同进程相机共用。

## 启动分割服务

```sh
export ASCEND_RT_VISIBLE_DEVICES=0
python -m steward_npu.perception.sam3_api_srv \
  --device-type npu --devices 0 --ckpt /path/to/sam3.pt \
  --host 127.0.0.1 --port 18230 --memory-fraction 0.45 \
  --npu-text-cache 16 --npu-empty-box-fastpath --npu-empty-geometry \
  --npu-shared-geometry --npu-batched-postprocess --npu-graphs
```

`--devices` 为可见设备中的逻辑编号；兼容旧参数名 `--gpus`。不加优化开关则走普通
推理路径。CUDA 模式用 `--device-type cuda`，不能带 NPU 专用开关。接口是 `/api/health` 与 `/api/segment`；具体请求格式、
缓存限制、日志参数见英文 README。服务没有鉴权，按原部署方式放在可信网络中。

## 速度与成绩

同场景、单路渲染耗时，包含场景更新及 RGB/深度/编号回传，单位秒/帧：

| 画面 | A800 SXM4 80GB | Kunpeng 920 CPU | 910B3 NPU |
| --- | ---: | ---: | ---: |
| 头部 2560×1920 | 0.2561 | 1.3095 | 0.6702 |
| 广角 480×360 | 0.00535 | 0.1410 | 0.1859 |
| 手部 848×480 | 0.01158 | 0.1600 | 0.2122 |

CPU 用 OSMesa/llvmpipe、8 线程；机器为四路 Kunpeng 920，共 192 核。
GPU 主机为双路 Xeon Platinum 8358P，共 64 核。
NPU 在头部大图上比 CPU 快，小图更慢；三种画面均比 A800 慢。

另一次一/二路并发测试中，NPU 单路延迟分别为头部 0.723/0.949 秒、广角
0.198/0.239 秒、手部 0.237/0.265 秒，总吞吐提高约 1.52/1.58/1.75 倍。
对应 CPU 延迟为 1.328/1.301、0.171/0.155、0.191/0.168 秒。
没有同条件 GPU 双路结果。原始汇总 CSV 在 `validation/`。

**装配策略不变的首批 8 局，四卡、每卡两路、每局最多 180 分钟：20 毫米判据 1 局成功，
6 毫米判据 0 局成功。** 成功局约 81.7 分钟首次达到四颗，131.1 分钟结束，
最大横向误差 16.55 毫米。32 局的批次正在进行。

toy 装配渲染器支持不透明盒子/圆柱、透视相机、方向光与 RGB 立方体纹理。
不支持通用网格、透明材质、完整 OpenGL 阴影/抗锯齿等效果。NPU 与 GPU/CPU 的图像
不是逐像素一致，边缘可能有很大的深度误差。

## 验证

```sh
PYTHONPATH=src python -m unittest discover -s tests -v
```

检查范围和在 NPU 机器上的回归结果见 `validation/README.md`。

## 库存场景光栅化

库存场景使用三角形光栅化渲染不透明网格、盒子和圆柱。工作进程需要 `inventory` 可选依赖（Numba）、PyTorch 和 torch_npu。CPU 负责三角形投影和分块，NPU 负责采样点覆盖、深度、光照及多级纹理过滤。仿真进程从同一帧读取 RGB、沿光轴的米制深度和 MuJoCo 分割。RGB 支持 0、1、4 三种采样配置，深度和几何体 ID 取像素中心。库存场景支持不投射阴影的方向光。

在 `steward/npu` 下运行以下命令，两个 Python 环境都需能导入 Steward 仿真侧所用模块和此扩展的相应组件。分开环境时，通过 `STEWARD_NPU_PYTHON` 指定工作进程解释器。

```sh
NPU_DEVICE=0 python -m steward_npu world --scenario inventory
MUJOCO_GL=osmesa STEWARD_ASSEMBLY_PROFILE=off OPENBLAS_NUM_THREADS=1 LP_NUM_THREADS=8 NPU_DEVICE=0 \
  python tests/benchmark_inventory_raster.py --output /tmp/inventory-raster --pairs 20
```

## Inventory 的 T2 贴图渲染

选择 `npu_tex` 后，Ascend C 算子输出贴图 RGB、以米为单位的深度和 MuJoCo 对象 ID。Inventory 会在提供相机服务之前导出并上传网格、材质和贴图。每次相机更新只向常驻工作进程发送物体位姿与相机视锥。RGB 使用每像素一个样本和固定方向的明暗系数。原有 inventory 后端可以提供场景光照和四采样 RGB。

从仓库根目录运行以下命令。将 `ASCEND_TOOLKIT_HOME` 指向 CANN 安装目录，将 `STEWARD_NPU_PYTHON` 指向安装了 PyTorch 和 torch_npu 的工作进程解释器。算子只需编译一次，启动前加载 CANN 和自定义算子环境。可编辑安装或源码工作树提供 AscendSim 文件，使用 wheel 时请通过 `STEWARD_ASCENDSIM_DIR` 指定这些文件的位置。

```sh
t2=steward/npu/ascendsim/common/npu_ascriptor_t2
ASCENDSIM_NPU_PYTHON="$STEWARD_NPU_PYTHON" bash "$t2/compile.sh"
source "$ASCEND_TOOLKIT_HOME/set_env.sh"
source "$t2/build/custom_op/vendors/customize/bin/set_env.bash"
NPU_DEVICE=0 STEWARD_RENDER_BACKEND=npu_tex python -m steward_npu world --scenario inventory
```

配置好上述环境后，运行 `python steward/npu/tests/benchmark_raster_fps.py npu_tex /tmp/inventory-tex.json --offsamples 0` 可测量同一卡上的两路相机和控制台出图速度。分块光栅后端使用 `npu` 并指定 `--offsamples 0` 或 `4`。每项预热 2 帧、计时 20 帧。双相机指标包含两路 RGB、深度和 ID。
