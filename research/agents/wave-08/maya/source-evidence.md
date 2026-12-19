# Maya 固定提交：关键源码索引

同一 [Git 提交 `58ad9406b09306780e809c23f8ec70463f398b73`](https://github.com/mw00/project-maya/commit/58ad9406b09306780e809c23f8ec70463f398b73)，标签 [v1.2.16](https://github.com/mw00/project-maya/releases/tag/v1.2.16)。各条目链接到固定版本的源文件和行号。详见 [report.md](report.md)，其中区分了项目说明和社区报告。版权：Copyright (c) 2026 Peasant Smith and the Project Maya contributors；Copyright (c) 2026 Niko1221 and the Strata contributors。源码按 [根 MIT 原文](https://github.com/mw00/project-maya/blob/58ad9406b09306780e809c23f8ec70463f398b73/LICENSE)及[路径许可索引](https://github.com/mw00/project-maya/blob/58ad9406b09306780e809c23f8ec70463f398b73/LICENSES.md#L40-L61)引用。

## E1．固定提交的外部 GGUF 精度闸门

[`tools/ds4/drafter_from_gguf.py` L48–49](https://github.com/mw00/project-maya/blob/58ad9406b09306780e809c23f8ec70463f398b73/tools/ds4/drafter_from_gguf.py#L48-L49)

[`tools/ds4/drafter_from_gguf.py` L77–85](https://github.com/mw00/project-maya/blob/58ad9406b09306780e809c23f8ec70463f398b73/tools/ds4/drafter_from_gguf.py#L77-L85)

[`tools/ds4/drafter_from_gguf.py` L97–99](https://github.com/mw00/project-maya/blob/58ad9406b09306780e809c23f8ec70463f398b73/tools/ds4/drafter_from_gguf.py#L97-L99)

[`tools/ds4/pack_gguf.py` L633–642](https://github.com/mw00/project-maya/blob/58ad9406b09306780e809c23f8ec70463f398b73/tools/ds4/pack_gguf.py#L633-L642)

## E2．草稿开关与目标单步回退

[`src/ds4/ds4_main.cpp` L4212–4218](https://github.com/mw00/project-maya/blob/58ad9406b09306780e809c23f8ec70463f398b73/src/ds4/ds4_main.cpp#L4212-L4218)

[`src/ds4/ds4_main.cpp` L594–598](https://github.com/mw00/project-maya/blob/58ad9406b09306780e809c23f8ec70463f398b73/src/ds4/ds4_main.cpp#L594-L598)

## E3．窗口与概率核

[`src/ds4/ds4_model.cu` L19397–19409](https://github.com/mw00/project-maya/blob/58ad9406b09306780e809c23f8ec70463f398b73/src/ds4/ds4_model.cu#L19397-L19409)

[`src/kernels/cuda/sampler.cu` L478–491](https://github.com/mw00/project-maya/blob/58ad9406b09306780e809c23f8ec70463f398b73/src/kernels/cuda/sampler.cu#L478-L491)

[`src/ds4/ds4_model.cu` L19490–19498](https://github.com/mw00/project-maya/blob/58ad9406b09306780e809c23f8ec70463f398b73/src/ds4/ds4_model.cu#L19490-L19498)

[`src/ds4/ds4_model.cu` L19595–19603](https://github.com/mw00/project-maya/blob/58ad9406b09306780e809c23f8ec70463f398b73/src/ds4/ds4_model.cu#L19595-L19603)

## E4．固定 GPU 稠密开销与专家池

[`src/ds4/ds4_model.cu` L4712–4715](https://github.com/mw00/project-maya/blob/58ad9406b09306780e809c23f8ec70463f398b73/src/ds4/ds4_model.cu#L4712-L4715)

[`src/ds4/ds4_model.cu` L5335–5337](https://github.com/mw00/project-maya/blob/58ad9406b09306780e809c23f8ec70463f398b73/src/ds4/ds4_model.cu#L5335-L5337)

[`src/ds4/ds4_model.cu` L9616](https://github.com/mw00/project-maya/blob/58ad9406b09306780e809c23f8ec70463f398b73/src/ds4/ds4_model.cu#L9616)

## E5．Windows 物理可用 RAM 和提交余量

[`src/ds4/ds4_os.hpp` L825–829](https://github.com/mw00/project-maya/blob/58ad9406b09306780e809c23f8ec70463f398b73/src/ds4/ds4_os.hpp#L825-L829)

[`src/ds4/ds4_os.hpp` L843–848](https://github.com/mw00/project-maya/blob/58ad9406b09306780e809c23f8ec70463f398b73/src/ds4/ds4_os.hpp#L843-L848)
