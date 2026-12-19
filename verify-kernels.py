#!/usr/bin/env python3
"""从已核验的 UD-IQ1_S 五片模型中提取真实矩阵，复跑原生内核和 CUDA 分组数值测试。"""
import argparse
import fcntl
from hashlib import sha256
import json
import os
from pathlib import Path
import subprocess
from tempfile import NamedTemporaryFile, TemporaryDirectory

# 只取每个矩阵的第 0 号专家，与最初实机数值测试使用的字节相同。
CASES={
    "blk.19.ffn_down_exps.weight":(2304,"322d74630620d0e5eee2d4874f9123f9623b31f41c70b5bff0878856eb4644d5"),
    "blk.19.ffn_up_exps.weight":(5120,"18a99098f9068120426fad2ff5613382f02f01d2c41066397a9e80af60e018f4"),
    "blk.20.ffn_up_exps.weight":(5120,"718c6865c303d4ca427e29532b2a43745200569c82ca7fe1f00f745cf0d06c4c"),
}


def weights(facts,root):
    files=[root/f"DeepSeek-V4.1-Flash-1214-UD-IQ1_S-{i:05d}-of-00005.gguf" for i in range(1,6)]
    if facts["architecture"]!="deepseek41" or [Path(p).resolve() for p in facts["files"]]!=files:
        raise ValueError("需要指定版本的五片模型")
    for name,(width,expected) in CASES.items():
        matrix,=[t for t in facts["tensors"] if t["name"]==name]
        shape=[width,2304 if width==5120 else 5120,384]
        if matrix["shape"]!=shape or matrix["type"]!="iq1_s" or matrix["bytes"]!=384*2304000:
            raise ValueError(f"矩阵规格有异 {name}")
        with files[matrix["file"]].open("rb") as f:
            f.seek(matrix["offset"])
            data=f.read(matrix["bytes"]//384)
        if sha256(data).hexdigest()!=expected:
            raise ValueError(f"第 0 号专家摘要不符 {name}")
        yield name,width,data


def main():
    ap=argparse.ArgumentParser(description=__doc__)
    lab=Path(os.getenv("DS1214_LAB",str(Path.home()/"ds1214-v28"))).expanduser().resolve(strict=True)
    ap.add_argument("--tree",type=Path,default=lab/os.getenv("DS1214_BUILD_NAME","ds1214"))
    ap.add_argument("--model-dir",type=Path,default=Path(os.getenv("DS1214_MODEL_DIR",str(Path.home()/"models/ds1214/UD-IQ1_S"))))
    ap.add_argument("--cpu-only",action="store_true",help="略过 CUDA 分组测试")
    ap.add_argument("--fixture-dir",type=Path,help="只指定 CUDA 数值测试合成数据的临时目录，Linux 下可用 /dev/shm")
    args=ap.parse_args()
    root=args.model_dir.expanduser().resolve(strict=True)
    binaries=args.tree.expanduser().resolve(strict=True)/"build-linux-cuda"/"bin"
    env={k:v for k,v in os.environ.items() if not k.startswith(("INFERSSD_","LLAMA_SPEC_"))}
    env["LD_LIBRARY_PATH"]=os.pathsep.join([str(lab/"cuda-12.9.1/lib"),"/usr/lib/wsl/lib"])
    with (lab/"d02-cuda-factorial.lock").open("a") as lock:
        try:
            fcntl.flock(lock,fcntl.LOCK_EX|fcntl.LOCK_NB)
        except BlockingIOError:
            raise SystemExit("同目录下的实验或服务正在运行")
        if subprocess.run(["pgrep","-x","inferssd-server"],stdout=subprocess.DEVNULL).returncode==0:
            raise SystemExit("已有推理服务占用设备")
        first=root/"DeepSeek-V4.1-Flash-1214-UD-IQ1_S-00001-of-00005.gguf"
        facts=json.loads(subprocess.check_output([binaries/"inferssd-server","--ssd-model-facts",first],env=env))
        for name,width,data in weights(facts,root):
            print("IQ1_S",name,sha256(data).hexdigest(),flush=True)
            with NamedTemporaryFile(dir=lab,prefix="ds1214-iq1s-") as sample:
                sample.write(data)
                sample.flush()
                subprocess.run([binaries/"test-ssd-iq1s-gemm",sample.name,str(width)],env=env,check=True)
        if not args.cpu_only:
            # 预热产生的直读观测会进入分组调度器。可单独控制合成权重所在的文件系统。
            folder=args.fixture_dir.expanduser().resolve(strict=True) if args.fixture_dir else None
            with TemporaryDirectory(prefix="ds1214-vram-",dir=folder) as fixtures:
                for limit in ("0","7"):
                    print("CUDA",limit,"fixtures",Path(fixtures).parent,flush=True)
                    subprocess.run([binaries/"test-ssd-vram-group"],
                                   env=dict(env,TMPDIR=fixtures,INFERSSD_EXPERT_UBATCH=limit),check=True)
    print("内核验证通过")


if __name__=="__main__":
    main()
