"""Build and independently exercise a self-contained release from a completed run."""

import argparse
from hashlib import sha256
import json
import os
from pathlib import Path
import subprocess
import sys
from tempfile import TemporaryDirectory
from zipfile import ZIP_DEFLATED, ZipFile


ROOT = Path(__file__).resolve().parents[1]


def release_readme(report):
    rows = []
    for g in report["targets"]:
        modes, comp = g["modes"], g["comparison"]
        rows.append(f"| {g['graph_id']} | {g['nodes']} | {modes['graph_csr']['bytes']:,} → "
                    f"{modes['graph_auto']['bytes']:,} | {modes[comp['best_independent_cache']]['bytes']:,} → "
                    f"{modes['snapshot']['bytes']:,} | {modes['full']['micro_f1']:.6f} → "
                    f"{modes['snapshot']['micro_f1']:.6f} | "
                    f"{modes['full']['map']:.6f} → {modes['snapshot']['map']:.6f} |")
    return """# PPI 图压缩部署包

在解压目录运行下列命令。已安装 NumPy 和 SciPy 的机器可离线编译和推理。使用 Python 3.10 或更新版本。

```powershell
python -m pip install -r requirements.txt
python verify.py
python -m graphcompress.serve targets/23/snapshot.npz --output logits.npy
python -m graphcompress.serve targets/23/graph.npz --output full_logits.npy
```

输出是按原始特征行排序的节点 × 121 个标签的 logits。采用阈值 0 判断标签，取 sigmoid 可得到模型分数。对于包内两张图，`targets/<图号>/node_ids.npy` 给出每行对应的 Stanford 节点 ID。

## 在自己的图上使用

```powershell
python -m graphcompress.deploy --graph my_graph.npz --model source-model.npz --policy policy.npz --output compiled
python -m graphcompress.serve compiled/snapshot.npz --output my_logits.npy
```

输入为不含标签的 NPZ。`features` 是有限二维数值矩阵，50 列的顺序和含义须与 PPI 源模型一致。`edges` 是 E×2 整数数组，端点为自 0 起算的特征行编号。每条无向边列一次，不含自环。可选 `weights` 为每条边的正权重。输出目录须为新路径，节点身份沿用输入行号。其他领域可使用该代码和与其特征、标签语义匹配的源模型及源策略。

`graph.npz` 可用于重训、编辑或更换模型。以下接口恢复无向稀疏邻接、原始属性和冻结权重。

```python
from graphcompress.exact_graph import load_exact_graph
a, x, model = load_exact_graph("targets/23/graph.npz")
```

`snapshot.npz` 适用于固定拓扑与特征的重复推理，加载一次即可重复调用 `load_bundle(...).predict_logits()`。更改图、特征或编码器须重新编译。调用 `predict_logits(weight2, bias2)` 可更换兼容的线性输出层，更换后须对新输出层重新检验误差。书面记录的误差上限和分类一致性适用于包内原输出层。只需要同一输出层的固定预测时，可以直接存储 logits，该工作负载没有在本实验测速。

## 整图留出评测

模型仅在 20 张源训练图上拟合。2 张源校准图只提供特征、邻接和投影候选的实际文件字节。两个目标图的包和哈希锁定之后才用其真实标签计算指标。所有方案的节点 ID 文件相同，表内为各推理包独立文件字节，含所需模型或输出层。每图含 ID 的总数、候选方法名、编译耗时、加载和推理耗时见 `summary.json`。

| 图 | 节点数 | 上三角 CSR → 无损图（B） | 最小已达标独立缓存 → 快照（B） | 全图 → 快照 micro-F1 | 全图 → 快照 mAP |
|---|---:|---:|---:|---:|---:|
""" + "\n".join(rows) + """

`protocol.json` 记录预设判据，`source_lock.json` 和 `target_lock.json` 记录各阶段哈希。`verify.py` 可在无数据集、无训练依赖时重算文件哈希、两图的最大 logit 误差和阈值判定变化。若要复训和重算标签指标，先安装 PyTorch，再提供原始 Stanford 归档并指定一个新目录。

```powershell
python -m pip install "torch>=2.1"
python -m experiments.inductive_release --archive ppi.zip --output reproduced
```

公开图、分割标志、特征和标签来自 [Stanford GraphSAGE](https://snap.stanford.edu/graphsage/ppi.zip)。组织图编号沿用 [GAT 的 PPI 预处理](https://github.com/PetarV-/GAT/blob/master/utils/process_ppi.py)。这两个目标图可检验同一 PPI 任务上的整图迁移。跨领域分类能力需独立证据。

加载器先去除公开归档中的原有自环，再构造简单无向输入图。模型传播时为每个节点统一加入单位自环。graph.npz 无损还原的是编译器输入的无自环邻接，需要原自环记录时应保留源归档。
"""


def add_quality(files, folder):
    protocol = json.loads((folder / "protocol.json").read_text(encoding="utf-8"))
    for name, expected in protocol["code_sha256"].items():
        data = (ROOT / name).read_bytes()
        if sha256(data).hexdigest() != expected:
            raise ValueError(f"quality implementation changed: {name}")
        files[name] = data
    for path in sorted(folder.rglob("*")):
        if path.is_file() and path.suffix in {".json", ".npz", ".npy"}:
            files["quality/" + path.relative_to(folder).as_posix()] = path.read_bytes()
    files["experiments/quality_artifacts.py"] = (ROOT / "experiments/quality_artifacts.py").read_bytes()
    recipe = json.loads(files["quality/recipe.json"])
    confirmation = json.loads(files["quality/confirmation.json"])
    report = json.loads(files["quality/summary.json"])
    mode = recipe["selected_mode"]
    original, selected = (report["mode_means"][key] for key in ("original", mode))
    note = (f"\n## 预测质量与边权消融\n\n采用 4 折整图交叉拟合，每折 15 张图训练、5 张图评价。"
            f"按 20 张图等权，原模型与源侧选定模式 {mode} 的 micro-F1 分别为 "
            f"{original['micro_f1']:.6f}、{selected['micro_f1']:.6f}，mAP 为 "
            f"{original['map']:.6f}、{selected['map']:.6f}。逐图、逐折及三种模式的消融见 "
            "`quality/summary.json`，升级准入结果见 `quality/confirmation.json`。\n")
    if confirmation["recommend_quality_upgrade"]:
        snapshots = [f"quality/targets/{i}/snapshot.npz" for i in (21, 22)]
        if any(name not in files for name in snapshots):
            raise ValueError("missing confirmed quality example")
        note += (f"\n在组织图 21、22 的标签确认通过后交付 {mode} 模型。"
                 "新旧模型的逐图快照、原始或有效图及对照缓存文件字节见 `quality/delivery_cost.json`。"
                 "新图编译得到的 graph.npz 可恢复该模型实际使用的有效边权，须保存新图原始输入以保留原边权。"
                 "编译和预测均可离线运行。\n\n```powershell\n"
                 "python -m graphcompress.serve quality/targets/21/snapshot.npz --output tissue21_logits.npy\n"
                 "python -m graphcompress.transfer_operator --source quality/recipe.json "
                 "--model quality/quality-model.npz --policy quality/quality-policy.npz "
                 "--graph my_graph.npz --output quality-compiled\n"
                 "python -m graphcompress.serve quality-compiled/snapshot.npz --output quality_logits.npy\n```\n")
        note += ("\n复跑质量实验时需先安装 PyTorch，并从当前解压目录生成其原模型对照。\n\n"
                 "```powershell\npython -m experiments.inductive_release --archive ppi.zip --output runs/ppi-release\n"
                 "python -m experiments.transfer_quality --archive ppi.zip --output quality-reproduction\n"
                 "python -m experiments.quality_artifacts --quality quality-reproduction --original runs/ppi-release --archive ppi.zip\n```\n")
    return note


def add_mixed(files, folder):
    for path in sorted(folder.rglob("*")):
        if path.is_file() and path.suffix in {".json", ".npz", ".npy"}:
            files["mixed/" + path.relative_to(folder).as_posix()] = path.read_bytes()
    for name in ("graphcompress/mixed_cache.py", "experiments/cache_repair_audit.py"):
        files[name] = (ROOT / name).read_bytes()
    files["mixed/audit.json"] = (folder.parent / "ppi-repair-audit.json").read_bytes()
    audit = json.loads(files["mixed/audit.json"])
    sizes = "；".join(f"图 {g['graph_id']} 全维缓存 {g['methods']['full_uint8']['npz_bytes']:,} B，"
                     f"投影 {g['methods']['projected']['npz_bytes']:,} B" for g in audit["targets"])
    return """
## 混合精度修复后的快照

后续诊断同时加强了独立 uint8 缓存和投影快照。先尝试用 float16 保存修复向量，重算实际输出，逐行保留仍超限的 float32 向量。""" + sizes + """，均通过原来的数值约束。这一修复发生在查看原实验后。各文件在 `mixed/targets`，逐图数值和两种缓存的实际误差见 `mixed/audit.json`。下列入口可为自己的已编译图再次压缩并检查输出层。

```powershell
python -m graphcompress.mixed_cache predict mixed/targets/23/snapshot.npz --output mixed_logits.npy
python -m graphcompress.mixed_cache compile --graph compiled/graph.npz --policy policy.npz --output mixed-compiled
python -m graphcompress.mixed_cache predict mixed-compiled/snapshot.npz --output my_mixed_logits.npy
```
"""


def contents(run, quality=None, mixed=None, codec_audit=None):
    report = json.loads((run / "summary.json").read_text(encoding="utf-8"))
    files = {name: (ROOT / name).read_bytes() for name in report["source_lock"]["code_sha256"]}
    for name in ("graphcompress/data.py", "graphcompress/__init__.py"):
        files[name] = (ROOT / name).read_bytes()
    files["verify.py"] = (ROOT / "experiments/verify_deployment.py").read_bytes()
    files["experiments/__init__.py"] = b""
    for name in ("source-model.npz", "policy.npz", "source_lock.json", "protocol.json", "summary.json", "target_lock.json"):
        files[name] = (run / name).read_bytes()
    for record in report["targets"]:
        folder = Path("targets", str(record["graph_id"]))
        for item in ("manifest.json", "graph.npz", "snapshot.npz", "node_ids.npy"):
            name = (folder / item).as_posix()
            files[name] = (run / name).read_bytes()
    readme = release_readme(report)
    if quality:
        readme += add_quality(files, quality)
        if json.loads(files["quality/confirmation.json"])["recommend_quality_upgrade"]:
            readme = readme.replace("# PPI 图压缩部署包\n", "# PPI 图压缩部署包\n\n"
                    "用于同语义新图分类的发布模型见“预测质量与边权消融”。安装依赖后可直接运行 "
                    "`python -m graphcompress.serve quality/targets/21/snapshot.npz --output logits.npy`。"
                    "以下原模型用于复核无损图与固定模型快照的存储比较。\n", 1)
    if mixed:
        readme += add_mixed(files, mixed)
    if codec_audit:
        files["experiments/codec_transfer.py"] = (ROOT / "experiments/codec_transfer.py").read_bytes()
        files["social-codec.json"] = codec_audit.read_bytes()
        readme += "\n在 10 张 SNAP Facebook 自我网络上验证原图无损编解码的跨领域结果见 `social-codec.json`。\n"
    files["README.md"] = readme.encode("utf-8")
    files["requirements.txt"] = b"numpy>=1.24\nscipy>=1.10\n"
    digests = {k: sha256(v).hexdigest() for k, v in sorted(files.items())}
    files["SHA256.json"] = (json.dumps(digests, indent=2) + "\n").encode("utf-8")
    return files


def smoke_test(unpacked):
    env = os.environ.copy()
    env.pop("PYTHONPATH", None)
    for variable in ("OPENBLAS_NUM_THREADS", "OMP_NUM_THREADS", "MKL_NUM_THREADS", "BLIS_NUM_THREADS",
                     "VECLIB_MAXIMUM_THREADS"):
        env[variable] = "1"

    def run(*args):
        subprocess.run([sys.executable, *args], cwd=unpacked, env=env, check=True)

    run("verify.py")
    run("-c", """import numpy as np
from scipy.sparse import triu
from graphcompress.exact_graph import load_exact_graph
a, x, _ = load_exact_graph('targets/23/graph.npz')
u = triu(a, k=1, format='coo')
np.savez('unlabeled.npz', features=x, edges=np.column_stack((u.row, u.col)), weights=u.data)""")
    run("-m", "graphcompress.deploy", "--graph", "unlabeled.npz", "--model", "source-model.npz",
        "--policy", "policy.npz", "--output", "recompiled")
    run("-m", "graphcompress.serve", "recompiled/snapshot.npz", "--output", "fresh.npy")
    run("-c", """import numpy as np
from graphcompress.exact_graph import load_exact_graph
from graphcompress.serve import load_bundle
old = load_exact_graph('targets/23/graph.npz')
new = load_exact_graph('recompiled/graph.npz')
assert old[0].dtype == new[0].dtype and (old[0] != new[0]).nnz == 0
assert old[1].dtype == new[1].dtype and np.array_equal(old[1], new[1])
assert old[2].to_bytes() == new[2].to_bytes()
assert np.array_equal(np.load('fresh.npy'), load_bundle('targets/23/snapshot.npz').predict_logits())
""")
    if (unpacked / "mixed").is_dir():
        run("-m", "graphcompress.mixed_cache", "compile", "--graph", "recompiled/graph.npz", "--policy",
            "policy.npz", "--output", "mixed-recompiled")
        run("-m", "graphcompress.mixed_cache", "predict", "mixed-recompiled/snapshot.npz", "--output", "mixed.npy")
        run("-m", "graphcompress.mixed_cache", "predict", "mixed/targets/23/snapshot.npz", "--output", "issued.npy")
        run("-c", "import numpy as n; assert n.array_equal(n.load('mixed.npy'), n.load('issued.npy'))")
    quality = unpacked / "quality" / "confirmation.json"
    if quality.is_file() and json.loads(quality.read_text(encoding="utf-8"))["recommend_quality_upgrade"]:
        run("-m", "graphcompress.transfer_operator", "--source", "quality/recipe.json",
            "--model", "quality/quality-model.npz", "--policy", "quality/quality-policy.npz",
            "--graph", "unlabeled.npz", "--output", "quality-recompiled")
        run("-m", "graphcompress.serve", "quality-recompiled/snapshot.npz", "--output", "quality.npy")
        run("-c", """import numpy as np
from graphcompress.serve import load_bundle
reference = load_bundle('quality-recompiled/graph.npz').predict_logits()
scores = np.load('quality.npy', allow_pickle=False)
assert np.array_equal(reference >= 0, scores >= 0) and np.max(abs(reference - scores)) <= .10
""")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--run", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--quality", type=Path, help="completed quality transfer run")
    parser.add_argument("--mixed", type=Path, help="verified mixed-precision release")
    parser.add_argument("--codec-audit", type=Path, help="cross-domain graph codec report")
    args = parser.parse_args()
    files = contents(args.run, args.quality, args.mixed, args.codec_audit)
    args.output.parent.mkdir(parents=True, exist_ok=True)
    # Publish only after the extracted product passes verification outside the repository.
    with TemporaryDirectory(dir=args.output.parent) as staged, TemporaryDirectory() as extracted:
        archive = Path(staged) / "release.zip"
        with ZipFile(archive, "w", compression=ZIP_DEFLATED, compresslevel=6) as bundle:
            for name, data in sorted(files.items()):
                bundle.writestr(name, data)
        with ZipFile(archive) as bundle:
            bundle.extractall(extracted)
        smoke_test(Path(extracted))
        archive.replace(args.output)
    print(f"Verified release {args.output} ({args.output.stat().st_size:,} bytes)")


if __name__ == "__main__":
    main()
