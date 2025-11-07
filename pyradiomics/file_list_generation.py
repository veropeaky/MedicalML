import os
import pandas as pd
from collections import defaultdict

# ====== 配置区 ======
data_path = r"D:\Download\Download4Edge\TBI\TBI\niiCT"
label_path = r"D:\Download\Download4Edge\TBI\TBI\label"
out_csv   = r"./pyradiomics/ICH/TBI.csv"
unmatched_img_csv  = r"./pyradiomics/ICH/unmatched_images.csv"
unmatched_mask_csv = r"./pyradiomics/ICH/unmatched_masks.csv"
os.makedirs(os.path.dirname(out_csv), exist_ok=True)

# ====== 工具函数 ======
def extract_id(filename: str) -> str:
    """
    从文件名中提取 ID，兼容 .nii.gz / .nii / 其他扩展。
    例如：
      2400070554.nii.gz -> 2400070554
      2400070554.nii    -> 2400070554
      foo.bar.nii.gz    -> foo.bar（不建议但也能工作）
    """
    lower = filename.lower()
    if lower.endswith(".nii.gz"):
        return filename[:-7]  # 去掉 .nii.gz
    if lower.endswith(".nii"):
        return filename[:-4]  # 去掉 .nii
    # 兜底：去掉最后一个扩展
    return os.path.splitext(filename)[0]

def list_files(folder: str):
    return [f for f in os.listdir(folder) if os.path.isfile(os.path.join(folder, f))]

# ====== 建立 ID -> 路径 映射（处理可能的重名）======
img_map = defaultdict(list)
for name in list_files(data_path):
    _id = extract_id(name)
    img_map[_id].append(os.path.join(data_path, name))

mask_map = defaultdict(list)
for name in list_files(label_path):
    _id = extract_id(name)
    mask_map[_id].append(os.path.join(label_path, name))

# ====== 只取两边都存在的 ID，若同一 ID 多文件，按规则选一个 ======
def pick_one(paths):
    """
    若同一ID出现多个文件，优先选择 .nii.gz；若无，则选择按名称排序后的第一个
    """
    if not paths:
        return None
    # 优先 .nii.gz
    gz = [p for p in paths if p.lower().endswith(".nii.gz")]
    if gz:
        return sorted(gz)[0]
    return sorted(paths)[0]

common_ids = sorted(set(img_map.keys()) & set(mask_map.keys()))
rows = []
dup_notes = []

for _id in common_ids:
    img_paths = img_map[_id]
    mask_paths = mask_map[_id]
    img_pick = pick_one(img_paths)
    mask_pick = pick_one(mask_paths)
    rows.append({"id": _id, "image_path": img_pick, "mask_path": mask_pick})
    if len(img_paths) > 1 or len(mask_paths) > 1:
        dup_notes.append(
            f"[ID={_id}] images={len(img_paths)} masks={len(mask_paths)} -> picked image='{os.path.basename(img_pick)}', mask='{os.path.basename(mask_pick)}'"
        )

# ====== 统计未匹配项并导出 ======
only_img_ids  = sorted(set(img_map.keys())  - set(mask_map.keys()))
only_mask_ids = sorted(set(mask_map.keys()) - set(img_map.keys()))

if only_img_ids:
    pd.DataFrame(
        [{"id": i, "image_path": p} for i in only_img_ids for p in img_map[i]]
    ).to_csv(unmatched_img_csv, index=False, encoding="utf-8-sig")

if only_mask_ids:
    pd.DataFrame(
        [{"id": i, "mask_path": p} for i in only_mask_ids for p in mask_map[i]]
    ).to_csv(unmatched_mask_csv, index=False, encoding="utf-8-sig")

# ====== 导出匹配结果 ======
df = pd.DataFrame(rows, columns=["id", "image_path", "mask_path"])
df.to_csv(out_csv, index=False, encoding="utf-8-sig")

print(f"✅ 配对完成：共 {len(df)} 对，已保存到：{out_csv}")
print(f"📁 图像目录：{data_path}（共 {sum(len(v) for v in img_map.values())} 文件，对应 {len(img_map)} 个ID）")
print(f"📁 标签目录：{label_path}（共 {sum(len(v) for v in mask_map.values())} 文件，对应 {len(mask_map)} 个ID）")
print(f"➕ 仅图像未配对的 ID 数：{len(only_img_ids)}；清单：{unmatched_img_csv if only_img_ids else '（无）'}")
print(f"➖ 仅标签未配对的 ID 数：{len(only_mask_ids)}；清单：{unmatched_mask_csv if only_mask_ids else '（无）'}")
if dup_notes:
    print("⚠️ 发现同一 ID 多文件的情况（已按规则选择，详情如下）：")
    for n in dup_notes[:20]:
        print("   - " + n)
    if len(dup_notes) > 20:
        print(f"   ... 以及另外 {len(dup_notes)-20} 条")
