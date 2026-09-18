# diagnose_skipped_files.py
import chromadb
from pathlib import Path
from chunker import INPUT_DIR, process_all_documents

input_dir = Path(INPUT_DIR)

# chunker 实际会处理的后缀
allowed_suffixes = {".md", ".markdown", ".txt", ".text"}

print("=" * 70)
print(f"扫描目录: {input_dir.absolute()}")
print("=" * 70)

# 1. 列出目录下所有文件（递归）
all_files = list(input_dir.rglob("*"))
all_file_paths = [p for p in all_files if p.is_file()]

print(f"\n📁 总文件数（含子目录）: {len(all_file_paths)}")

# 2. 分类
processed = []
skipped_suffix = []
skipped_other = []

for p in all_file_paths:
    if p.suffix.lower() in allowed_suffixes:
        processed.append(p)
    elif p.is_file():
        skipped_suffix.append(p)
    else:
        skipped_other.append(p)

print(f"✅ 会被 chunker 处理的: {len(processed)}")
print(f"❌ 因后缀名被跳过的: {len(skipped_suffix)}")
print(f"⚠️  其他（非文件）: {len(skipped_other)}")

# 3. 显示被跳过的文件
if skipped_suffix:
    print(f"\n{'=' * 70}")
    print("❌ 因后缀名不匹配被跳过的文件：")
    print("=" * 70)
    for p in skipped_suffix:
        rel = p.relative_to(input_dir)
        print(f"   {rel}  (后缀: '{p.suffix}')")

# 4. 显示会被处理的文件
if processed:
    print(f"\n{'=' * 70}")
    print("✅ 会被处理的文件：")
    print("=" * 70)
    for p in processed:
        print(f"   {p.relative_to(input_dir)}")

# 5. 实际运行 chunker 验证
print(f"\n{'=' * 70}")
print("实际运行 chunker 验证...")
docs = process_all_documents()
print(f"chunker 输出总 chunks 数: {len(docs)}")

# 按文件统计
from collections import Counter
file_counts = Counter(d.metadata["file_name"] for d in docs)
print(f"涉及文件数: {len(file_counts)}")
for fname, count in sorted(file_counts.items()):
    print(f"   {fname}: {count} chunks")




client = chromadb.PersistentClient(path="./chroma_db")

print("所有 collection 及数据量：")
for c in client.list_collections():
    print(f"  - '{c.name}': {c.count()} 条")