
input_dir = Path(INPUT_DIR)

allowed_suffixes = {".md", ".markdown", ".txt", ".text"}

print("=" * 70)
print(f"scanning directory: {input_dir.absolute()}")
print("=" * 70)

# 1. Listing all files
all_files = list(input_dir.rglob("*"))
all_file_paths = [p for p in all_files if p.is_file()]

print(f"\nTotal files (including subdirectories）: {len(all_file_paths)}")

# 2. Classification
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

print(f"Processed by chunkers: {len(processed)}")
print(f"Skipped because of suffix: {len(skipped_suffix)}")
print(f"Others: {len(skipped_other)}")

# 3. Showing skipped files
if skipped_suffix:
    print(f"\n{'=' * 70}")
    print("Files skipped because of suffix:")
    print("=" * 70)
    for p in skipped_suffix:
        rel = p.relative_to(input_dir)
        print(f"{rel}(suffix: '{p.suffix}')")

# 4. Showing to-be processed files
if processed:
    print(f"\n{'=' * 70}")
    print("Files to be processed")
    print("=" * 70)
    for p in processed:
        print(f"{p.relative_to(input_dir)}")

# 5. Verifying by running chunker
print(f"\n{'=' * 70}")
print("Verifying that all files are processed by chunkers")
print("=" * 70)
docs = process_all_documents()
print(f"chunker outputs total chunks: {len(docs)}")

# Statistics by files
from collections import Counter
file_counts = Counter(d.metadata["file_name"] for d in docs)
print(f"Files: {len(file_counts)}")
for fname, count in sorted(file_counts.items()):
    print(f"{fname}: {count} chunks")

client = chromadb.PersistentClient(path="./chroma_db")

print("All collections：")
for c in client.list_collections():
    print(f"  - '{c.name}': {c.count()} collections")