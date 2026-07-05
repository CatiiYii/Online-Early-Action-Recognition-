from pathlib import Path
import re

root = Path("/home/user/Desktop/Test/Original_PKUMMD/PKUMMD")


data_dir = root / "Data"
label_dir = root / "Label"
length_dir = root / "Length"

cross_subject_path = root / "Split" / "cross-subject.txt"
cross_view_path = root / "Split" / "cross-view.txt"


def human_size_binary(num_bytes):
    size = float(num_bytes)
    for unit in ["B", "KiB", "MiB", "GiB", "TiB"]:
        if size < 1024:
            return f"{size:.2f} {unit}"
        size /= 1024
    return f"{size:.2f} PiB"


def human_size_decimal(num_bytes):
    size = float(num_bytes)
    for unit in ["B", "KB", "MB", "GB", "TB"]:
        if size < 1000:
            return f"{size:.2f} {unit}"
        size /= 1000
    return f"{size:.2f} PB"


def human_size(num_bytes):
    return f"{human_size_binary(num_bytes)} / {human_size_decimal(num_bytes)}"


def dir_size(folder):
    total = 0
    count = 0

    for p in folder.rglob("*"):
        if p.is_file():
            total += p.stat().st_size
            count += 1

    return total, count


def read_split(path):
    text = path.read_text()

    train_match = re.search(
        r"Training videos:\s*(.*?)\s*(?:Validation|Validataion) videos:",
        text,
        flags=re.S | re.I
    )

    val_match = re.search(
        r"(?:Validation|Validataion) videos:\s*(.*)",
        text,
        flags=re.S | re.I
    )

    if train_match is None or val_match is None:
        raise ValueError(f"Cannot parse split file: {path}")

    pattern = r"\d{4}-[LMR]"

    train_ids = re.findall(pattern, train_match.group(1))
    val_ids = re.findall(pattern, val_match.group(1))

    return train_ids, val_ids


def split_size(video_ids):
    total = 0

    data_found = 0
    label_found = 0
    length_found = 0

    data_size = 0
    label_size = 0
    length_size = 0

    missing_files = []

    for vid in video_ids:
        files = {
            "data": data_dir / f"{vid}.txt",
            "label": label_dir / f"{vid}.pkl",
            "length": length_dir / f"{vid}.pkl",
        }

        for file_type, f in files.items():
            if f.exists():
                size = f.stat().st_size
                total += size

                if file_type == "data":
                    data_found += 1
                    data_size += size
                elif file_type == "label":
                    label_found += 1
                    label_size += size
                elif file_type == "length":
                    length_found += 1
                    length_size += size
            else:
                missing_files.append(str(f))

    found_files = data_found + label_found + length_found

    return {
        "total_size": total,
        "found_files": found_files,
        "data_found": data_found,
        "label_found": label_found,
        "length_found": length_found,
        "data_size": data_size,
        "label_size": label_size,
        "length_size": length_size,
        "missing_files": missing_files,
    }


def count_sequences(video_ids):
    return len(set(vid.split("-")[0] for vid in video_ids))


def print_split_report(split_name, split_path, dataset_total_size, dataset_total_count):
    train_ids, val_ids = read_split(split_path)

    train_info = split_size(train_ids)
    val_info = split_size(val_ids)

    train_sequences = count_sequences(train_ids)
    val_sequences = count_sequences(val_ids)

    all_split_ids = train_ids + val_ids
    all_split_sequences = count_sequences(all_split_ids)

    split_total_size = train_info["total_size"] + val_info["total_size"]
    split_total_files = train_info["found_files"] + val_info["found_files"]

    print(f"\n\n==================== {split_name} ====================")

    print("\n===== TRAIN =====")
    print(f"Train sequences      : {train_sequences}")
    print(f"Train samples/views  : {len(train_ids)}")
    print(f"Train data files     : {train_info['data_found']} | {human_size(train_info['data_size'])}")
    print(f"Train label files    : {train_info['label_found']} | {human_size(train_info['label_size'])}")
    print(f"Train length files   : {train_info['length_found']} | {human_size(train_info['length_size'])}")
    print(f"Train files found    : {train_info['found_files']}")
    print(f"Train size           : {human_size(train_info['total_size'])}")

    print("\n===== VALIDATION =====")
    print(f"Validation sequences      : {val_sequences}")
    print(f"Validation samples/views  : {len(val_ids)}")
    print(f"Validation data files     : {val_info['data_found']} | {human_size(val_info['data_size'])}")
    print(f"Validation label files    : {val_info['label_found']} | {human_size(val_info['label_size'])}")
    print(f"Validation length files   : {val_info['length_found']} | {human_size(val_info['length_size'])}")
    print(f"Validation files found    : {val_info['found_files']}")
    print(f"Validation size           : {human_size(val_info['total_size'])}")

    print("\n===== SPLIT TOTAL CHECK =====")
    print(f"Total split sequences     : {all_split_sequences}")
    print(f"Total split samples/views : {len(all_split_ids)}")
    print(f"Total split files found   : {split_total_files}")
    print(f"Total split size          : {human_size(split_total_size)}")

    print("\n===== CONSISTENCY CHECK =====")
    print(f"Dataset files total       : {dataset_total_count}")
    print(f"Split files total         : {split_total_files}")
    print(f"File count match          : {dataset_total_count == split_total_files}")
    print(f"Dataset size total        : {human_size(dataset_total_size)}")
    print(f"Split size total          : {human_size(split_total_size)}")
    print(f"Size difference           : {human_size(abs(dataset_total_size - split_total_size))}")

    print("\n===== MISSING FILES CHECK =====")
    print(f"Missing train files       : {len(train_info['missing_files'])}")
    print(f"Missing validation files  : {len(val_info['missing_files'])}")

    if train_info["missing_files"][:10]:
        print("\nFirst missing train files:")
        for f in train_info["missing_files"][:10]:
            print(f)

    if val_info["missing_files"][:10]:
        print("\nFirst missing validation files:")
        for f in val_info["missing_files"][:10]:
            print(f)


data_size, data_count = dir_size(data_dir)
label_size, label_count = dir_size(label_dir)
length_size, length_count = dir_size(length_dir)

total_size = data_size + label_size + length_size
total_count = data_count + label_count + length_count

print("===== TOTAL DATASET SIZE =====")
print(f"Data folder   : {human_size(data_size)} | {data_count} files")
print(f"Label folder  : {human_size(label_size)} | {label_count} files")
print(f"Length folder : {human_size(length_size)} | {length_count} files")
print(f"Total         : {human_size(total_size)} | {total_count} files")

print_split_report("CROSS-SUBJECT", cross_subject_path, total_size, total_count)
print_split_report("CROSS-VIEW", cross_view_path, total_size, total_count)