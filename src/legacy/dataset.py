from datasets import load_dataset, load_from_disk

ds = load_dataset("ucf-crcv/SB-Bench", token=True)

ds.save_to_disk("/mnt/QNAP/viceco/datasets/SB-Bench")

ds_local = load_from_disk("/mnt/QNAP/viceco/datasets/SB-Bench")
print(ds_local)