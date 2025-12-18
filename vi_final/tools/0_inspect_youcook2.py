from datasets import load_dataset

ds_val = load_dataset("lmms-lab/YouCook2", split="val")
ds_test = load_dataset("lmms-lab/YouCook2", split="test")

ds = list(ds_val) + list(ds_test)

print(f"Total segments: {len(ds)}")
print(ds[0].keys())
print(ds[0])