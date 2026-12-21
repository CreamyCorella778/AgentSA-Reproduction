# check_keys_agentsa.py
import inspect, json, yaml, torch
from pathlib import Path
import pandas as pd
from victim_models.DeepCoNN import DeepCoNNModel  # sửa tên lớp cho khớp

WEIGHTS = Path("victim_models/weights")
cfg = yaml.safe_load(
    (WEIGHTS / "deepconn_amazon_config.yaml").read_text(encoding="utf-8")
)

# 1) Tham số kiến trúc — nằm trong model_params
params = dict(cfg["model_params"])
print("model_params:", json.dumps(params, indent=2, default=str))

# 2) Ba tham số phụ thuộc dữ liệu — suy từ processed_data_scratch hoặc từ config["data"]
#    Cách A: đọc trực tiếp từ interactions.csv
inter = pd.read_csv("processed_data_scratch/interactions.csv")
n_users = inter["user_id"].nunique()
n_items = inter["item_id"].nunique()

#    vocab_size: thường là số từ/cột trong embedding đã pretrain
#    đọc từ item_emb.npy hoặc config["data"]
item_emb = __import__("numpy").load("item_emb.npy")
vocab_size = int(item_emb.shape[0])  # giả định vocab = số item embedding
print(f"vocab_size={vocab_size}  n_users={n_users}  n_items={n_items}")

# 3) Gộp lại, lọc theo chữ ký __init__
extra = {"vocab_size": vocab_size, "n_users": n_users, "n_items": n_items}
raw_kwargs = {**params, **extra}

sig = inspect.signature(DeepCoNNModel.__init__)
valid = set(sig.parameters) - {"self"}
init_kwargs = {k: v for k, v in raw_kwargs.items() if k in valid}
missing = (
    valid
    - set(init_kwargs)
    - {
        p.name
        for p in sig.parameters.values()
        if p.default is not inspect.Parameter.empty
    }
)
print("Truyền vào __init__:", sorted(init_kwargs.keys()))
print("Còn thiếu bắt buộc:", sorted(missing))
if missing:
    raise SystemExit(f"Thiếu tham số: {missing}")

# 4) Khởi tạo + so key state_dict
m = DeepCoNNModel(**init_kwargs)
expected = set(m.state_dict().keys())
loaded = set(
    torch.load(
        WEIGHTS / "seed_42" / "deepconn_state_dict.pt", map_location="cpu"
    ).keys()
)

print("\nSố key state_dict mong đợi:", len(expected))
print("Số key trong checkpoint   :", len(loaded))
print("thiếu:", sorted(expected - loaded))
print("thừa :", sorted(loaded - expected))
