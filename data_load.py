from datasets import load_dataset
import json
import os

# 创建data目录
os.makedirs("data", exist_ok=True)

# 加载
dataset = load_dataset("omarkamali/wikipedia-monthly", "latest.en", split="train", streaming=True)
data_list = []

# 处理数据
for idx, item in enumerate(dataset):
    data_list.append({
        "id": f"wiki_{idx}",
        "url": item["url"],
        "title": item["title"],
        "description": item["text"],  # 百科正文
    })

    if idx >= 100:
        break

# 保存
save_path = os.path.join("data", "wiki_data.json")
with open(save_path, "w", encoding="utf-8") as f:
    json.dump(data_list, f, ensure_ascii=False, indent=2)

print(f"保存成功！{save_path}")
print(f"数据量：{len(data_list)}")
