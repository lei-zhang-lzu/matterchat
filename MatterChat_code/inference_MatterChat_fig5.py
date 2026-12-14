"""
inference_MatterChat_fig5.py
----------------------------
在验证集上批量评测材料性质（对应论文 Figure 5 / Table 1，无 RAG）。

对每个样本用固定英文问题问：金属性、带隙类型、稳定性、磁性、形成能等，
并累计 accuracy / MSE。详见 CODE_READING_ORDER.md 第 5 步。
"""
import os
import yaml
import torch
import pickle
from tqdm import tqdm
from collections import OrderedDict
from pymatgen.core import Structure
import pytorch_lightning as pl

from Model.material_Q_Former_LLM_complete import Blip2MistralInstruct
from util_com.com_util import pad_tensors, get_first_floating_number, mse_loss_cal

config_path = './config/'

with open(config_path + 'inference_MatterChat.yaml', "r") as f:
    config = yaml.safe_load(f)

# Device setup
device = torch.device(config["device"] if torch.cuda.is_available() else "cpu")
print(f"Using device: {device}")

# Load data
with open(config["data_path"], "rb") as f:
    data = pickle.load(f)

# Define Lightning Module
class MaterialLightningModule(pl.LightningModule):
    def __init__(self, model):
        super().__init__()
        self.model = model


    def forward(self, batch, embedding_list, embedding_mask):
        return self.model(batch, embedding_list, embedding_mask, self.device)



# Load model
base_model = Blip2MistralInstruct(
    llm_model=config["llm_model_path"],
    num_query_token=config["num_query_token"],
    max_txt_len=config["max_txt_len"],
    max_output_txt_len=config["max_output_txt_len"],
)

model = MaterialLightningModule.load_from_checkpoint(
    config["ckpt_path"],
    model=base_model,
)

print("Model loaded!")

# Utility functions
def mse_from_float(gt, pred_str):
    pred_val = get_first_floating_number(pred_str)
    return mse_loss_cal(gt, pred_val)

def contains(substring, text):
    return substring.lower() in text.lower()

# Results
results = {
    "is_metal_acc": 0.0,
    "direct_bandgap_acc": 0.0,
    "stable_acc": 0.0,
    "exp_observe_acc": 0.0,
    "is_magnetic_acc": 0.0,
    "magnetic_order_acc": 0.0,
    "bandgap_mse": 0.0,
    "energy_above_hull_mse": 0.0,
    "formation_energy_mse": 0.0,
}

# Evaluation loop
for i, sample in enumerate(tqdm(data.values())):
    structure = sample['structure']

    def ask(prompt):
        return model.model.generate({"material_sample": structure, "prompt": prompt})[0].strip()

    # 1. is_metal
    out = ask("Is the material metal or not metal?")
    gt = sample['is_metal']
    pred = not contains("not metal", out)
    results['is_metal_acc'] += int(pred == gt)
    print(f"[{i}] is_metal: pred: {out} | gt: {gt}")

    # 2. direct_bandgap
    out = ask("Does the material have a direct bandgap or indirect bandgap?")
    gt = sample['direct_bandgap']
    pred = not contains("ind", out)
    results['direct_bandgap_acc'] += int(pred == gt)
    print(f"[{i}] direct_bandgap: pred: {out} | gt: {gt}")

    # 3. stable
    out = ask("Is this material stable?")
    gt = sample['stable']
    pred = not contains("not", out)
    results['stable_acc'] += int(pred == gt)
    print(f"[{i}] stable: pred: {out} | gt: {gt}")

    # 4. exp_observe
    out = ask("Is the material experimentally observed or not?")
    gt = sample['exp_observe']
    pred = not contains("not", out)
    results['exp_observe_acc'] += int(pred == gt)
    print(f"[{i}] exp_observe: pred: {out} | gt: {gt}")

    # 5. is_magnetic
    out = ask("Is the material magnetic or not?")
    gt = sample['is_magnetic']
    pred = not contains("not", out)
    results['is_magnetic_acc'] += int(pred == gt)
    print(f"[{i}] is_magnetic: pred: {out} | gt: {gt}")

    # 6. magnetic_order
    out = ask("What is the magnetic order of the material?")
    gt = sample['magnetic_order']
    pred = out.lower()
    if gt is None:
        results['magnetic_order_acc'] += int("none" in pred)
    else:
        results['magnetic_order_acc'] += int(gt.lower() in pred)
    print(f"[{i}] magnetic_order: pred: {out} | gt: {gt}")

    # 7. bandgap
    out = ask("What is the bandgap of the material?")
    gt = sample['bandgap']
    mse = mse_from_float(gt, out)
    results['bandgap_mse'] += mse
    print(f"[{i}] bandgap: pred: {out} | gt: {gt:.3f} | mse: {mse:.4f}")

    # 8. energy_above_hull
    out = ask("What is the energy above the hull for this material?")
    gt = sample['energy_above_hull']
    mse = mse_from_float(gt, out)
    results['energy_above_hull_mse'] += mse
    print(f"[{i}] energy_above_hull: pred: {out} | gt: {gt:.3f} | mse: {mse:.4f}")

    # 9. formation_energy
    out = ask("What is the formation energy value for this material?")
    gt = sample['formation_energy']
    mse = mse_from_float(gt, out)
    results['formation_energy_mse'] += mse
    print(f"[{i}] formation_energy: pred: {out} | gt: {gt:.3f} | mse: {mse:.4f}")

