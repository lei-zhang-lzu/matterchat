import os
import yaml
import torch
import pickle
from tqdm import tqdm
from collections import Counter
from pymatgen.core import Structure
import pytorch_lightning as pl

from Model.material_Q_Former_LLM_complete import Blip2MistralInstruct
from util_com.com_util import *
# Helper
def contains(substring, text):
    return substring.lower() in text.lower()

def vote_boolean(model_pred, r1, r2):
    votes = [model_pred, r1, r2]
    votes = [v for v in votes if v is not None]
    return sum(votes) >= 2 if len(votes) == 3 else model_pred

config_path = './config/'


with open(config_path + 'inference_MatterChat_RAG.yaml', "r") as f:
    config = yaml.safe_load(f)

# Device setup
device = torch.device(config["device"] if torch.cuda.is_available() else "cpu")
print(f"Using device: {device}")

# Load data
with open(config["data_path"], "rb") as f:
    data = pickle.load(f)
with open(config["train_db_path"], "rb") as f:
    data_db = pickle.load(f)
with open(config["val_rag_path"], "rb") as f:
    val_RAG = pickle.load(f)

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
model = MaterialLightningModule.load_from_checkpoint(config["ckpt_path"], model=base_model)
model.to(device)
model.eval()
print("Model loaded!")

# Evaluation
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

for i, sample in enumerate(tqdm(data.values())):
    structure = sample['structure']
    rag_idx1, rag_idx2 = val_RAG[i]
    rag1 = list(data_db.values())[rag_idx1]
    rag2 = list(data_db.values())[rag_idx2]

    def ask(prompt):
        return model.model.generate({"material_sample": structure, "prompt": prompt})[0].strip()

    # 1. is_metal
    out = ask("Is the material metal or not?")
    gt = sample['is_metal']
    pred = not contains("not", out)
    final = vote_boolean(pred, rag1['is_metal'], rag2['is_metal'])
    results['is_metal_acc'] += int(final == gt)
    print(f"[{i}] is_metal: pred: {out} | final: {final} | gt: {gt}")

    # 2. direct_bandgap
    out = ask("Does the material have a direct bandgap or indirect bandgap?")
    gt = sample['direct_bandgap']
    pred = not contains("ind", out)
    final = vote_boolean(pred, rag1['direct_bandgap'], rag2['direct_bandgap'])
    results['direct_bandgap_acc'] += int(final == gt)
    print(f"[{i}] direct_bandgap: pred: {out} | final: {final} | gt: {gt}")

    # 3. stable
    out = ask("Is this material stable?")
    gt = sample['stable']
    pred = not contains("not", out)
    final = vote_boolean(pred, rag1['stable'], rag2['stable'])
    results['stable_acc'] += int(final == gt)
    print(f"[{i}] stable: pred: {out} | final: {final} | gt: {gt}")

    # 4. exp_observe
    out = ask("Is the material experimentally observed or not?")
    gt = sample['exp_observe']
    pred = not contains("not", out)
    final = vote_boolean(pred, rag1['exp_observe'], rag2['exp_observe'])
    results['exp_observe_acc'] += int(final == gt)
    print(f"[{i}] exp_observe: pred: {out} | final: {final} | gt: {gt}")

    # 5. is_magnetic
    out = ask("Is the material magnetic or not?")
    gt = sample['is_magnetic']
    pred = not contains("not", out)
    final = vote_boolean(pred, rag1['is_magnetic'], rag2['is_magnetic'])
    results['is_magnetic_acc'] += int(final == gt)
    print(f"[{i}] is_magnetic: pred: {out} | final: {final} | gt: {gt}")

    # 6. magnetic_order
    out = ask("What is the magnetic order of the material?")
    gt_label = mag_label_to_number(sample['magnetic_order'])
    pred_label = mag_label_mapping_text(out)
    rag1_label = mag_label_to_number(rag1['magnetic_order'])
    rag2_label = mag_label_to_number(rag2['magnetic_order'])
    label_votes = Counter([l for l in [pred_label, rag1_label, rag2_label] if l is not None])
    if gt_label is not None and label_votes:
        top_label = label_votes.most_common(1)[0][0]
        results['magnetic_order_acc'] += int(gt_label == top_label)
    print(f"[{i}] magnetic_order: pred: {out} | mapped: {pred_label} | gt: {gt_label}")

    # 7. bandgap
    out = ask("What is the bandgap of the material?")
    gt = sample['bandgap']
    pred = get_first_floating_number(out)
    final = (pred + rag1['bandgap'] + rag2['bandgap']) / 3
    mse = mse_loss_cal(gt, final)
    results['bandgap_mse'] += mse
    print(f"[{i}] bandgap: pred: {pred:.3f} | final: {final:.3f} | gt: {gt:.3f} | mse: {mse:.4f}")

    # 8. energy_above_hull
    out = ask("What is the energy above the hull for this material?")
    gt = sample['energy_above_hull']
    pred = get_first_floating_number(out)
    final = (pred + rag1['energy_above_hull'] + rag2['energy_above_hull']) / 3
    mse = mse_loss_cal(gt, final)
    results['energy_above_hull_mse'] += mse
    print(f"[{i}] energy_above_hull: pred: {pred:.3f} | final: {final:.3f} | gt: {gt:.3f} | mse: {mse:.4f}")

    # 9. formation_energy
    out = ask("What is the formation energy value for this material?")
    gt = sample['formation_energy']
    pred = get_first_floating_number(out)
    final = (pred + rag1['formation_energy'] + rag2['formation_energy']) / 3
    mse = mse_loss_cal(gt, final)
    results['formation_energy_mse'] += mse
    print(f"[{i}] formation_energy: pred: {pred:.3f} | final: {final:.3f} | gt: {gt:.3f} | mse: {mse:.4f}")
