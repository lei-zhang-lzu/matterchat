"""
inference_cif_fig2.py
---------------------
复现论文 Figure 2 风格的「CIF + 固定英文问答」演示。

用法（必须在 MatterChat_code 目录下）:
  conda activate test_env
  python inference_cif_fig2.py

流程:
  1. 读 config/inference_MatterChat.yaml
  2. 构建 Blip2MistralInstruct，从 model_weights.ckpt 加载桥接权重
  3. 对 data_sample/*.cif 依次提问
  4. 结果写入 output_dir/conversation_log_*.out

核心调用:
  material_model.model.generate({"material_sample": structure, "prompt": "英文问题"}) 

改问答: 修改下方各 sample 的 prompt / file_path 即可。
提示词请用英文；中文需外挂翻译或重训桥接。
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
import pdb
from pymatgen.io.cif import CifParser


config_path = './config/'
sample_path = './data_sample/'
out_path = './output_dir/'

with open(config_path + 'inference_MatterChat.yaml', "r") as f:
    config = yaml.safe_load(f)


device = torch.device(config["device"] if torch.cuda.is_available() else "cpu")
print(f"Using device: {device}")


# 脚本里实际主要用 CIF；这里仍加载 val pkl（与原始发布一致，部分逻辑可扩展用）
with open(config["data_path"], "rb") as f:
    data = pickle.load(f)


class MaterialLightningModule(pl.LightningModule):
    """薄封装：checkpoint 里存的是 LightningModule，内含 Blip2MistralInstruct。"""

    def __init__(self, model):
        super().__init__()
        self.model = model

    def forward(self, batch, embedding_list, embedding_mask):
        return self.model(batch, embedding_list, embedding_mask, self.device)


# ----- 加载模型（首次会较慢：Mistral 分片 + ckpt）-----
base_model = Blip2MistralInstruct(
    llm_model=config["llm_model_path"],
    num_query_token=config["num_query_token"],
    max_txt_len=config["max_txt_len"],
    max_output_txt_len=config["max_output_txt_len"],
)

material_model = MaterialLightningModule.load_from_checkpoint(
    config["ckpt_path"],
    model=base_model,
)

print("Model loaded!")


###sample1  — 化学式 / 空间群 / 稳定性 / 带隙
file_path = sample_path + 'mp1001021.cif'
sample_structure = CifParser(file_path).get_structures()[0]

conversation_log = []
prompt = 'what is the chemical formula of this material?'
output1 = material_model.model.generate({"material_sample": sample_structure, "prompt": prompt},)
conversation_log.append(f"Q: {prompt}\nA: {output1[0]}\n")

prompt = 'what is the space group of this material?'
output2 = material_model.model.generate({"material_sample": sample_structure, "prompt": prompt})
conversation_log.append(f"Q: {prompt}\nA: {output2[0]}\n")

prompt = 'Is this material stable or not?'
output3 = material_model.model.generate({"material_sample": sample_structure, "prompt": prompt})
conversation_log.append(f"Q: {prompt}\nA: {output3[0]}\n")

prompt = "What is the bandgap of this material?"
output4 = material_model.model.generate({"material_sample": sample_structure, "prompt": prompt})
conversation_log.append(f"{prompt}\nA: {output4[0]}\n")
output_filename = f"conversation_log_mp1001021.out"
output_path = out_path + output_filename
with open(output_path, "w") as f:
    f.write("\n".join(conversation_log))




###sample2
file_path = sample_path + 'mp1028281.cif'
sample_structure = CifParser(file_path).get_structures()[0]

conversation_log = []
prompt = 'Can you describe this material in term of its chemical formula and space group?'
output1 = material_model.model.generate({"material_sample": sample_structure, "prompt": prompt},)
conversation_log.append(f"Q: {prompt}\nA: {output1[0]}\n")

prompt = 'Is this material magnetic or nonmagnetic?'
output2 = material_model.model.generate({"material_sample": sample_structure, "prompt": prompt})
conversation_log.append(f"Q: {prompt}\nA: {output2[0]}\n")

prompt = 'Is this material metallic or not metallic?'
output3 = material_model.model.generate({"material_sample": sample_structure, "prompt": prompt})
conversation_log.append(f"Q: {prompt}\nA: {output3[0]}\n")

prompt = "What is the formation energy of this material?"
output4 = material_model.model.generate({"material_sample": sample_structure, "prompt": prompt})
conversation_log.append(f"{prompt}\nA: {output4[0]}\n")
output_filename = f"conversation_log_mp1028281.out"
output_path = out_path + output_filename
with open(output_path, "w") as f:
    f.write("\n".join(conversation_log))



###sample3
file_path = sample_path + 'mp10198.cif'
sample_structure = CifParser(file_path).get_structures()[0]

conversation_log = []
prompt = 'Can you describe this material in term of its chemical formula, space group and crystal system?'
output1 = material_model.model.generate({"material_sample": sample_structure, "prompt": prompt},)
conversation_log.append(f"Q: {prompt}\nA: {output1[0]}\n")

prompt = 'Does the material have direct or indirect bandgap?'
output2 = material_model.model.generate({"material_sample": sample_structure, "prompt": prompt})
conversation_log.append(f"Q: {prompt}\nA: {output2[0]}\n")

prompt = 'What is the magnetic order of this material?'
output3 = material_model.model.generate({"material_sample": sample_structure, "prompt": prompt})
conversation_log.append(f"Q: {prompt}\nA: {output3[0]}\n")

prompt = 'What is the energy above hull of this material?'
output4 = material_model.model.generate({"material_sample": sample_structure, "prompt": prompt})
conversation_log.append(f"{prompt}\nA: {output4[0]}\n")
output_filename = f"conversation_log_mp10198.out"
output_path = out_path + output_filename
with open(output_path, "w") as f:
    f.write("\n".join(conversation_log))



###sample4
file_path = sample_path + 'mp3202380.cif'
sample_structure = CifParser(file_path).get_structures()[0]
conversation_log = []

prompt = "What is the formation energy of this material?"
output = material_model.model.generate({"material_sample": sample_structure, "prompt": prompt})
conversation_log.append(f"{prompt}\nA: {output[0]}\n")
output_filename = f"conversation_log_mp3202380.out"
output_path = out_path + output_filename
with open(output_path, "w") as f:
    f.write("\n".join(conversation_log))

###sample5
file_path = sample_path + 'mp3206774.cif'
sample_structure = CifParser(file_path).get_structures()[0]
conversation_log = []
prompt = "What is the formation energy of this material?"
output = material_model.model.generate({"material_sample": sample_structure, "prompt": prompt})
conversation_log.append(f"{prompt}\nA: {output[0]}\n")
output_filename = f"conversation_log_mp3206774.out"
output_path = out_path + output_filename
with open(output_path, "w") as f:
    f.write("\n".join(conversation_log))
