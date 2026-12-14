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


with open(config["data_path"], "rb") as f:
    data = pickle.load(f)


class MaterialLightningModule(pl.LightningModule):
    def __init__(self, model):
        super().__init__()
        self.model = model


    def forward(self, batch, embedding_list, embedding_mask):
        return self.model(batch, embedding_list, embedding_mask, self.device)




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


###Si sample
file_path = '/pscratch/sd/y/ytang4/ML_project/ML_Material/LMM_Material/Material_dataset/sample/Si-7.cif'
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

prompt4 = "Q: Why is this material not stable?"
followup_prompt = output1[0] + output2[0] + output3[0] + prompt4
output4 = material_model.model.generate_followup(
    {"material_sample": sample_structure, "prompt": followup_prompt}, max_length=1024
)[0].strip()
conversation_log.append(f"{prompt4}\nA: {output4}\n")
output_filename = f"conversation_log_Si.out"
output_path = out_path + output_filename
with open(output_path, "w") as f:
    f.write("\n".join(conversation_log))


###GaN sample
file_path = '/pscratch/sd/y/ytang4/ML_project/ML_Material/LMM_Material/Material_dataset/sample/GaN.cif'
sample_structure = CifParser(file_path).get_structures()[0]
conversation_log = []

prompt = 'Can you descirbe this material in terms of chemical formula and space group?'
output = material_model.model.generate({"material_sample": sample_structure, "prompt": prompt},)
conversation_log.append(f"Q: {prompt}\nA: {output[0]}\n")

prompt = 'Q: Can you provide a simplifeid step by step synthesis procedure for this material?'
followup = output[0] + prompt
output2 = material_model.model.generate_followup({"material_sample": sample_structure, "prompt": followup}, max_length=512)
conversation_log.append(f"{prompt}\nA: {output2[0]}\n")
output_filename = f"conversation_log_GaN.out"
output_path = out_path + output_filename
with open(output_path, "w") as f:
    f.write("\n".join(conversation_log))
# pdb.set_trace()

###Y3Fe5O12 sample
file_path = '/pscratch/sd/y/ytang4/ML_project/ML_Material/LMM_Material/Material_dataset/sample/Y3Fe5O12.cif'
sample_structure = CifParser(file_path).get_structures()[0]
conversation_log = []

prompt = 'What this material in terms of chemical formula and space group?'
output = material_model.model.generate({"material_sample": sample_structure, "prompt": prompt},)
conversation_log.append(f"Q: {prompt}\nA: {output[0]}\n")
prompt = 'Q: Can you provide a simplifeid step by step synthesis procedure for this material?'
followup = output[0] + prompt
output2 = material_model.model.generate_followup({"material_sample": sample_structure, "prompt": followup}, max_length=512)
conversation_log.append(f"{prompt}\nA: {output2[0]}\n")
output_filename = f"conversation_log_Y3Fe5O12.out"
output_path = out_path + output_filename
with open(output_path, "w") as f:
    f.write("\n".join(conversation_log))



    