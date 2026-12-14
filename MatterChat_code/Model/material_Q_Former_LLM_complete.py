"""
MatterChat 完整多模态模型：CHGNet（冻结）+ Q-Former 桥（可训）+ Mistral（冻结）

类名 Blip2MistralInstruct：架构仿 BLIP-2，把「材料结构」当作多模态输入。

关键方法:
  - forward(...): 训练用，返回 {"loss": ...}
  - generate(...): 推理用，输入 Structure + 英文 prompt，返回文本列表

训练 batch 字段约定（samples）:
  - text_input: 问题（英文）
  - text: 答案（英文）
  - embedding_list / embedding_mask: 由外部用 CHGNet 提好再传入（见 train_matterchat.py）

推理 samples 约定（generate）:
  - material_sample: pymatgen Structure（或兼容对象）
  - prompt: 英文问题字符串（或字符串列表）

自己训桥时主要更新: query_tokens, Qformer, llm_proj
"""
import logging
import torch
import torch.nn as nn
from torch.cuda.amp import autocast
from packaging import version
import transformers
from transformers import LlamaTokenizer
from Model.material_Q_former_LLM import Blip2Base
from Model.modeling_mistral import MistralForCausalLM


class Blip2MistralInstruct(Blip2Base):
    """结构感知的材料问答模型（推理入口见各 inference_*.py）。"""

    def __init__(
        self,
        num_query_token=32,
        llm_model="",
        prompt="test",
        max_txt_len=512,
        max_output_txt_len=1024,
        qformer_text_input=False,
    ):
        """
        参数:
          num_query_token: 桥接查询 token 数，默认 32
          llm_model: Mistral 本地目录，如 ./model_weight/Mistral-7B-Instruct-v0.3
          qformer_text_input: False=纯结构条件（论文主设置）；True=Q-Former 也吃文本
        """
        super().__init__()
        assert version.parse(transformers.__version__) >= version.parse("4.28"), "Transformers>=4.28 required."

        # ----- 结构侧 + Q-Former -----
        self.tokenizer = self.init_tokenizer(truncation_side="left")
        self.material_encoder = self.init_material_encoder()
        for param in self.material_encoder.parameters():
            param.requires_grad = False  # 冻结 CHGNet

        # vision_width=64 需与 CHGNet embedding 维一致
        self.Qformer, self.query_tokens = self.init_Qformer(num_query_token, 64)

        self.qformer_text_input = qformer_text_input
        if not qformer_text_input:
            # 纯查询模式：去掉部分文本 embedding / FFN，减轻无关参数
            self.Qformer.bert.embeddings.word_embeddings = None
            self.Qformer.bert.embeddings.position_embeddings = None
            for layer in self.Qformer.bert.encoder.layer:
                layer.output = None
                layer.intermediate = None
        else:
            self.Qformer.resize_token_embeddings(len(self.tokenizer))
        self.Qformer.cls = None

        # ----- LLM 侧（冻结）-----
        self.llm_tokenizer = LlamaTokenizer.from_pretrained(llm_model, use_fast=False, truncation_side="left")
        self.llm_tokenizer.add_special_tokens({
            'pad_token': '[PAD]',
            'bos_token': '<s>',
            'eos_token': '</s>',
            'unk_token': '<unk>'
        })

        self.llm_model = MistralForCausalLM.from_pretrained(llm_model, torch_dtype=torch.float16)
        self.llm_model.resize_token_embeddings(len(self.llm_tokenizer))

        for param in self.llm_model.parameters():
            param.requires_grad = False  # 冻结 Mistral

        # 桥接投影：Q-Former hidden → LLM hidden（可训）
        self.llm_proj = nn.Linear(self.Qformer.config.hidden_size, self.llm_model.config.hidden_size)

        self.max_txt_len = max_txt_len
        self.max_output_txt_len = max_output_txt_len
        self.prompt = prompt

        prompt_tokens = self.llm_tokenizer(self.prompt, return_tensors="pt")
        self.prompt_length = prompt_tokens.attention_mask.sum(1)

    def concat_text_input_output(self, input_ids, input_atts, output_ids, output_atts):
        """把「问题 token」与「答案 token」拼成训练序列，并记录问题长度以便 mask label。"""
        input_part_targets_len = []
        input_ids_list, attention_mask_list = [], []

        for i in range(input_ids.size(0)):
            this_input_len = input_atts[i].sum()
            input_part_targets_len.append(this_input_len)

            input_ids_list.append(torch.cat([
                input_ids[i][:this_input_len],
                output_ids[i][1:],
                input_ids[i][this_input_len:]
            ]))

            attention_mask_list.append(torch.cat([
                input_atts[i][:this_input_len],
                output_atts[i][1:],
                input_atts[i][this_input_len:]
            ]))

        return {
            "input_ids": torch.stack(input_ids_list),
            "attention_mask": torch.stack(attention_mask_list)
        }, input_part_targets_len

    def forward(self, samples, embedding_list, embedding_mask, device):
        """
        训练前向：结构 embedding → Q-Former → 拼到 LLM 输入前 → 因果 LM loss。

        标签策略:
          - 结构软提示位置: -100（不算 loss）
          - 问题 token: -100
          - 答案 token: 正常 id（算 CE）
        """
        material_embeds = torch.stack(embedding_list).to(device)
        material_atts = torch.stack(embedding_mask).to(device)
        query_tokens = self.query_tokens.expand(material_embeds.shape[0], -1, -1)

        if self.qformer_text_input:
            text_input = self.tokenizer(
                samples["text_input"],
                padding="longest",
                truncation=True,
                max_length=self.max_txt_len,
                return_tensors="pt",
            ).to(device)

            query_atts = torch.ones(query_tokens.size()[:-1], dtype=torch.long).to(device)
            Qformer_atts = torch.cat([query_atts, text_input.attention_mask], dim=1)

            query_output = self.Qformer.bert(
                text_input.input_ids,
                attention_mask=Qformer_atts,
                query_embeds=query_tokens,
                encoder_hidden_states=material_embeds,
                encoder_attention_mask=material_atts,
                return_dict=True,
            )
        else:
            query_output = self.Qformer.bert(
                query_embeds=query_tokens,
                encoder_hidden_states=material_embeds,
                encoder_attention_mask=material_atts,
                return_dict=True,
            )

        inputs_llm = self.llm_proj(query_output.last_hidden_state[:, :query_tokens.size(1), :])
        atts_llm = torch.ones(inputs_llm.size()[:-1], dtype=torch.long).to(device)

        self.llm_tokenizer.padding_side = "right"
        self.llm_tokenizer.truncation_side = "left"

        # 问题（text_input）与答案（text）分别编码后拼接
        if "text_input" in samples:
            text_input_tokens = self.llm_tokenizer(
                samples["text_input"],
                return_tensors="pt",
                padding="longest",
                truncation=True,
                max_length=self.max_txt_len,
            ).to(device)
        else:
            bos_token = self.llm_tokenizer.bos_token
            input_text = [bos_token] * material_embeds.size(0)
            text_input_tokens = self.llm_tokenizer(
                input_text,
                return_tensors="pt",
                padding="longest",
                truncation=True,
                max_length=self.max_txt_len,
            ).to(device)

        self.llm_tokenizer.truncation_side = "right"
        text_output_tokens = self.llm_tokenizer(
            [t + self.llm_tokenizer.eos_token for t in samples["text"]],
            return_tensors="pt",
            padding="longest",
            truncation=True,
            max_length=self.max_output_txt_len,
        ).to(device)

        llm_tokens, input_target_lengths = self.concat_text_input_output(
            text_input_tokens.input_ids,
            text_input_tokens.attention_mask,
            text_output_tokens.input_ids,
            text_output_tokens.attention_mask,
        )

        targets = llm_tokens["input_ids"].masked_fill(llm_tokens["input_ids"] == self.llm_tokenizer.pad_token_id, -100)
        for i, length in enumerate(input_target_lengths):
            targets[i][:length] = -100  # 问题部分不计入 loss

        # 结构软提示对应位置也不计入 loss
        empty_targets = torch.ones(atts_llm.size(), dtype=torch.long).to(device).fill_(-100)
        targets = torch.cat([empty_targets, targets], dim=1)

        # [结构查询嵌入 | 文本 token 嵌入]
        inputs_embeds = self.llm_model.get_input_embeddings()(llm_tokens["input_ids"])
        inputs_embeds = torch.cat([inputs_llm, inputs_embeds], dim=1)
        attention_mask = torch.cat([atts_llm, llm_tokens["attention_mask"]], dim=1)

        with autocast():
            outputs = self.llm_model(
                inputs_embeds=inputs_embeds,
                attention_mask=attention_mask,
                return_dict=True,
                labels=targets,
            )

        return {"loss": outputs.loss}

    @torch.no_grad()
    def generate(
        self,
        samples,
        use_nucleus_sampling=False,
        num_beams=5,
        max_length=256,
        min_length=1,
        top_p=0.9,
        repetition_penalty=1.5,
        length_penalty=1,
        num_captions=1,
        temperature=1,
    ):
        """
        推理入口（各 inference_*.py 调用）。

        samples:
          material_sample: 晶体结构
          prompt: 英文问题，如 "What is the bandgap of this material?"

        流程:
          Structure → CHGNet → Q-Former → llm_proj
          → 与 prompt 嵌入拼接 → Mistral.generate → decode 成字符串列表
        """
        self.llm_tokenizer.padding_side = "left"
        prompt = samples.get("prompt", self.prompt)
        if isinstance(prompt, str):
            prompt = [prompt]

        # 单样本结构编码（batch=1）；若已缓存 material_embed 则跳过 CHGNet
        if "material_embed" in samples and samples["material_embed"] is not None:
            material_embed = samples["material_embed"]
            if material_embed.dim() == 2:
                material_embed = material_embed.unsqueeze(0)
        else:
            material_embed = self.material_encoder.predict_structure_embedding(samples["material_sample"]).unsqueeze(0)
        material_att = torch.ones(material_embed.size()[:-1], dtype=torch.long).to(material_embed.device)

        query_tokens = self.query_tokens.expand(1, -1, -1)
        if self.qformer_text_input:
            text_input = self.tokenizer(prompt, padding="longest", truncation=True, max_length=self.max_txt_len, return_tensors="pt").to(material_embed.device)
            qformer_atts = torch.cat([
                torch.ones(query_tokens.size()[:-1], dtype=torch.long).to(material_embed.device),
                text_input.attention_mask
            ], dim=1)
            query_output = self.Qformer.bert(
                text_input.input_ids,
                attention_mask=qformer_atts,
                query_embeds=query_tokens,
                encoder_hidden_states=material_embed,
                encoder_attention_mask=material_att,
                return_dict=True,
            )
        else:
            query_output = self.Qformer.bert(
                query_embeds=query_tokens,
                encoder_hidden_states=material_embed,
                encoder_attention_mask=material_att,
                return_dict=True,
            )

        inputs_llm = self.llm_proj(query_output.last_hidden_state[:, :query_tokens.size(1), :])
        atts_llm = torch.ones(inputs_llm.size()[:-1], dtype=torch.long).to(material_embed.device)

        prompt_tokens = self.llm_tokenizer(prompt, return_tensors="pt", padding="longest").to(material_embed.device)

        with autocast():
            input_embeds = self.llm_model.get_input_embeddings()(prompt_tokens.input_ids)
            input_embeds = torch.cat([inputs_llm, input_embeds], dim=1)
            attention_mask = torch.cat([atts_llm, prompt_tokens.attention_mask], dim=1)

            outputs = self.llm_model.generate(
                inputs_embeds=input_embeds,
                attention_mask=attention_mask,
                do_sample=use_nucleus_sampling,
                top_p=top_p,
                temperature=temperature,
                num_beams=num_beams,
                max_length=max_length,
                min_length=min_length,
                repetition_penalty=repetition_penalty,
                length_penalty=length_penalty,
                num_return_sequences=num_captions,
            )

        outputs[outputs == 0] = 2  # sanitize output
        return [self.llm_tokenizer.decode(o, skip_special_tokens=True).strip() for o in outputs]
    
    def generate_followup(
        self,
        samples,
        use_nucleus_sampling=False,
        num_beams=5,
        max_length=256,
        min_length=1,
        top_p=0.9,
        repetition_penalty=1.5,
        length_penalty=1,
        num_captions=1,
        temperature=1,
    ):
        self.llm_tokenizer.padding_side = "left"
        prompt = samples.get("prompt", self.prompt)
        if isinstance(prompt, str):
            prompt = [prompt]

        material_embed = self.material_encoder.predict_structure_embedding(samples["material_sample"]).unsqueeze(0)
        material_att = torch.ones(material_embed.size()[:-1], dtype=torch.long).to(material_embed.device)

        query_tokens = self.query_tokens.expand(1, -1, -1)

        if self.qformer_text_input:
            text_input = self.tokenizer(
                prompt,
                padding="longest",
                truncation=True,
                max_length=self.max_txt_len,
                return_tensors="pt"
            ).to(material_embed.device)

            qformer_atts = torch.cat([
                torch.ones(query_tokens.size()[:-1], dtype=torch.long).to(material_embed.device),
                text_input.attention_mask
            ], dim=1)

            _ = self.Qformer.bert(
                input_ids=text_input.input_ids,
                attention_mask=qformer_atts,
                query_embeds=query_tokens,
                encoder_hidden_states=material_embed,
                encoder_attention_mask=material_att,
                return_dict=True,
            )
        else:
            _ = self.Qformer.bert(
                query_embeds=query_tokens,
                encoder_hidden_states=material_embed,
                encoder_attention_mask=material_att,
                return_dict=True,
            )

        llm_input = self.llm_tokenizer(prompt, return_tensors="pt", padding="longest").to(material_embed.device)

        with self.maybe_autocast():
            outputs = self.llm_model.generate(
                input_ids=llm_input.input_ids,
                attention_mask=llm_input.attention_mask,
                do_sample=use_nucleus_sampling,
                top_p=top_p,
                temperature=temperature,
                num_beams=num_beams,
                max_length=max_length,
                min_length=min_length,
                repetition_penalty=repetition_penalty,
                length_penalty=length_penalty,
                num_return_sequences=num_captions,
            )

        outputs[outputs == 0] = 2  # sanitize output
        decoded_outputs = [self.llm_tokenizer.decode(o, skip_special_tokens=True).strip() for o in outputs]

        # Remove prompt prefix from each decoded output
        cleaned_outputs = []
        for out, p in zip(decoded_outputs, prompt * num_captions):
            if out.lower().startswith(p.lower()):
                out = out[len(p):].lstrip(":,.- \n")
            cleaned_outputs.append(out)

        return cleaned_outputs