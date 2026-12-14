"""
MatterChat 桥接基类（Blip2 风格）

本文件职责：
  - 初始化 BERT tokenizer（Q-Former 侧）
  - 初始化 Q-Former + 可学习 query_tokens（桥接核心之一）
  - 加载冻结的材料结构编码器 CHGNet

完整模型（接上 Mistral + 训练/推理逻辑）见：
  Model/material_Q_Former_LLM_complete.py 中的 Blip2MistralInstruct

数据流（本文件只负责前半段初始化）：
  Structure --CHGNet--> atom/structure embeds
           --Q-Former(query 对 embeds 做 cross-attn)--> 查询表示
           --(在 complete.py 里) llm_proj --> LLM
"""
import contextlib
import logging
import os
import torch
import torch.nn as nn
from transformers import BertTokenizer

from Model.base_model import BaseModel
from Model.material_Q_former_base import BertConfig, BertLMHeadModel
from Model.chgnet_lib.model.model_embedding import CHGNet

# 优先使用本地 BERT；没有则回退到 HuggingFace 模型名（需联网）
_BERT_LOCAL = "./model_weight/bert-base-uncased"
BERT_MODEL = _BERT_LOCAL if os.path.isdir(_BERT_LOCAL) else "bert-base-uncased"


class Blip2Base(BaseModel):
    """MatterChat 多模态底座：结构编码器 + Q-Former 初始化工具。"""

    @classmethod
    def init_tokenizer(cls, truncation_side="right"):
        """Q-Former 侧 BERT 分词器；[DEC] 用于解码式特殊标记。"""
        tokenizer = BertTokenizer.from_pretrained(
            BERT_MODEL,
            truncation_side=truncation_side,
            local_files_only=os.path.isdir(_BERT_LOCAL),
        )
        tokenizer.add_special_tokens({"bos_token": "[DEC]"})
        return tokenizer

    @classmethod
    def init_Qformer(cls, num_query_token, vision_width, cross_attention_freq=2):
        """
        初始化 Q-Former（桥接主体）与可学习 query tokens。

        参数:
          num_query_token: 查询 token 个数（配置里默认 32），最终会作为「软提示」送给 LLM
          vision_width: 结构编码器输出宽度；CHGNet embedding 路径下为 64
          cross_attention_freq: 每隔多少层插入 cross-attn，让 query 看见结构特征

        返回:
          Qformer: 带 cross-attention 的 BertLMHeadModel
          query_tokens: nn.Parameter, shape [1, num_query_token, hidden]
        """
        config = BertConfig.from_pretrained(BERT_MODEL, local_files_only=os.path.isdir(_BERT_LOCAL))
        config.encoder_width = vision_width
        config.add_cross_attention = True
        config.cross_attention_freq = cross_attention_freq
        config.query_length = num_query_token

        Qformer = BertLMHeadModel.from_pretrained(
            BERT_MODEL, config=config, local_files_only=os.path.isdir(_BERT_LOCAL)
        )
        # 可学习查询：训练桥接时这是关键参数之一
        query_tokens = nn.Parameter(torch.zeros(1, num_query_token, config.hidden_size))
        query_tokens.data.normal_(mean=0.0, std=config.initializer_range)
        return Qformer, query_tokens

    def init_material_encoder(self):
        """加载预训练 CHGNet；推理/训练时通常冻结其参数。"""
        return CHGNet.load()

    def maybe_autocast(self, dtype=torch.float16):
        """GPU 上开 autocast；CPU 上退化为空上下文。"""
        if self.device == torch.device("cpu"):
            return contextlib.nullcontext()
        return torch.cuda.amp.autocast(dtype=dtype)


class LayerNorm(nn.LayerNorm):
    """在 float32 中做 LayerNorm，再转回原 dtype，便于混合精度。"""

    def forward(self, x: torch.Tensor):
        orig_dtype = x.dtype
        x = super().forward(x.float())
        return x.to(orig_dtype)
