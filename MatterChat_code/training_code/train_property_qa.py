#!/usr/bin/env python
"""
在官方 MatterChat 桥接权重上，微调新增性质问答（如 Gibbs 自由能）。

前提:
  1. pkl 中已有 structure + 新性质字段（见 property_specs.pkl_field）
  2. 若 pkl 尚无该字段，先用 scripts/extend_material_pkl.py 从 CSV 合并标签

示例:
  cd MatterChat_code
  python training_code/train_property_qa.py \\
    --pkl ./data_sample/Material_data_postprocess1_out_correct_train.pkl \\
    --properties gibbs_free_energy \\
    --init-ckpt ./model_weight/model_weights.ckpt \\
    --max-epochs 3 \\
    --gpus 1
"""
from __future__ import annotations

import argparse
import os
import sys

import pytorch_lightning as pl
import torch
from torch.utils.data import DataLoader
from transformers.trainer_utils import set_seed

_CODE_ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
if _CODE_ROOT not in sys.path:
    sys.path.insert(0, _CODE_ROOT)

from Model.material_Q_Former_LLM_complete import Blip2MistralInstruct  # noqa: E402
from property_specs import get_property_spec  # noqa: E402
from training_code.property_qa_dataset import PropertyQADataset, collate_property_qa  # noqa: E402
from util_com.com_util import create_directory, pad_tensors  # noqa: E402


class PropertyQALightningModule(pl.LightningModule):
    def __init__(
        self,
        model: Blip2MistralInstruct,
        lr: float = 1e-4,
        weight_decay: float = 0.05,
    ) -> None:
        super().__init__()
        self.model = model
        self.lr = lr
        self.weight_decay = weight_decay

    def setup_trainable(self) -> None:
        for param in self.model.parameters():
            param.requires_grad = False
        for name, param in self.model.named_parameters():
            if name.startswith("query_tokens") or name.startswith("Qformer") or name.startswith("llm_proj"):
                param.requires_grad = True

    def forward(self, batch, embedding_list, embedding_mask):
        return self.model(batch, embedding_list, embedding_mask, self.device)

    def training_step(self, batch, batch_idx):
        embedding_list = []
        for structure in batch["structure"]:
            embedding = self.model.material_encoder.predict_structure_embedding(structure)
            embedding_list.append(embedding)

        max_len = max(len(seq) for seq in embedding_list)
        padded_embed = pad_tensors(embedding_list, max_len, self.device)
        masks = [torch.tensor([1] * len(seq)) for seq in embedding_list]
        padded_mask = pad_tensors(masks, max_len, self.device)

        loss_dict = self.forward(batch, padded_embed, padded_mask)
        loss = loss_dict["loss"]
        self.log("train_loss", loss.item(), prog_bar=True)
        return loss

    def configure_optimizers(self):
        params = [p for p in self.model.parameters() if p.requires_grad]
        opt = torch.optim.AdamW(params, lr=self.lr, weight_decay=self.weight_decay)
        return opt

    def transfer_batch_to_device(self, batch, device, dataloader_idx=0):
        out = {}
        for k, v in batch.items():
            if isinstance(v, torch.Tensor):
                out[k] = v.to(device)
            else:
                out[k] = v
        return out


def parse_args() -> argparse.Namespace:
    p = argparse.ArgumentParser(description="MatterChat 新性质问答微调")
    p.add_argument("--pkl", required=True, help="含 structure + 性质标签的 pkl")
    p.add_argument(
        "--properties",
        nargs="+",
        default=["gibbs_free_energy"],
        help="property_specs.py 中的 key，可多个",
    )
    p.add_argument(
        "--init-ckpt",
        default="./model_weight/model_weights.ckpt",
        help="官方或已有 MatterChat Lightning ckpt",
    )
    p.add_argument("--llm-model", default="./model_weight/Mistral-7B-Instruct-v0.3")
    p.add_argument("--output-dir", default="./output_dir/property_qa_finetune")
    p.add_argument("--batch-size", type=int, default=4)
    p.add_argument("--max-epochs", type=int, default=3)
    p.add_argument("--lr", type=float, default=1e-4)
    p.add_argument("--gpus", type=int, default=1)
    p.add_argument("--num-workers", type=int, default=0)
    p.add_argument("--seed", type=int, default=23)
    return p.parse_args()


def main() -> None:
    args = parse_args()
    os.chdir(_CODE_ROOT)
    set_seed(args.seed)

    for key in args.properties:
        if get_property_spec(key) is None:
            raise SystemExit(f"未注册性质: {key}，请编辑 property_specs.py")

    create_directory(args.output_dir)
    dataset = PropertyQADataset(args.pkl, property_keys=args.properties)
    print(f"训练样本数: {len(dataset)}  性质: {args.properties}")

    loader = DataLoader(
        dataset,
        batch_size=args.batch_size,
        shuffle=True,
        collate_fn=collate_property_qa,
        drop_last=True,
        num_workers=args.num_workers,
    )

    base = Blip2MistralInstruct(
        llm_model=args.llm_model,
        num_query_token=32,
        max_txt_len=512,
        max_output_txt_len=1024,
        qformer_text_input=False,
    )

    module = PropertyQALightningModule.load_from_checkpoint(
        args.init_ckpt,
        model=base,
        lr=args.lr,
        strict=False,
    )
    module.setup_trainable()

    trainer = pl.Trainer(
        max_epochs=args.max_epochs,
        accelerator="gpu" if args.gpus > 0 and torch.cuda.is_available() else "cpu",
        devices=args.gpus if args.gpus > 0 and torch.cuda.is_available() else 1,
        default_root_dir=args.output_dir,
        callbacks=[
            pl.callbacks.ModelCheckpoint(
                dirpath=args.output_dir,
                filename="property-qa-{epoch:02d}-{train_loss:.3f}",
                save_top_k=3,
                monitor="train_loss",
                mode="min",
            )
        ],
        accumulate_grad_batches=4,
        log_every_n_steps=5,
    )
    trainer.fit(module, loader)
    print(f"完成。新 ckpt 在: {args.output_dir}")


if __name__ == "__main__":
    main()
