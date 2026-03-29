from peft import PeftModel
from transformers import AutoModelForCausalLM, AutoTokenizer, AutoConfig
import torch
import argparse


def merge_lora_to_base_model(model_name_or_path, adapter_name_or_path, save_path):

    config = AutoConfig.from_pretrained(model_name_or_path)
    tokenizer = AutoTokenizer.from_pretrained(
        adapter_name_or_path,
        trust_remote_code=True,

        use_fast=False if config.model_type == 'llama' else True
    )
    model = AutoModelForCausalLM.from_pretrained(
        model_name_or_path,
        trust_remote_code=True,
        low_cpu_mem_usage=True,
        torch_dtype=torch.float16,

        device_map={'': 'cpu'}
    )
    model = PeftModel.from_pretrained(model, adapter_name_or_path, device_map={'': 'cpu'})
    model = model.merge_and_unload()

    tokenizer.save_pretrained(save_path)
    model.save_pretrained(save_path)


if __name__ == '__main__':

    parser = argparse.ArgumentParser()
    
    parser.add_argument("--model_name_or_path", type=str, default='1')
    parser.add_argument("--adapter_name_or_path", type=str, default= '2')
    parser.add_argument("--save_path", type=str, default= '3')
    
    args = parser.parse_args()
    
    merge_lora_to_base_model(model_name_or_path=args.model_name_or_path,
                             adapter_name_or_path=args.adapter_name_or_path,
                             save_path=args.save_path)



# deepspeed --include=localhost:4,5,6,7 train.py --train_args_file train_args/sft/qlora/qwen1.5-72b-sft-qlora.json