#from transformers import AutoTokenizer
#from typing import Any, Callable, Dict, List, NewType, Optional, Tuple, Union
#import torch
#import os
#import collections
#from PIL import Image, ImageFile
#import argparse
#
#from transformers import AutoTokenizer, GPT2TokenizerFast, ViTImageProcessor, VisionEncoderDecoderModel, BertModel, RobertaModel, BlipForConditionalGeneration, BlipProcessor, CLIPProcessor, AutoProcessor
#
#
#class TrainInputProcess:
#    def __init__(self, 
#                text_model, 
#                text_model_type, 
#                image_model,
#                train_type,
#                dataset_type=None,
#                output_dir=None, 
#                finetune_task=None,
#                pretrain_task=None, 
#                pretrain_output_dir=None,
#                attention_type=None,
#                image_gen_model_type=None,
#                image_gen_text_model=None,
#                data_text_dir=None, 
#                data_image_dir=None, 
#                pretrain_data_text_dir=None, 
#                pretrain_data_image_dir=None):
#        self.text_model = text_model
#        self.text_model_type = text_model_type
#        self.image_model = image_model
#        self.train_type = train_type
#        self.dataset_type = dataset_type
#        self.attention_type = attention_type
#        self.image_gen_model_type = image_gen_model_type
#        self.image_gen_text_model = image_gen_text_model
#        self.output_dir = output_dir
#        self.finetune_task = finetune_task
#        self.pretrain_task = pretrain_task
#        self.pretrain_output_dir = pretrain_output_dir
#        self.pretrain_data_text_dir = pretrain_data_text_dir
#        self.pretrain_data_image_dir = pretrain_data_image_dir
#        self.data_text_dir = data_text_dir
#        self.data_image_dir = data_image_dir
#
#        self.dataset_types = ['train','dev','test']
#        self.text_type = '.txt'
#        self.data_dict = dict()
#        self.input = dict()
#        self.pretrain_input= None
#        if self.text_model_type == 'bert':
#            self.tokenizer = AutoTokenizer.from_pretrained(self.text_model)
#            self.tokenizer.add_special_tokens({'pad_token': '[PAD]'})
#        elif self.text_model_type == 'roberta':
#            self.tokenizer = AutoTokenizer.from_pretrained(self.text_model, add_prefix_space=True)
#
#        self.image_process = ViTImageProcessor.from_pretrained(self.image_model)
#        # 新增：用于图像描述编码的参数（与文本保持一致）
#        self.caption_max_length = 60  # 与sentence处理保持一致
#
#
#    def generate_input(self):
#        if self.train_type == 0:
#            #  pre process
#            self.get_text_dataset()
#            if self.finetune_task == 'im2t':
#                self.generate_im2t_input()
#            elif self.finetune_task in ('clipc', 'dualc'):
#                self.generate_dualc_input()
#            else:
#                os.error("No matched task！")
#                exit()
#        elif self.train_type == 1:
#            if self.pretrain_task == "mlm":
#                self.generate_mlm_input()
#            else:
#                os.error("No matched task！")
#                exit()
#    
#    def generate_output_file(self, file_type=0):
#        file_name = 'input.pt'
#        # fine-tune input.pt
#        if file_type == 0:
#            inputs_dir = None
#            if self.finetune_task == 'im2t':
#                inputs_dir = os.path.join(self.output_dir,self.finetune_task, self.image_gen_model_type, self.attention_type, self.text_model_type, self.dataset_type)
#            elif self.finetune_task in ('clipc','dualc'):
#                inputs_dir = os.path.join(self.output_dir,self.finetune_task, self.dataset_type)
#            if not os.path.exists(inputs_dir):
#                os.makedirs(inputs_dir)
#            inputs_path = os.path.join(inputs_dir, file_name)
#            torch.save(self.input, inputs_path)
#        # pretrain input.pt
#        elif file_type == 1:
#            inputs_dir = os.path.join(self.pretrain_output_dir, self.pretrain_task)
#            if not os.path.exists(inputs_dir):
#                os.mkdir(inputs_dir)
#            pretrain_inputs_path = os.path.join(inputs_dir, file_name)
#            torch.save(self.pretrain_input, pretrain_inputs_path)
#            
#
#    def torch_mask_tokens(self, inputs: Any, special_tokens_mask: Optional[Any] = None) -> Tuple[Any, Any]:
#        """
#        Prepare masked tokens inputs/labels for masked language modeling: 80% MASK, 10% random, 10% original.
#        """
#        labels = inputs.clone()
#        # We sample a few tokens in each sequence for MLM training (with probability `self.mlm_probability`)
#        mlm_probability=0.15
#        probability_matrix = torch.full(labels.shape, mlm_probability)
#        if special_tokens_mask is None:
#            special_tokens_mask = [
#                self.tokenizer.get_special_tokens_mask(val, already_has_special_tokens=True) for val in labels.tolist()
#            ]
#            special_tokens_mask = torch.tensor(special_tokens_mask, dtype=torch.bool)
#        else:
#            special_tokens_mask = special_tokens_mask.bool()
#
#        probability_matrix.masked_fill_(special_tokens_mask, value=0.0)
#        masked_indices = torch.bernoulli(probability_matrix).bool()
#        labels[~masked_indices] = -100  # We only compute loss on masked tokens
#
#        # 80% of the time, we replace masked input tokens with tokenizer.mask_token ([MASK])
#        indices_replaced = torch.bernoulli(torch.full(labels.shape, 0.8)).bool() & masked_indices
#        inputs[indices_replaced] = self.tokenizer.convert_tokens_to_ids(self.tokenizer.mask_token)
#
#        # 10% of the time, we replace masked input tokens with random word
#        indices_random = torch.bernoulli(torch.full(labels.shape, 0.5)).bool() & masked_indices & ~indices_replaced
#        random_words = torch.randint(len(self.tokenizer), labels.shape, dtype=torch.long)
#        inputs[indices_random] = random_words[indices_random]
#
#        # The rest of the time (10% of the time) we keep the masked input tokens unchanged
#        return inputs, labels
#
#    def generate_mlm_input(self):
#        sentence_l = []
#        images = []
#        ImageFile.LOAD_TRUNCATED_IMAGES = True
#        for text_no in range(2499,22892):
#            if text_no in {3151,3910,5995}:
#                continue
#            text_file_path = os.path.join(self.pre_train_data_text_dir,str(text_no)+".txt")
#            if os.path.exists(text_file_path):
#                with open(text_file_path,'r',encoding="utf-8") as f:
#                    sentence_l.append(f.readline().split())
#            image_file_path = os.path.join(self.pre_train_data_text_dir,str(text_no)+".jpg")
#            if os.path.exists(image_file_path):
#                image = Image.open(image_file_path)
#                image = image.convert('RGB')
#                images.append(image)
#
#        inputs = self.tokenizer(sentence_l, truncation=True, is_split_into_words=True,
#                                     padding='max_length', max_length=60, return_tensors='pt')
#        image_inputs=self.feature_extractor(images, return_tensors="pt")
#        inputs["input_ids"],labels = self.torch_mask_tokens(inputs["input_ids"])
#        inputs["pixel_values"] = image_inputs["pixel_values"]
#        inputs["attention_mask"] = torch.cat((inputs["attention_mask"], torch.ones(len(sentence_l), 197)), 1)
#        inputs["labels"] = torch.cat((labels,torch.ones(len(sentence_l),197)*(-100)),1).long()
#        self.pretrain_input = inputs
#
#    # process fine-tune text
#    # process_label: False-- 5 class; True-- 7 class.
#    def get_text_dataset(self, process_label=False):
#        for dataset_type in self.dataset_types:
#            data_file_name = dataset_type + self.text_type
#            text_path = os.path.join(self.data_text_dir, data_file_name)
#            sentence_d = collections.defaultdict(list)
#            sentence_l = []
#            image_l = []  # 存储图像路径
#            image_caption_l = []  # 新增：存储图像描述
#            label_l = []
#            pair_l = []
#            with open(text_path,'r',encoding="utf-8") as f:
#                while True:
#                    # 读取原文本sentence
#                    text = f.readline().rstrip('\n').split()
#                    if text == []:
#                        break
#                    # 读取aspect
#                    aspect = f.readline().rstrip('\n').split()
#                    # 读取情感标签
#                    sentiment = f.readline().rstrip('\n')
#                    # 读取图像路径和描述（新格式处理）
#                    image_line = f.readline().rstrip('\n')
#                    # 分割图像路径和描述（通过######）
#                    image_path, image_caption = image_line.split('######')
#                    # 处理原文本中的$T$替换
#                    start_pos = text.index("$T$")
#                    end_pos = start_pos + len(aspect) - 1
#                    text = text[:start_pos] + aspect + text[start_pos+1:]
#                    # 存储数据（包含图像描述）
#                    sentence_d[" ".join(text)].append((start_pos, end_pos, sentiment, image_path, image_caption))
#                # 整理数据
#                for key, value in sentence_d.items():
#                    text = key.split()
#                    sentence_l.append(text)
#                    n_key = len(text)
#                    s_label = [0] * n_key
#                    s_pair = []
#                    # 提取图像路径和描述
#                    image_l.append(value[0][3])
#                    image_caption_l.append(value[0][4].split())  # 图像描述按词分割
#                    # 处理标签
#                    for vv in value:
#                        v_sentiment = int(vv[2]) + 1
#                        if process_label:
#                            s_label[vv[0]] = v_sentiment + 1
#                        else:
#                            s_label[vv[0]] = v_sentiment + 2
#                        for i in range(vv[0]+1, vv[1] + 1):
#                            if process_label:
#                                s_label[i] = v_sentiment + 4
#                            else:
#                                s_label[i] = 1
#                        s_pair.append((str(vv[0])+"-"+str(vv[1]), v_sentiment))
#                    label_l.append(s_label)
#                    pair_l.append(s_pair)
#                # 存储到数据字典（包含图像描述列表）
#                self.data_dict[dataset_type] = (sentence_l, image_l, image_caption_l, label_l, pair_l)
#
#    def generate_im2t_input(self):
#        # mac gpu
#        device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
#        batch_size = 8
#        # VisionEncoderDecoder
#        if self.image_gen_model_type == 'ved':
#            model = VisionEncoderDecoderModel.from_pretrained(self.image_gen_text_model).to(device)
#            tokenizer = GPT2TokenizerFast.from_pretrained(self.image_gen_text_model)
#            image_processor = ViTImageProcessor.from_pretrained(self.image_gen_text_model)
#        elif self.image_gen_model_type == 'blip':
#            model = BlipForConditionalGeneration.from_pretrained(self.image_gen_text_model).to(device)
#            processor = BlipProcessor.from_pretrained(self.image_gen_text_model)
#
#        for dataset_type in self.dataset_types:
#            # 从数据字典获取包含图像描述的数据
#            sentence_l, image_l, image_caption_l, label_l, pair_l = self.data_dict[dataset_type]
#            # 加载图像
#            images = []
#            for image_path in image_l:
#                image_file_path = os.path.join(self.data_image_dir, image_path)
#                image = Image.open(image_file_path)
#                image = image.convert('RGB')
#                images.append(image)
#            images_n = len(images)
#            generated_input_ids_l = None
#            generated_sentence_l = []
#            # 生成图像描述（如果需要）
#            for i in range(0, images_n, batch_size):
#                i_end = i + batch_size
#                if i_end > images_n:
#                    i_end = images_n
#                print('\r[ %d / %d]' % (i, images_n), end='')
#
#                generated_text_l = []
#                if self.image_gen_model_type == 'ved':
#                    pixel_values = image_processor(images[i:i_end], return_tensors="pt").pixel_values.to(device)
#                    generated_ids = model.generate(pixel_values, max_new_tokens=60)
#                    generated_text = tokenizer.batch_decode(generated_ids, skip_special_tokens=True)
#                    generated_text_l = [generated_text_i.split() for generated_text_i in generated_text]
#                elif self.image_gen_model_type == 'blip':
#                    pixel_values = processor(images[i:i_end], return_tensors="pt").pixel_values.to(device)
#                    generated_ids = model.generate(pixel_values, max_new_tokens=30)
#                    for generated_id in generated_ids:
#                        generated_text = processor.decode(generated_id, skip_special_tokens=True)
#                        generated_text_l.append(generated_text.split())
#                if self.attention_type == 'cross':
#                    generated_input_ids = self.tokenizer(generated_text_l, truncation=True, is_split_into_words=True,
#                                                     padding='max_length', max_length=60, return_tensors='pt')["input_ids"]
#                    if generated_input_ids_l is None:
#                        generated_input_ids_l = generated_input_ids
#                    else:
#                        generated_input_ids_l = torch.cat((generated_input_ids_l, generated_input_ids), 0)
#                elif self.attention_type == 'self':
#                    generated_sentence_l += generated_text_l
#
#            # 处理原文本编码
#            tokenized_inputs = None
#            new_sentence_l = []
#            if self.attention_type == 'cross':
#                tokenized_inputs = self.tokenizer(sentence_l, truncation=True, is_split_into_words=True,
#                                         padding='max_length', max_length=60, return_tensors='pt')
#            elif self.attention_type == 'self':
#                for i, sentence in enumerate(sentence_l):
#                    new_sentence_l.append(sentence + ['[sep]'] + generated_sentence_l[i])
#                tokenized_inputs = self.tokenizer(new_sentence_l, truncation=True, is_split_into_words=True,
#                                                  padding='max_length', max_length=90, return_tensors='pt')
#
#            # 新增：对图像描述进行编码（与原文本处理方式一致）
#            image_caption_inputs = self.tokenizer(
#                image_caption_l, 
#                truncation=True, 
#                is_split_into_words=True,
#                padding='max_length', 
#                max_length=self.caption_max_length, 
#                return_tensors='pt'
#            )
#
#            # 处理标签
#            text_labels = []
#            cross_labels = []
#            for i, label in enumerate(label_l):
#                word_ids = tokenized_inputs.word_ids(batch_index=i)
#                label_ids = []
#                cross_label_ids = []
#                label_n = len(label)
#                pre_word_idx = None
#                for word_idx in word_ids:
#                    if word_idx is None or word_idx >= label_n:
#                        if self.attention_type == 'cross':
#                            label_ids.append(-100)
#                            cross_label_ids.append(0)
#                        elif self.attention_type == 'self':
#                            label_ids.append(0)
#                    else:
#                        if pre_word_idx != word_idx:
#                            label_ids.append(label[word_idx])
#                            if self.attention_type == 'cross':
#                                cross_label_ids.append(label[word_idx])
#                        else:
#                            if self.attention_type == 'cross':
#                                label_ids.append(-100)
#                                cross_label_ids.append(0)
#                            elif self.attention_type == 'self':
#                                label_ids.append(0)
#                    pre_word_idx = word_idx
#                cross_labels.append(cross_label_ids)
#                text_labels.append(label_ids)
#
#            # 组装输入数据（包含图像描述编码）
#            tokenized_inputs["labels"] = torch.tensor(text_labels)
#            tokenized_inputs["pairs"] = pair_l
#            # 新增：添加图像描述的编码结果
#            tokenized_inputs["image_caption_input_ids"] = image_caption_inputs["input_ids"]
#            tokenized_inputs["image_caption_attention_mask"] = image_caption_inputs["attention_mask"]
#            
#            if self.attention_type == 'cross':
#                tokenized_inputs["cross_labels"] = torch.tensor(cross_labels)
#                tokenized_inputs["generated_input_ids"] = generated_input_ids_l
#            self.input[dataset_type] = tokenized_inputs
#
#    def generate_dualc_input(self):
#        for dataset_type in self.dataset_types:
#            # 从数据字典获取包含图像描述的数据
#            sentence_l, image_l, image_caption_l, label_l, pair_l = self.data_dict[dataset_type]
#            # 加载图像
#            images = []
#            for image_path in image_l:
#                image_file_path = os.path.join(self.data_image_dir, image_path)
#                image = Image.open(image_file_path)
#                image = image.convert('RGB')
#                images.append(image)
#
#            processor = AutoProcessor.from_pretrained(self.image_model)
#            if self.finetune_task == 'clipc':
#                clip_tokenizer = AutoTokenizer.from_pretrained(self.image_model)
#            pixel_values = processor(images=images, return_tensors="pt")["pixel_values"]
#            new_sentence_l = []
#            for sentence in sentence_l:
#                new_sentence_l.append(" ".join(sentence))
#            if self.finetune_task == 'clipc':
#                clip_tokenized_inputs = clip_tokenizer(new_sentence_l, truncation=True, padding='max_length', max_length=60, return_tensors='pt')
#            # 原文本编码
#            tokenized_inputs = self.tokenizer(sentence_l, truncation=True, is_split_into_words=True, padding='max_length', max_length=60, return_tensors='pt')
#            
#            # 新增：对图像描述进行编码
#            image_caption_inputs = self.tokenizer(
#                image_caption_l,
#                truncation=True,
#                is_split_into_words=True,
#                padding='max_length',
#                max_length=60,
#                return_tensors='pt'
#            )
#
#            # 处理标签
#            text_labels = []
#            cross_labels = []
#            for i, label in enumerate(label_l):
#                word_ids = tokenized_inputs.word_ids(batch_index=i)
#                label_ids = []
#                cross_label_ids = []
#                label_n = len(label)
#                pre_word_idx = None
#                for word_idx in word_ids:
#                    if word_idx is None or word_idx >= label_n:
#                        label_ids.append(-100)
#                        cross_label_ids.append(0)
#                    else:
#                        if pre_word_idx != word_idx:
#                            label_ids.append(label[word_idx])
#                            cross_label_ids.append(label[word_idx])
#                        else:
#                            label_ids.append(-100)
#                            cross_label_ids.append(0)
#                    pre_word_idx = word_idx
#                cross_labels.append(cross_label_ids)
#                text_labels.append(label_ids)
#
#            # 组装输入数据（包含图像描述编码）
#            tokenized_inputs["labels"] = torch.tensor(text_labels)
#            tokenized_inputs["pairs"] = pair_l
#            tokenized_inputs["cross_labels"] = torch.tensor(cross_labels)
#            tokenized_inputs["pixel_values"] = pixel_values
#            # 新增：添加图像描述的编码结果
#            tokenized_inputs["image_caption_input_ids"] = image_caption_inputs["input_ids"]
#            tokenized_inputs["image_caption_attention_mask"] = image_caption_inputs["attention_mask"]
#            
#            if self.finetune_task == 'clipc':
#                tokenized_inputs["clip_input_ids"] = clip_tokenized_inputs["input_ids"]
#            self.input[dataset_type] = tokenized_inputs
#
#
#def main():
#    parser = argparse.ArgumentParser()
#    # twitter 2015 or 2017
#    parser.add_argument('--dataset_type', type=str, default='2015', nargs='?', help='display an string')
#    # text model: roberta, bert, albert, electra
#    parser.add_argument('--text_model_type', type=str, default='roberta', nargs='?', help='display an string')
#    # image model: vit
#    parser.add_argument('--image_model_type', type=str, default='vit', nargs='?', help='display an string')
#
#    # train type: 0-finetune 1-pretrain
#    parser.add_argument('--train_type', type=int, default=0, nargs='?', help='display an int')
#    # dualc: two-stream co-attention;
#    parser.add_argument('--finetune_task', type=str, default='dualc', nargs='?',help='display an string')
#
#    # image captioning for MABSA
#    parser.add_argument('--attention_type', type=str, default=None, nargs='?', help='display an string')
#    parser.add_argument('--image_gen_model_type', type=str, default=None, nargs='?', help='display an string')
#    parser.add_argument('--image_gen_text_model', type=str, default=None, nargs='?', help='display an string')
#
#    # inputs output dir
#    parser.add_argument('--output_dir', type=str, default='/workspace/DTCA-main/datasets/finetune', nargs='?', help='display an string')
#
#    # used in pretraining tasks
#    parser.add_argument('--pretrain_task', type=str, default='mlm', nargs='?')
#    parser.add_argument('--pretrain_output_dir', type=str, default='/workspace/DTCA-main/datasets/pretrain', nargs='?', help='display an string')
#    parser.add_argument('--pretrain_data_text_dir', type=str, default='datasets/MVSA/data', nargs='?', help='display an string')
#    parser.add_argument('--pretrain_data_image_dir', type=str, default='datasets/MVSA/data', nargs='?', help='display an string')
#
#    args = parser.parse_args()
#
#    dataset_type = args.dataset_type
#    text_model_type = args.text_model_type
#    image_model_type = args.image_model_type
#
#    train_type = args.train_type
#    finetune_task = args.finetune_task
#
#    attention_type = args.attention_type
#    image_gen_model_type = args.image_gen_model_type
#    image_gen_text_model = args.image_gen_text_model
#
#    output_dir = args.output_dir
#
#    pretrain_task = args.pretrain_task
#    pretrain_output_dir = args.pretrain_output_dir
#    pretrain_data_text_dir = args.pretrain_data_text_dir
#    pretrain_data_image_dir = args.pretrain_data_image_dir
#
#
#    if text_model_type == 'bert':
#        text_model = '/workspace/DTCA-main/models/bert-base-uncased'
#    elif text_model_type == 'roberta':
#        text_model = '/workspace/DTCA-main/models/roberta-base'
#
#    if image_model_type == 'vit':
#        image_model = '/workspace/DTCA-main/models/vit'
#
#
#    if finetune_task == 'im2t':
#        attention_type = 'cross'
#        image_gen_model_type = 'ved'
#        if image_gen_model_type == 'ved':
#            image_gen_text_model = '/workspace/DTCA-main/models/vit-gpt2-image-captioning'
#        elif image_gen_model_type == 'blip':
#            image_gen_text_model = '/workspace/DTCA-main/models/blip-image-captioning-base'
#    elif finetune_task == 'clipc':
#        image_model = '/workspace/DTCA-main/models/clip-vit-base-patch32'
#
#    data_text_dir = None
#    data_image_dir = None
#    if dataset_type == '2015':
#        data_text_dir = '/workspace/DTCA-main/datasets/twitter2015'
#        data_image_dir = '/workspace/DTCA-main/datasets/images/twitter2015_images'
#    elif dataset_type == '2017':
#        data_text_dir = '/workspace/DTCA-main/datasets/twitter2017'
#        data_image_dir = '/workspace/DTCA-main/datasets/images/twitter2017_images'
#
#
#    trainInputProcess = TrainInputProcess(text_model,
#                                  text_model_type,
#                                  image_model,
#                                  train_type,
#                                  dataset_type,
#                                  finetune_task=finetune_task,
#                                  pretrain_task=pretrain_task,
#                                  pretrain_output_dir=pretrain_output_dir,
#                                  attention_type=attention_type,
#                                  image_gen_model_type = image_gen_model_type,
#                                  output_dir=output_dir,
#                                  image_gen_text_model=image_gen_text_model,
#                                  data_text_dir=data_text_dir,
#                                  data_image_dir=data_image_dir,
#                                  pretrain_data_text_dir=pretrain_data_text_dir,
#                                  pretrain_data_image_dir=pretrain_data_image_dir)
#    trainInputProcess.generate_input()
#    trainInputProcess.generate_output_file()
#
#
#if __name__ == '__main__':
#    main()
#
#
#
#
#




import torch.nn as nn
import torch
import torch.nn as nn
import torch.nn.functional as F
from torchcrf import CRF
from torch.nn import CrossEntropyLoss
import torchvision
import numpy as np
import os
from transformers import RobertaModel,BertModel,AlbertModel,ElectraModel,ViTModel,SwinModel,DeiTModel,ConvNextModel
from torch_geometric.nn import GCNConv
from torch_geometric.data import Data, Batch

class TextGCN(nn.Module):
    """
    输入: (B, L, hidden) + attention_mask
    输出: (B, L, hidden)  维度不变，仅做关系增强
    """
    def __init__(self, hidden_dim, num_layers=2, dropout=0.3):
        super().__init__()
        self.layers = nn.ModuleList(
            [GCNConv(hidden_dim, hidden_dim) for _ in range(num_layers)]
        )
        self.dropout = nn.Dropout(dropout)

    def build_graph(self, x, attn_mask):
        B, L, H = x.size()
        device = x.device
        batch_data = []
        for b in range(B):
            valid = attn_mask[b].bool()
            n = valid.sum()
            node_feat = x[b][valid]                      # [n, H]
            # 全连接无向边
            edge_idx = torch.combinations(torch.arange(n, device=device), 2).T
            edge_idx = torch.cat([edge_idx, edge_idx.flip(0)], dim=1)
            batch_data.append(Data(x=node_feat, edge_index=edge_idx))
        return Batch.from_data_list(batch_data)

    def forward(self, hidden, mask):
        B, L, H = hidden.size()
        device = hidden.device
        batch = self.build_graph(hidden, mask)
        x = batch.x
        for gcn in self.layers:
            x = torch.relu(gcn(x, batch.edge_index))
            x = self.dropout(x)
        # 还原 batch 形状
        ptr = batch.ptr.cpu()
        out = torch.zeros(B, L, H, device=device)
        for b in range(B):
            s, e = ptr[b], ptr[b+1]
            l = mask[b].sum().item()
            out[b, :l] = x[s:e]
        return out
#class GraphConvolution(nn.Module):
#    """
#    Simple GCN layer, similar to https://arxiv.org/abs/1609.02907
#    """
#    def __init__(self, in_features, out_features, bias=True):
#        super(GraphConvolution, self).__init__()
#        self.in_features = in_features
#        self.out_features = out_features
#        self.use_bias = bias
#        self.weight = nn.Parameter(torch.FloatTensor(in_features, out_features))
#        if bias:
#            self.bias = nn.Parameter(torch.FloatTensor(out_features))
#        else:
#            self.register_parameter('bias', None)
#        self.reset_parameters()
#
#    def reset_parameters(self):
#        init.kaiming_uniform_(self.weight)
#        if self.use_bias:
#            init.zeros_(self.bias)
#    
#    def forward(self, text, adj, attention_mask):
#        text = text.to(torch.float32)
#        hidden = torch.matmul(text, self.weight)
#        denom = torch.sum(adj, dim=-1, keepdim=True) + 1
#        output = torch.matmul(adj, hidden) / denom
#        if self.bias is not None:
#            output = output + self.bias
#        output = torch.einsum('ijk,ij->ijk', output, attention_mask)
#        return output
#
#
#class GCN(nn.Module):
#    def __init__(self, nfeat, nhid, nclass, dropout=0, alpha=0.7):
#        super(GCN, self).__init__()
#        self.gc1 = GraphConvolution(nfeat, nhid)
#        self.gc2 = GraphConvolution(nhid, nclass)
#        self.dropout = dropout
#        # self.leakyrelu = nn.LeakyReLU(alpha)
#
#    def forward(self, x, adj, attention_mask):
#        # version1 (initial)
#        x = F.relu(self.gc1(x, adj, attention_mask))
#        x = torch.einsum('ijk,ij->ijk', x, attention_mask)
#        x = F.dropout(x, self.dropout, training=self.training)
#        x = F.relu(self.gc2(x, adj, attention_mask))
#        x = torch.einsum('ijk,ij->ijk', x, attention_mask)
#
#        # # version2 ffvfvff
#        # x = self.leakyrelu(self.gc1(x, adj, attention_mask))
#        # x = torch.einsum('ijk,ij->ijk', x, attention_mask)
#        # x = F.dropout(x, self.dropout, training=self.training)
#        # x = self.leakyrelu(self.gc2(x, adj, attention_mask))
#        # x = torch.einsum('ijk,ij->ijk', x, attention_mask)
#        return x
class DTCAModel(nn.Module):
    def __init__(self,config1,config2,text_num_labels,alpha,beta,text_model_name="roberta",image_model_name='vit'):
        super().__init__()
        if text_model_name == 'roberta':
            self.roberta = RobertaModel(config1,add_pooling_layer=False)
        elif text_model_name == 'bert':
            self.bert = BertModel(config1, add_pooling_layer=False)
        elif text_model_name == 'albert':
            self.albert = AlbertModel(config1, add_pooling_layer=False)
        elif text_model_name == 'electra':
            self.electra = ElectraModel(config1)
        if image_model_name == 'vit':
            self.vit = ViTModel(config2)
        elif image_model_name == 'swin':
            self.swin = SwinModel(config2)
        elif image_model_name == 'deit':
            self.deit = DeiTModel(config2)
        elif image_model_name == 'convnext':
            self.convnext = ConvNextModel(config2)
        self.alpha = alpha
        self.beta = beta
        self.text_model_name=text_model_name
        self.image_model_name=image_model_name
        self.config1 = config1
        self.config2 = config2
        self.text_num_labels = text_num_labels
        self.image_text_cross = MultiHeadAttention(8,config1.hidden_size,config1.hidden_size,config1.hidden_size)
        self.dropout = nn.Dropout(config1.hidden_dropout_prob)
        self.loss_fct = CrossEntropyLoss()
        self.classifier1 = nn.Linear(config1.hidden_size, self.text_num_labels)
        self.classifier0= nn.Linear(config1.hidden_size,self.text_num_labels)
        self.linear0= nn.Linear(config1.hidden_size*2,config1.hidden_size)
        self.CRF = CRF(self.text_num_labels,batch_first=True)
        self.text_gcn = TextGCN(config1.hidden_size, num_layers=2)
    def forward(self,
                input_ids=None,
                attention_mask=None,
                token_type_ids=None,
                position_ids=None,
                pixel_values=None,
                inputs_embeds=None,
                labels=None,
                output_attentions=None,
                output_hidden_states=None,
                image_labels=None,
                head_mask=None,
                cross_labels=None,
                return_dict=None,
                image_desc_input_ids=None,
                image_desc_attention_mask=None):
        return_dict = return_dict if return_dict is not None else self.config1.use_return_dict
        if self.text_model_name == 'bert':
            text_outputs = self.bert(input_ids,
                attention_mask=attention_mask,
                token_type_ids=token_type_ids,
                position_ids=position_ids,
                head_mask=head_mask,
                inputs_embeds=inputs_embeds,
                output_attentions=output_attentions,
                output_hidden_states=output_hidden_states,
                return_dict=return_dict)
        elif self.text_model_name == 'roberta':
            text_outputs = self.roberta(input_ids,
                                        attention_mask=attention_mask,
                                        token_type_ids=token_type_ids,
                                        position_ids=position_ids,
                                        head_mask=head_mask,
                                        inputs_embeds=inputs_embeds,
                                        output_attentions=output_attentions,
                                        output_hidden_states=output_hidden_states,
                                        return_dict=return_dict)
            text_desc_outputs = self.roberta(input_ids=image_desc_input_ids,
                                        attention_mask=image_desc_attention_mask,
                                        token_type_ids=token_type_ids,
                                        position_ids=position_ids,
                                        head_mask=head_mask,
                                        inputs_embeds=inputs_embeds,
                                        output_attentions=output_attentions,
                                        output_hidden_states=output_hidden_states,
                                        return_dict=return_dict)
        elif self.text_model_name == 'albert':
            text_outputs = self.albert(input_ids,
                                        attention_mask=attention_mask,
                                        token_type_ids=token_type_ids,
                                        position_ids=position_ids,
                                        head_mask=head_mask,
                                        inputs_embeds=inputs_embeds,
                                        output_attentions=output_attentions,
                                        output_hidden_states=output_hidden_states,
                                        return_dict=return_dict)
        elif self.text_model_name == 'electra':
            text_outputs = self.electra(input_ids,
                                        attention_mask=attention_mask,
                                        token_type_ids=token_type_ids,
                                        position_ids=position_ids,
                                        head_mask=head_mask,
                                        inputs_embeds=inputs_embeds,
                                        output_attentions=output_attentions,
                                        output_hidden_states=output_hidden_states,
                                        return_dict=return_dict)
        else:
            text_outputs=None
        if self.image_model_name == 'vit':
            image_outputs = self.vit(pixel_values,head_mask=head_mask)
        elif self.image_model_name == 'swin':
            image_outputs = self.swin(pixel_values,head_mask=head_mask)
        elif self.image_model_name == 'deit':
            image_outputs = self.deit(pixel_values,head_mask=head_mask)
        elif self.image_model_name == 'convnext':
            image_outputs = self.convnext(pixel_values)
        else:
            image_outputs=None

        text_last_hidden_states = text_outputs["last_hidden_state"]
        text_gcn_hidden_states = self.text_gcn(text_last_hidden_states, attention_mask)
        image_last_hidden_states = image_outputs["last_hidden_state"]
        text_gcn_cross_attention, _ = self.image_text_cross(text_last_hidden_states, text_gcn_hidden_states,
                                                              text_gcn_hidden_states)
        text_desc_last_hidden_states=text_desc_outputs["last_hidden_state"]
        # cross_crf_loss
        image_text_cross_attention, _ = self.image_text_cross(text_last_hidden_states, image_last_hidden_states,
                                                              image_last_hidden_states)
        text_image_cross_attention, _ = self.image_text_cross(image_last_hidden_states, text_last_hidden_states,
                                                              text_last_hidden_states)
        text_image1_cross_attention, _ = self.image_text_cross(text_last_hidden_states, text_image_cross_attention,
                                                              text_image_cross_attention)                                                              
        desc_text_cross_attention, _ = self.image_text_cross(text_desc_last_hidden_states, text_last_hidden_states,
                                                              text_last_hidden_states)
        text_desc_cross_attention, _ = self.image_text_cross(text_last_hidden_states, desc_text_cross_attention,
                                                              desc_text_cross_attention)
        desc_image_cross_attention, _ = self.image_text_cross(text_desc_last_hidden_states, image_last_hidden_states,
                                                              image_last_hidden_states)
#        print(text_desc_cross_attention.shape)                                                      
        zong=torch.concat([text_image1_cross_attention,text_desc_cross_attention],dim=2)
        zong=self.linear0(zong) 
                                               
        cross_logits = self.classifier0(zong)
        mask = (labels != -100)
        mask[:,0] = 1
        # print(cross_logits.shape, cross_labels.shape)
        cross_crf_loss =  -self.CRF(cross_logits,cross_labels,mask=mask) / 10

        # word patch align
        batch_size, image_len, _ = image_last_hidden_states.shape
        _,text_len,_ = text_last_hidden_states.shape
        text_pad = (attention_mask == 1).clone().detach()
        image_pad = torch.zeros(batch_size, image_len,dtype=torch.bool, device=attention_mask.device)
        ot_dist =  optimal_transport_dist(text_last_hidden_states,image_last_hidden_states,text_pad,image_pad)
        word_region_align_loss = ot_dist.mean()

        # text_loss
        sequence_output1 = self.dropout(text_last_hidden_states)
#        print(sequence_output1.shape)
        text_token_logits = self.classifier1(sequence_output1)

        # word_region_align_loss = ot_dist.masked_select(targets == 0)
        # getTextLoss: CrossEntropy
        text_loss = self.loss_fct(text_token_logits.view(-1, self.text_num_labels), labels.view(-1))
        loss =  cross_crf_loss + self.beta * word_region_align_loss + self.alpha * text_loss
        # loss = text_loss

        # end train
        return {"loss":loss,
            "logits":text_token_logits,
            "cross_logits": cross_logits,
                }




class MultiHeadAttention(nn.Module):
    def __init__(self, n_head, d_model, d_k, d_v, dropout=0.1, dropout2=False, attn_type='softmax'):
        super().__init__()

        self.n_head = n_head
        self.d_k = d_k
        self.d_v = d_v

        self.w_qs = nn.Linear(d_model, n_head * d_k, bias=False)
        self.w_ks = nn.Linear(d_model, n_head * d_k, bias=False)
        self.w_vs = nn.Linear(d_model, n_head * d_v, bias=False)
        nn.init.normal_(self.w_qs.weight, mean=0, std=np.sqrt(2.0 / (d_model + d_k)))
        nn.init.normal_(self.w_ks.weight, mean=0, std=np.sqrt(2.0 / (d_model + d_k)))
        nn.init.normal_(self.w_vs.weight, mean=0, std=np.sqrt(2.0 / (d_model + d_v)))

        if dropout2:
            # self.dropout2 = nn.Dropout(dropout2)
            self.attention = ScaledDotProductAttention(temperature=np.power(d_k, 0.5), attn_type=attn_type,
                                                       dropout=dropout2)
        else:
            self.attention = ScaledDotProductAttention(temperature=np.power(d_k, 0.5), attn_type=attn_type,
                                                       dropout=dropout)

        self.dropout = nn.Dropout(dropout)

        self.layer_norm = nn.LayerNorm(d_model)

        if n_head > 1:
            self.fc = nn.Linear(n_head * d_v, d_model, bias=False)
            nn.init.xavier_normal_(self.fc.weight)

    def forward(self, q, k, v, attn_mask=None, dec_self=False):

        d_k, d_v, n_head = self.d_k, self.d_v, self.n_head

        sz_b, len_q, _ = q.size()
        sz_b, len_k, _ = k.size()
        sz_b, len_v, _ = v.size()

        residual = q

        if hasattr(self, 'dropout2'):
            q = self.dropout2(q)

        q = self.w_qs(q).view(sz_b, len_q, n_head, d_k)
        k = self.w_ks(k).view(sz_b, len_k, n_head, d_k)
        v = self.w_vs(v).view(sz_b, len_v, n_head, d_v)

        q = q.permute(2, 0, 1, 3).contiguous().view(-1, len_q, d_k)  # (n*b) x lq x dk
        k = k.permute(2, 0, 1, 3).contiguous().view(-1, len_k, d_k)  # (n*b) x lk x dk
        v = v.permute(2, 0, 1, 3).contiguous().view(-1, len_v, d_v)  # (n*b) x lv x dv

        if attn_mask is not None:
            attn_mask = attn_mask.repeat(n_head, 1, 1)  # (n*b) x .. x ..

        output, attn = self.attention(q, k, v, attn_mask=attn_mask)

        output = output.view(n_head, sz_b, len_q, d_v)
        output = output.permute(1, 2, 0, 3).contiguous().view(sz_b, len_q, -1)  # b x lq x (n*dv)

        if hasattr(self, 'fc'):
            output = self.fc(output)

        if hasattr(self, 'dropout'):
            output = self.dropout(output)

        if dec_self:
            output = self.layer_norm(output + residual)
        else:
            output = self.layer_norm(output + residual)

        return output, attn


class ScaledDotProductAttention(nn.Module):
    def __init__(self, temperature, dropout=0.1, attn_type='softmax'):
        super().__init__()
        self.temperature = temperature
        self.dropout = nn.Dropout(dropout)
        if attn_type == 'softmax':
            self.attn_type = nn.Softmax(dim=2)
            # self.softmax = BottleSoftmax()
        else:
            self.attn_type = nn.Sigmoid()

    def forward(self, q, k, v, attn_mask=None, stop_sig=False):
        attn = torch.bmm(q, k.transpose(1, 2))
        attn = attn / self.temperature

        if attn_mask is not None:
            # attn = attn.masked_fill(attn_mask, -np.inf)
            attn = attn.masked_fill(attn_mask, -1e6)

        if stop_sig:
            print('**')
            stop()

        attn = self.attn_type(attn)
        attn = self.dropout(attn)
        output = torch.bmm(attn, v)

        return output, attn


def position_encoding_init(n_position, d_pos_vec):
    ''' Init the sinusoid position encoding table '''

    # keep dim 0 for padding token position encoding zero vector
    position_enc = np.array([
        [pos / np.power(10000, 2 * (j // 2) / d_pos_vec) for j in range(d_pos_vec)]
        if pos != 0 else np.zeros(d_pos_vec) for pos in range(n_position)])

    position_enc[1:, 0::2] = np.sin(position_enc[1:, 0::2])  # dim 2i
    position_enc[1:, 1::2] = np.cos(position_enc[1:, 1::2])  # dim 2i+1
    return torch.from_numpy(position_enc).type(torch.FloatTensor)


def distant_cross_entropy(logits, positions, mask=None):
    '''
    :param logits: [N, L]
    :param positions: [N, L]
    :param mask: [N]
    '''
    log_softmax = nn.LogSoftmax(dim=-1)
    log_probs = log_softmax(logits)
    if mask is not None:
        loss = -1 * torch.mean(torch.sum(positions.to(dtype=log_probs.dtype) * log_probs, dim=-1) /
                               (torch.sum(positions.to(dtype=log_probs.dtype), dim=-1) + mask.to(dtype=log_probs.dtype)))
    else:
        loss = -1 * torch.mean(torch.sum(positions.to(dtype=log_probs.dtype) * log_probs, dim=-1) /
                               torch.sum(positions.to(dtype=log_probs.dtype), dim=-1))
    return loss



def cost_matrix_cosine(x, y, eps=1e-5):
    """ Compute cosine distnace across every pairs of x, y (batched)
    [B, L_x, D] [B, L_y, D] -> [B, Lx, Ly]"""
    assert x.dim() == y.dim()
    assert x.size(0) == y.size(0)
    assert x.size(2) == y.size(2)
    x_norm = F.normalize(x, p=2, dim=-1, eps=eps)
    y_norm = F.normalize(y, p=2, dim=-1, eps=eps)
    cosine_sim = x_norm.matmul(y_norm.transpose(1, 2))
    cosine_dist = 1 - cosine_sim
    return cosine_dist


def trace(x):
    """ compute trace of input tensor (batched) """
    b, m, n = x.size()
    assert m == n
    mask = torch.eye(n, dtype=torch.bool, device=x.device
                     ).unsqueeze(0).expand_as(x)
    trace = x.masked_select(mask).contiguous().view(
        b, n).sum(dim=-1, keepdim=False)
    return trace


@torch.no_grad()
def ipot(C, x_len, x_pad, y_len, y_pad, joint_pad, beta, iteration, k):
    """ [B, M, N], [B], [B, M], [B], [B, N], [B, M, N]"""
    b, m, n = C.size()
    sigma = torch.ones(b, m, dtype=C.dtype, device=C.device
                       ) / x_len.unsqueeze(1)
    T = torch.ones(b, n, m, dtype=C.dtype, device=C.device)
    A = torch.exp(-C.transpose(1, 2)/beta)

    # mask padded positions
    sigma.masked_fill_(x_pad, 0)
    joint_pad = joint_pad.transpose(1, 2)
    T.masked_fill_(joint_pad, 0)
    A.masked_fill_(joint_pad, 0)

    # broadcastable lengths
    x_len = x_len.unsqueeze(1).unsqueeze(2)
    y_len = y_len.unsqueeze(1).unsqueeze(2)

    # mask to zero out padding in delta and sigma
    x_mask = (x_pad.to(C.dtype) * 1e4).unsqueeze(1)
    y_mask = (y_pad.to(C.dtype) * 1e4).unsqueeze(1)

    for _ in range(iteration):
        Q = A * T  # bs * n * m
        sigma = sigma.view(b, m, 1)
        for _ in range(k):
            delta = 1 / (y_len * Q.matmul(sigma).view(b, 1, n) + y_mask)
            sigma = 1 / (x_len * delta.matmul(Q) + x_mask)
        T = delta.view(b, n, 1) * Q * sigma
    T.masked_fill_(joint_pad, 0)
    return T


def optimal_transport_dist(txt_emb, img_emb, txt_pad, img_pad,
                           beta=0.5, iteration=50, k=1):
    """ [B, M, D], [B, N, D], [B, M], [B, N]"""
    cost = cost_matrix_cosine(txt_emb, img_emb)
    # mask the padded inputs
    joint_pad = txt_pad.unsqueeze(-1) | img_pad.unsqueeze(-2)
    cost.masked_fill_(joint_pad, 0)

    txt_len = (txt_pad.size(1) - txt_pad.sum(dim=1, keepdim=False)
               ).to(dtype=cost.dtype)
    img_len = (img_pad.size(1) - img_pad.sum(dim=1, keepdim=False)
               ).to(dtype=cost.dtype)

    T = ipot(cost.detach(), txt_len, txt_pad, img_len, img_pad, joint_pad,
             beta, iteration, k)
    distance = trace(cost.matmul(T.detach()))
    return distance