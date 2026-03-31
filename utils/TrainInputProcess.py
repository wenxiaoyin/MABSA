#from transformers import AutoTokenizer
#from typing import Any, Callable, Dict, List, NewType, Optional, Tuple, Union
#import torch
#import os
#import collections
#from PIL import Image,ImageFile
#import argparse
#import re
#from transformers import AutoTokenizer,GPT2TokenizerFast, ViTImageProcessor, VisionEncoderDecoderModel, BertModel, RobertaModel, BlipForConditionalGeneration,BlipProcessor, CLIPProcessor, AutoProcessor
#
## 新增导入
#from transformers import RobertaTokenizerFast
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
#                pretrain_data_image_dir=None,
#                desc_text_dir=None,
#                roberta_model='/workspace/DTCA-main/roberta-base',
#                desc_file_format='jsonl',
#                total_desc_file=None):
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
#        self.desc_text_dir = desc_text_dir
#        self.desc_file_format = desc_file_format
#        self.total_desc_file = total_desc_file  # 总JSONL描述文件
#        self.roberta_tokenizer = AutoTokenizer.from_pretrained(roberta_model, use_fast=True)
#        self.roberta_tokenizer.add_special_tokens({'pad_token': '[PAD]'})
#        
#        # 新增：存储各子集的图像ID
#        self.subset_image_ids = {dataset_type: [] for dataset_type in self.dataset_types}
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
#    def get_text_dataset(self, process_label=False):
#        for dataset_type in self.dataset_types:
#            data_file_name = dataset_type + self.text_type
#            text_path = os.path.join(self.data_text_dir, data_file_name)
#            sentence_l = []
#            image_l = []
#            label_l = []
#            pair_l = []
#        
#            with open(text_path, 'r', encoding="utf-8") as f:
#                lines = f.readlines()  # 读取所有行
#                i = 0
#            
#                while i < len(lines):
#                # 读取四行数据
#                    if i + 3 >= len(lines):
#                        break  # 不足四行，退出循环
#                
#                    text = lines[i].strip()
#                    aspect = lines[i+1].strip()
#                    sentiment = lines[i+2].strip()
#                    image_path = lines[i+3].strip()
#                
#                # 调试输出（可选）
#                # print(f"Read sample: {text[:30]}... | {aspect} | {sentiment} | {image_path}")
#                
#                # 处理文本和方面词
#                    text_tokens = text.split()
#                    aspect_tokens = aspect.split()
#                
#                    try:
#                    # 定位$T$标记
#                        start_pos = text_tokens.index("$T$")
#                        end_pos = start_pos + len(aspect_tokens) - 1
#                    
#                    # 替换$T$为实际方面词
#                        processed_text = text_tokens[:start_pos] + aspect_tokens + text_tokens[start_pos+1:]
#                        processed_text_str = " ".join(processed_text)
#                    
#                    # 保存数据
#                        sentence_l.append(processed_text_str)
#                        image_l.append(image_path)
#                        label_l.append(int(sentiment))
#                        pair_l.append([(f"{start_pos}-{end_pos}", int(sentiment))])
#                    
#                    # 记录图像ID（用于后续匹配描述）
#                        image_id = os.path.splitext(os.path.basename(image_path))[0]
#                        self.subset_image_ids[dataset_type].append(image_id)
#                    
#                    except ValueError as e:
#                        print(f"Error processing sample at line {i}: {e}")
#                
#                # 跳到下一个样本
#                    i += 4
#        
#        # 保存处理好的数据集
#            self.data_dict[dataset_type] = (sentence_l, image_l, label_l, pair_l)
#    def get_description_dataset(self):
#	    self.description_dict = {dataset_type: {} for dataset_type in self.dataset_types}
#	    
#	    if self.desc_file_format == 'jsonl' and self.total_desc_file:
#	        # 处理单个总JSONL描述文件的情况
#	        total_descriptions = {}
#	        desc_path = os.path.join(self.desc_text_dir, self.total_desc_file)
#	        
#	        if os.path.exists(desc_path):
#	            print(f"Loading descriptions from {desc_path}")
#	            with open(desc_path, 'r', encoding="utf-8") as f:
#	                for line in f:
#	                    if not line.strip():
#	                        continue
#	                    try:
#	                        data = json.loads(line)
#	                        image_name = data.get('image_name', '')
#	                        description = data.get('description', 'No description available')
#	                        
#	                        # 提取图像ID（去除扩展名）
#	                        image_id = os.path.splitext(image_name)[0]
#	                        total_descriptions[image_id] = description
#	                    except json.JSONDecodeError as e:
#	                        print(f"Error decoding JSON line: {line[:50]}... Error: {e}")
#	        
#	            # 按子集筛选描述
#	            for dataset_type in self.dataset_types:
#	                subset_descriptions = {}
#	                for image_id in self.subset_image_ids.get(dataset_type, []):
#	                    if image_id in total_descriptions:
#	                        subset_descriptions[image_id] = total_descriptions[image_id]
#	                    else:
#	                        subset_descriptions[image_id] = "No description available"
#	                        print(f"Warning: Description not found for image ID {image_id} in {dataset_type}")
#	                
#	                self.description_dict[dataset_type] = subset_descriptions
#	        else:
#	            print(f"Warning: Description file {desc_path} not found!")
#	            for dataset_type in self.dataset_types:
#	                self.description_dict[dataset_type] = {
#	                    image_id: "No description file available" 
#	                    for image_id in self.subset_image_ids.get(dataset_type, [])
#	                }
#	    else:
#	        # 处理每个子集单独的描述文件的情况（如TXT格式）
#	        for dataset_type in self.dataset_types:
#	            if self.desc_file_format == 'jsonl':
#	                desc_file_name = f"{dataset_type}_descriptions.jsonl"
#	            else:
#	                desc_file_name = f"{dataset_type}_descriptions.txt"
#	            
#	            desc_path = os.path.join(self.desc_text_dir, desc_file_name)
#	            descriptions = {}
#	            
#	            if os.path.exists(desc_path):
#	                if self.desc_file_format == 'jsonl':
#	                    # 解析JSONL格式
#	                    with open(desc_path, 'r', encoding="utf-8") as f:
#	                        for line in f:
#	                            if not line.strip():
#	                                continue
#	                            try:
#	                                data = json.loads(line)
#	                                image_name = data.get('image_name', '')
#	                                description = data.get('description', 'No description available')
#	                                image_id = os.path.splitext(image_name)[0]
#	                                descriptions[image_id] = description
#	                            except json.JSONDecodeError as e:
#	                                print(f"Error decoding JSON line in {desc_path}: {line[:50]}... Error: {e}")
#	                else:
#	                    # 解析TXT格式
#	                    with open(desc_path, 'r', encoding="utf-8") as f:
#	                        while True:
#	                            image_id = f.readline().rstrip('\n')
#	                            if not image_id:
#	                                break
#	                            desc = f.readline().rstrip('\n')
#	                            descriptions[image_id] = desc
#	            else:
#	                print(f"Warning: Description file {desc_path} not found!")
#	            
#	            # 验证并确保所有在数据集中的图像都有描述
#	            for image_id in self.subset_image_ids.get(dataset_type, []):
#	                if image_id not in descriptions:
#	                    descriptions[image_id] = "No description available"
#	                    print(f"Warning: Description not found for image ID {image_id} in {dataset_type}")
#	            
#	            self.description_dict[dataset_type] = descriptions
#    def generate_im2t_input(self):
#        # mac gpu
#        device = torch.device("cuda")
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
#            sentence_l, image_l, label_l, pair_l = self.data_dict[dataset_type]
#            # load a fine-tuned image captioning model and corresponding tokenizer and image processor
#            # let's perform inference on an image
#            images = []
#            for image_path in image_l:
#                image_file_path = os.path.join(self.data_image_dir, image_path)
#                image = Image.open(image_file_path)
#                image= image.convert('RGB')
#                images.append(image)
#            images_n = len(images)
#            generated_input_ids_l = None
#            generated_sentence_l = []
#            for i in range(0,images_n, batch_size):
#                i_end = i+batch_size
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
#
#
#                elif self.image_gen_model_type == 'blip':
#                    pixel_values = processor(images[i:i_end], return_tensors="pt").pixel_values.to(device)
#                    generated_ids = model.generate(pixel_values, max_new_tokens=30)
#                    for generated_id in generated_ids:
#                        generated_text = processor.decode(generated_id,skip_special_tokens=True)
#                        generated_text_l.append(generated_text.split())
#                if self.attention_type == 'cross':
#                    generated_input_ids = self.tokenizer(generated_text_l, truncation=True, is_split_into_words=True,
#                                                     padding='max_length', max_length=60, return_tensors='pt')[
#                    "input_ids"]
#                    if generated_input_ids_l is None:
#                        generated_input_ids_l = generated_input_ids
#                    else:
#                        generated_input_ids_l = torch.cat((generated_input_ids_l,generated_input_ids),0)
#                elif self.attention_type == 'self':
#                    generated_sentence_l += generated_text_l
#            tokenized_inputs = None
#            new_sentence_l = []
#            if self.attention_type == 'cross':
#                tokenized_inputs = self.tokenizer(sentence_l, truncation=True, is_split_into_words=True,
#                                         padding='max_length', max_length=60, return_tensors='pt')
#            elif self.attention_type == 'self':
#                for i,sentence in enumerate(sentence_l):
#                    new_sentence_l.append(sentence + ['[sep]'] + generated_sentence_l[i])
#                tokenized_inputs = self.tokenizer(new_sentence_l, truncation=True, is_split_into_words=True,
#                                                  padding='max_length', max_length=90, return_tensors='pt')
#            text_labels = []
#            cross_labels = []
#            for i, label in enumerate(label_l):
#                word_ids = tokenized_inputs.word_ids(batch_index=i)  # Map tokens to their respective word.
#                label_ids = []
#                cross_label_ids = []
#                label_n = len(label)
#                pre_word_idx = None
#                for word_idx in word_ids:  # Set the special tokens to -100.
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
#            tokenized_inputs["labels"] = torch.tensor(text_labels)
#            tokenized_inputs["pairs"] = pair_l
#            if self.attention_type == 'cross':
#                tokenized_inputs["cross_labels"] = torch.tensor(cross_labels)
#                tokenized_inputs["generated_input_ids"] = generated_input_ids_l
#            self.input[dataset_type] = tokenized_inputs
#    def generate_dualc_input(self):
#        for dataset_type in self.dataset_types:
#            sentence_l, image_l, label_l, pair_l = self.data_dict[dataset_type]
#            images = []
#            valid_indices = []
#        
#        # 加载图像并过滤无效样本
#            for i, image_path in enumerate(image_l):
#                clean_path = image_path.strip()
#                if not clean_path:
#                    print(f"{dataset_type}样本{i}图像路径为空，跳过")
#                    continue
#                if not os.path.splitext(clean_path)[1]:
#                    clean_path += ".jpg"
#                img_file = os.path.join(self.data_image_dir, clean_path)
#                if not os.path.exists(img_file):
#                    print(f"{dataset_type}样本{i}图像不存在：{img_file}，跳过")
#                    continue
#                try:
#                    img = Image.open(img_file).convert('RGB')
#                    images.append(img)
#                    valid_indices.append(i)
#                except Exception as e:
#                    print(f"{dataset_type}样本{i}打开图像失败：{e}，跳过")
#            
#            if not valid_indices:
#                print(f"{dataset_type}子集无有效图像，跳过")
#                continue
#        
#        # 过滤无效样本
#            sentence_l = [sentence_l[i] for i in valid_indices]
#            label_l = [label_l[i] for i in valid_indices]
#            pair_l = [pair_l[i] for i in valid_indices]
#        
#            print(f"{dataset_type}子集有效样本数：{len(sentence_l)}")
#        
#        # 修复：确保描述文本与有效图像一一对应
#            descriptions = []
#            for i in valid_indices:
#                image_path = image_l[i]  # 使用原始索引从image_l中获取路径
#                img_id = os.path.splitext(os.path.basename(image_path))[0]
#                desc = self.description_dict[dataset_type].get(img_id, "No description available")
#                descriptions.append(desc)
#        
#        # 打印前3条描述示例（验证是否正确提取）
#            print(f"{dataset_type}描述示例：")
#            for i in range(min(3, len(descriptions))):
#                print(f"样本{i+1}：{descriptions[i][:80]}...")
#        
#        # 编码描述文本
#            desc_encoded = self.roberta_tokenizer(
#                descriptions,
#                truncation=True,
#                padding='max_length',
#                max_length=60,
#                return_tensors='pt'
#            )
#        
#        # 编码主文本
#            tokenized_inputs = self.tokenizer(
#                sentence_l,
#                truncation=True,
#                is_split_into_words=True,
#                padding='max_length',
#                max_length=60,
#                return_tensors='pt'
#            )
#        
#        # 处理标签和图像
#            labels = torch.tensor(label_l, dtype=torch.long)
#            pixel_values = self.image_process(images=images, return_tensors="pt").pixel_values
#        
#        # 构建输入字典
#            input_dict = {
#                "input_ids": tokenized_inputs["input_ids"],
#                "attention_mask": tokenized_inputs["attention_mask"],
#                "labels": labels,
#                "pixel_values": pixel_values,
#                "pairs": pair_l
#            }
#        
#        # 强制添加描述文本字段（确保存在）
#            input_dict["desc_input_ids"] = desc_encoded["input_ids"]
#            input_dict["desc_attention_mask"] = desc_encoded["attention_mask"]
#            print(f"{dataset_type}已添加desc_input_ids和desc_attention_mask（形状：{desc_encoded['input_ids'].shape}）")
#        
#        # 处理跨模态标签
#            cross_labels = []
#            for pairs in pair_l:
#                label = torch.zeros(60, dtype=torch.long)
#                for pos_str, sentiment in pairs:
#                    start, end = map(int, pos_str.split('-'))
#                    label[start:end+1] = sentiment + 1
#                cross_labels.append(label)
#            input_dict["cross_labels"] = torch.stack(cross_labels)
#        
#            self.input[dataset_type] = input_dict
#            print(f"{dataset_type}子集处理完成\n")
#
##    def generate_dualc_input(self):
##    
##        for dataset_type in self.dataset_types:
##        
##            sentence_l, image_l, label_l, pair_l = self.data_dict[dataset_type]
##            images = []
##            for image_path in image_l:
##                if not re.match(r'^.+\.(jpg|jpeg|png|gif|bmp)$', image_path, re.IGNORECASE):
##                    print(f"Invalid image path format: {image_path}")
##                    continue
##                image_file_path = os.path.join(self.data_image_dir, image_path)
##                image = Image.open(image_file_path)
##                image = image.convert('RGB')
##                images.append(image)
##
##            processor = AutoProcessor.from_pretrained(self.image_model)
##            if self.finetune_task == 'clipc':
##                clip_tokenizer = AutoTokenizer.from_pretrained(self.image_model)
##            pixel_values = processor(images=images,return_tensors="pt")["pixel_values"]
##            new_sentence_l = []
##            for sentence in sentence_l:
##                new_sentence_l.append(" ".join(sentence))
##            if self.finetune_task == 'clipc':
##                clip_tokenized_inputs = clip_tokenizer(new_sentence_l, truncation=True, padding='max_length', max_length=60, return_tensors='pt')
##            tokenized_inputs = self.tokenizer(sentence_l, truncation=True, is_split_into_words=True, padding='max_length', max_length=60, return_tensors='pt')
##            text_labels = []
##            cross_labels = []
##            for i, label in enumerate(label_l):
##                word_ids = tokenized_inputs.word_ids(batch_index=i)  # Map tokens to their respective word.
##                label_ids = []
##                cross_label_ids = []
##                label_n = len(label)
##                pre_word_idx = None
##                for word_idx in word_ids:  # Set the special tokens to -100.
##                    if word_idx is None or word_idx >= label_n:
##                        label_ids.append(-100)
##                        cross_label_ids.append(0)
##                    else:
##                        if pre_word_idx != word_idx:
##                            label_ids.append(label[word_idx])
##                            cross_label_ids.append(label[word_idx])
##                        else:
##                            label_ids.append(-100)
##                            cross_label_ids.append(0)
##                    pre_word_idx = word_idx
##                cross_labels.append(cross_label_ids)
##                text_labels.append(label_ids)
##            tokenized_inputs["labels"] = torch.tensor(text_labels)
##            tokenized_inputs["pairs"] = pair_l
##            tokenized_inputs["cross_labels"] = torch.tensor(cross_labels)
##            tokenized_inputs["pixel_values"] = pixel_values
##            if self.finetune_task == 'clipc':
##                tokenized_inputs["clip_input_ids"] = clip_tokenized_inputs["input_ids"]
##            self.input[dataset_type] = tokenized_inputs
#
##    def generate_dualc_input(self):
##        for dataset_type in self.dataset_types:
##        # 从数据字典中获取当前子集的数据
##            sentence_l, image_l, label_l, pair_l = self.data_dict[dataset_type]
##            images = []
##            valid_indices = []  # 记录有效图像的索引
##        
##        # 处理图像数据
##            for i, image_path in enumerate(image_l):
##            # 清理图像路径并确保格式正确
##                clean_image_path = image_path.strip()
##                if not clean_image_path:
##                    print(f"Warning: Empty image path in {dataset_type}, sample {i}")
##                    continue
##                
##            # 确保图像路径包含扩展名
##                if not os.path.splitext(clean_image_path)[1]:
##                    clean_image_path += ".jpg"  # 假设默认扩展名为jpg
##                
##                image_file_path = os.path.join(self.data_image_dir, clean_image_path)
##            
##            # 检查图像文件是否存在
##                if not os.path.exists(image_file_path):
##                    print(f"Warning: Image not found: {image_file_path}")
##                    continue
##                
##                try:
##                    image = Image.open(image_file_path).convert('RGB')
##                    images.append(image)
##                    valid_indices.append(i)
##                except Exception as e:
##                    print(f"Error opening image {image_file_path}: {e}")
##                    continue
##        
##        # 过滤无效样本
##            if valid_indices:
##                sentence_l = [sentence_l[i] for i in valid_indices]
##                label_l = [label_l[i] for i in valid_indices]
##                pair_l = [pair_l[i] for i in valid_indices]
##            else:
##                print(f"Warning: No valid images for {dataset_type}, skipping...")
##                continue
##        
##        # 处理描述文本（如果存在）
##            descriptions = []
##            if hasattr(self, 'description_dict') and self.description_dict[dataset_type]:
##                for image_path in [image_l[i] for i in valid_indices]:
##                    image_id = os.path.splitext(os.path.basename(image_path))[0]
##                    descriptions.append(self.description_dict[dataset_type].get(image_id, "No description available"))
##            
##            # 使用Roberta编码描述文本
##                desc_encoded = self.roberta_tokenizer(
##                    descriptions,
##                    truncation=True,
##                    padding='max_length',
##                    max_length=60,
##                    return_tensors='pt'
##                )
##        
##        # 处理文本数据
##            tokenized_inputs = self.tokenizer(
##                sentence_l,
##                truncation=True,
##                is_split_into_words=True,
##                padding='max_length',
##                max_length=60,
##                return_tensors='pt'
##            )
##        
##        # 处理标签数据（假设label_l是整数列表）
##            labels = torch.tensor(label_l, dtype=torch.long)
##        
##        # 处理图像特征
##            pixel_values = self.image_process(images=images, return_tensors="pt").pixel_values
##        
##        # 构建输入字典
##            input_dict = {
##                "input_ids": tokenized_inputs["input_ids"],
##                "attention_mask": tokenized_inputs["attention_mask"],
##                "labels": labels,
##                "pixel_values": pixel_values,
##                "pairs": pair_l
##            }
##        
##        # 添加描述文本特征（如果存在）
##            if hasattr(self, 'description_dict') and self.description_dict[dataset_type]:
##                input_dict.update({
##                    "desc_input_ids": desc_encoded["input_ids"],
##                    "desc_attention_mask": desc_encoded["attention_mask"]
##                })
##        
##        # 处理跨模态标签（假设pair_l包含位置-情感对）
##            cross_labels = []
##            for pairs in pair_l:
##                label = torch.zeros(60, dtype=torch.long)  # 假设最大长度为60
##                for pos_str, sentiment in pairs:
##                    start, end = map(int, pos_str.split('-'))
##                    label[start:end+1] = sentiment + 1  # 调整标签值
##                cross_labels.append(label)
##            input_dict["cross_labels"] = torch.stack(cross_labels)
##        
##        # 保存输入数据
##            self.input[dataset_type] = input_dict
##        
##        # 输出处理进度
##            print(f"Processed {dataset_type} subset: {len(sentence_l)} valid samples")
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
#    parser.add_argument('--output_dir', type=str, default='datasets/finetune', nargs='?', help='display an string')
#
#    # used in pretraining tasks
#    parser.add_argument('--pretrain_task', type=str, default='mlm', nargs='?')
#    parser.add_argument('--pretrain_output_dir', type=str, default='datasets/pretrain', nargs='?', help='display an string')
#    parser.add_argument('--pretrain_data_text_dir', type=str, default='datasets/MVSA/data', nargs='?', help='display an string')
#    parser.add_argument('--pretrain_data_image_dir', type=str, default='datasets/MVSA/data', nargs='?', help='display an string')
#    parser.add_argument('--desc_text_dir', type=str, default='/workspace/DTCA-main/datasets/twitter2015/textual', nargs='?', help='Directory containing description JSONL')
#    parser.add_argument('--total_desc_file', type=str, default='description_roberta.jsonl', nargs='?', help='Total JSONL description file')
#    parser.add_argument('--desc_file_format', type=str, default='jsonl', choices=['jsonl', 'txt'], nargs='?', help='Description file format')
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
#        text_model = 'models/bert-base-uncased'
#    elif text_model_type == 'roberta':
#        text_model = '/workspace/DTCA-main/roberta-base'
#
#    if image_model_type == 'vit':
#        image_model = '/workspace/DTCA-main/vit'
#
#
#    if finetune_task == 'im2t':
#        attention_type = 'cross'
#        image_gen_model_type = 'ved'
#        if image_gen_model_type == 'ved':
#            image_gen_text_model = 'models/vit-gpt2-image-captioning'
#        elif image_gen_model_type == 'blip':
#            image_gen_text_model = 'models/blip-image-captioning-base'
#    elif finetune_task == 'clipc':
#        image_model = 'models/clip-vit-base-patch32'
#
#    data_text_dir = None
#    data_image_dir = None
#    if dataset_type == '2015':
#        data_text_dir = '/workspace/DTCA-main/datasets/twitter2015/textual'
#        data_image_dir = '/workspace/DTCA-main/datasets/twitter2015/visual'
#    elif dataset_type == '2017':
#        data_text_dir = '/workspace/DTCA-main/datasets/twitter2017/textual'
#        data_image_dir = '/workspace/DTCA-main/datasets/twitter2017/visual'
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
#                                  pretrain_data_image_dir=pretrain_data_image_dir,
#                                  desc_text_dir=args.desc_text_dir,
#                                  desc_file_format=args.desc_file_format,
#                                  total_desc_file=args.total_desc_file)
#    trainInputProcess.generate_input()
#    trainInputProcess.generate_output_file()
#
#
#if __name__ == '__main__':
#    main()

#
#from transformers import AutoTokenizer
#from typing import Any, Callable, Dict, List, NewType, Optional, Tuple, Union
#import torch
#import os
#import collections
#import json
#from PIL import Image, ImageFile
#import argparse
#import re
#from transformers import (AutoTokenizer, GPT2TokenizerFast, ViTImageProcessor, 
#                          VisionEncoderDecoderModel, BertModel, RobertaModel, 
#                          BlipForConditionalGeneration, BlipProcessor, 
#                          CLIPProcessor, AutoProcessor)
#
## 新增导入
#from transformers import RobertaTokenizerFast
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
#                pretrain_data_image_dir=None,
#                desc_text_dir=None,
#                roberta_model='/workspace/DTCA-main/roberta-base',
#                desc_file_format='jsonl',
#                total_desc_file=None):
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
#        self.dataset_types = ['train', 'dev', 'test']
#        self.text_type = '.txt'
#        self.data_dict = dict()
#        self.input = dict()
#        self.pretrain_input = None
#        if self.text_model_type == 'bert':
#            self.tokenizer = AutoTokenizer.from_pretrained(self.text_model)
#            self.tokenizer.add_special_tokens({'pad_token': '[PAD]'})
#        elif self.text_model_type == 'roberta':
#            self.tokenizer = AutoTokenizer.from_pretrained(self.text_model, add_prefix_space=True)
#
#        self.image_process = ViTImageProcessor.from_pretrained(self.image_model)
#        self.desc_text_dir = desc_text_dir
#        self.desc_file_format = desc_file_format
#        self.total_desc_file = total_desc_file  # 总JSONL描述文件
#        self.roberta_tokenizer = AutoTokenizer.from_pretrained(roberta_model, use_fast=True)
#        self.roberta_tokenizer.add_special_tokens({'pad_token': '[PAD]'})
#        
#        # 存储各子集的图像ID
#        self.subset_image_ids = {dt: [] for dt in self.dataset_types}
#        # 初始化描述字典
#        self.description_dict = {dt: {} for dt in self.dataset_types}
#
#    def generate_input(self):
#        # 确保描述数据集始终被加载（关键步骤）
#        self.get_description_dataset()
#        
#        if self.train_type == 0:
#            # 加载文本数据集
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
#        if file_type == 0:
#            inputs_dir = None
#            if self.finetune_task == 'im2t':
#                inputs_dir = os.path.join(self.output_dir, self.finetune_task, 
#                                        self.image_gen_model_type, self.attention_type, 
#                                        self.text_model_type, self.dataset_type)
#            elif self.finetune_task in ('clipc', 'dualc'):
#                inputs_dir = os.path.join(self.output_dir, self.finetune_task, self.dataset_type)
#            if not os.path.exists(inputs_dir):
#                os.makedirs(inputs_dir)
#            inputs_path = os.path.join(inputs_dir, file_name)
#            torch.save(self.input, inputs_path)
#            print(f"输入文件已保存至：{inputs_path}")
#        elif file_type == 1:
#            inputs_dir = os.path.join(self.pretrain_output_dir, self.pretrain_task)
#            if not os.path.exists(inputs_dir):
#                os.mkdir(inputs_dir)
#            pretrain_inputs_path = os.path.join(inputs_dir, file_name)
#            torch.save(self.pretrain_input, pretrain_inputs_path)
#
#    def torch_mask_tokens(self, inputs: Any, special_tokens_mask: Optional[Any] = None) -> Tuple[Any, Any]:
#        """准备掩码语言模型的输入和标签"""
#        labels = inputs.clone()
#        mlm_probability = 0.15
#        probability_matrix = torch.full(labels.shape, mlm_probability)
#        if special_tokens_mask is None:
#            special_tokens_mask = [
#                self.tokenizer.get_special_tokens_mask(val, already_has_special_tokens=True) 
#                for val in labels.tolist()
#            ]
#            special_tokens_mask = torch.tensor(special_tokens_mask, dtype=torch.bool)
#        else:
#            special_tokens_mask = special_tokens_mask.bool()
#
#        probability_matrix.masked_fill_(special_tokens_mask, value=0.0)
#        masked_indices = torch.bernoulli(probability_matrix).bool()
#        labels[~masked_indices] = -100
#
#        indices_replaced = torch.bernoulli(torch.full(labels.shape, 0.8)).bool() & masked_indices
#        inputs[indices_replaced] = self.tokenizer.convert_tokens_to_ids(self.tokenizer.mask_token)
#
#        indices_random = torch.bernoulli(torch.full(labels.shape, 0.5)).bool() & masked_indices & ~indices_replaced
#        random_words = torch.randint(len(self.tokenizer), labels.shape, dtype=torch.long)
#        inputs[indices_random] = random_words[indices_random]
#
#        return inputs, labels
#
#    def generate_mlm_input(self):
#        sentence_l = []
#        images = []
#        ImageFile.LOAD_TRUNCATED_IMAGES = True
#        for text_no in range(2499, 22892):
#            if text_no in {3151, 3910, 5995}:
#                continue
#            text_file_path = os.path.join(self.pretrain_data_text_dir, f"{text_no}.txt")
#            if os.path.exists(text_file_path):
#                with open(text_file_path, 'r', encoding="utf-8") as f:
#                    sentence_l.append(f.readline().split())
#            image_file_path = os.path.join(self.pretrain_data_text_dir, f"{text_no}.jpg")
#            if os.path.exists(image_file_path):
#                image = Image.open(image_file_path).convert('RGB')
#                images.append(image)
#
#        inputs = self.tokenizer(sentence_l, truncation=True, is_split_into_words=True,
#                               padding='max_length', max_length=60, return_tensors='pt')
#        image_inputs = self.image_process(images, return_tensors="pt")
#        inputs["input_ids"], labels = self.torch_mask_tokens(inputs["input_ids"])
#        inputs["pixel_values"] = image_inputs["pixel_values"]
#        inputs["attention_mask"] = torch.cat((inputs["attention_mask"], 
#                                             torch.ones(len(sentence_l), 197)), 1)
#        inputs["labels"] = torch.cat((labels, torch.ones(len(sentence_l), 197)*(-100)), 1).long()
#        self.pretrain_input = inputs
#
#    def get_text_dataset(self, process_label=False):
#        for dataset_type in self.dataset_types:
#            data_file_name = f"{dataset_type}{self.text_type}"
#            text_path = os.path.join(self.data_text_dir, data_file_name)
#            sentence_l, image_l, label_l, pair_l = [], [], [], []
#        
#            with open(text_path, 'r', encoding="utf-8") as f:
#                lines = f.readlines()
#                i = 0
#                while i + 3 < len(lines):
#                    text = lines[i].strip()
#                    aspect = lines[i+1].strip()
#                    sentiment = lines[i+2].strip()
#                    image_path = lines[i+3].strip()
#                
#                    text_tokens = text.split()
#                    aspect_tokens = aspect.split()
#                
#                    try:
#                        start_pos = text_tokens.index("$T$")
#                        end_pos = start_pos + len(aspect_tokens) - 1
#                        processed_text = text_tokens[:start_pos] + aspect_tokens + text_tokens[start_pos+1:]
#                        processed_text_str = " ".join(processed_text)
#                    
#                        sentence_l.append(processed_text_str)
#                        image_l.append(image_path)
#                        label_l.append(int(sentiment))
#                        pair_l.append([(f"{start_pos}-{end_pos}", int(sentiment))])
#                    
#                        # 提取图像ID（关键步骤，添加详细日志）
#                        image_id = os.path.splitext(os.path.basename(image_path))[0]
#                        print(f"[{dataset_type}] 提取图像ID: '{image_id}' 来自路径: '{image_path}'")
#                        
#                        # 检查图像ID是否包含非法字符
#                        if not re.match(r'^\w+$', image_id):
#                            print(f"警告: 图像ID '{image_id}' 包含非字母数字字符，可能导致匹配失败")
#                        
#                        self.subset_image_ids[dataset_type].append(image_id)
#                    
#                    except ValueError as e:
#                        print(f"Error processing sample at line {i}: {e}")
#                
#                    i += 4
#        
#            self.data_dict[dataset_type] = (sentence_l, image_l, label_l, pair_l)
#            print(f"{dataset_type}文本数据集加载完成，样本数：{len(sentence_l)}")
#
#    def get_description_dataset(self):
#        print("\n开始加载描述数据集...")
#        self.description_dict = {dt: {} for dt in self.dataset_types}
#        total_descriptions = {}
#    
#        if self.desc_file_format == 'jsonl' and self.total_desc_file:
#            desc_path = os.path.join(self.desc_text_dir, self.total_desc_file)
#            if os.path.exists(desc_path):
#                print(f"加载描述文件：{desc_path}")
#                with open(desc_path, 'r', encoding="utf-8") as f:
#                    line_num = 0
#                    for line in f:
#                        line_num += 1
#                        line = line.strip()
#                        if not line:
#                            continue
#                        try:
#                            data = json.loads(line)
#                            image_name = data.get('image_name', '')
#                            description = data.get('description', 'No description available')
#                            if not image_name:
#                                print(f"第{line_num}行缺少image_name，跳过")
#                            continue
#                        
#                        # 提取描述文件中的图像ID（与处理图像时的逻辑保持一致）
#                            desc_image_id = os.path.splitext(os.path.basename(image_name))[0]
#                        
#                        # 添加详细日志，显示从描述文件中提取的ID
#                            if line_num <= 5:  # 只打印前5行作为示例
#                                print(f"描述文件第{line_num}行: 提取ID '{desc_image_id}' 来自 image_name '{image_name}'")
#                        
#                        # 修正：将整个字典作为值存储，而不是仅存储描述文本
#                            total_descriptions[desc_image_id] = data
#                        except json.JSONDecodeError as e:
#                            print(f"第{line_num}行JSON解析错误：{e}")
#                            print(f"错误行内容：{line[:100]}...")
#                            continue
#                    print(f"描述文件加载完成，共{len(total_descriptions)}条描述")
#            else:
#                print(f"警告：描述文件{desc_path}不存在！")
#        else:    
#            print("未指定有效的JSONL描述文件，将使用默认描述")
#    
#    # 为每个子集匹配描述
#        for dataset_type in self.dataset_types:
#            image_ids = self.subset_image_ids[dataset_type]
#            subset_desc = {}
#            missing_ids = []  # 记录缺失的图像ID
#        
#            for img_id in image_ids:
#            # 修正：获取完整的描述字典，而不是仅获取描述文本
#                desc_data = total_descriptions.get(img_id, {"description": "No description available"})
#                subset_desc[img_id] = desc_data
#            
#            # 记录缺失的描述
#                if desc_data["description"] == "No description available":
#                    missing_ids.append(img_id)
#        
#            self.description_dict[dataset_type] = subset_desc
#        
#        # 打印缺失描述的统计信息
#            if missing_ids:
#                print(f"警告：{dataset_type}子集中{len(missing_ids)}/{len(image_ids)}个图像ID无对应描述")
#            # 只打印前10个缺失的ID，避免刷屏
#                print(f"前10个缺失的ID: {missing_ids[:10]}{'...' if len(missing_ids) > 10 else ''}")
#            else:
#                print(f"{dataset_type}子集所有图像ID均有对应描述")
#        
#            print(f"{dataset_type}子集描述匹配完成，共{len(subset_desc)}条（与图像数量一致）")
#    
#    def generate_dualc_input(self):
#        for dataset_type in self.dataset_types:
#            sentence_l, image_l, label_l, pair_l = self.data_dict[dataset_type]
#            images = []
#            valid_indices = []  # 有效图像索引
#    
#        # 加载图像并过滤无效样本
#            for i, image_path in enumerate(image_l):
#                clean_path = image_path.strip()
#                if not clean_path:
#                    print(f"{dataset_type}样本{i}图像路径为空，跳过")
#                    continue
#                if not os.path.splitext(clean_path)[1]:
#                    clean_path += ".jpg"  # 假设默认扩展名为jpg
#                img_file = os.path.join(self.data_image_dir, clean_path)
#            
#                if not os.path.exists(img_file):
#                    print(f"[{dataset_type}] 图像路径不存在: '{img_file}'，跳过")
#                    continue
#            
#                try:
#                    img = Image.open(img_file).convert('RGB')
#                    images.append(img)
#                    valid_indices.append(i)
#                except Exception as e:
#                    print(f"[{dataset_type}] 打开图像失败: '{img_file}', 错误: {e}，跳过")
#        
#            if not valid_indices:
#                print(f"{dataset_type}子集无有效图像，跳过")
#                continue
#    
#        # 过滤无效样本
#            sentence_l = [sentence_l[i] for i in valid_indices]
#            label_l = [label_l[i] for i in valid_indices]
#            pair_l = [pair_l[i] for i in valid_indices]
#            valid_image_paths = [image_l[i] for i in valid_indices]
#        
#            print(f"{dataset_type}子集有效样本数：{len(sentence_l)}")
#    
#        # 提取描述（修正：从完整的描述字典中获取description字段）
#            descriptions = []
#            missing_desc_count = 0
#            a=[]
#            for i in valid_indices:
#                img_path = image_l[i]
#                img_id = os.path.splitext(os.path.basename(img_path))[0]
##                print(img_id)
#            
#            # 从描述字典中获取完整数据
#                with open("/workspace/DTCA-main/datasets/twitter2015/description_roberta.jsonl", 'r', encoding="utf-8") as f:
#                    for line in f:
#                        line = line.strip()
#                        data1 = json.loads(line)
#                        if str(img_id)+".jpg"==data1['image_name']:
#                            descriptions.append(data1['description'])
#
##
##                desc_data = self.description_dict[dataset_type].get(img_id, {"description": "No description available"})
##                desc_text = desc_data["description"]  # 从字典中提取description字段
##                descriptions.append(desc_text)
#            
#            # 统计缺失的描述
#
#        # 打印描述示例
#            print(f"\n{dataset_type}描述示例：")
#            for i in range(min(3, len(descriptions))):
#                img_id = os.path.splitext(os.path.basename(valid_image_paths[i]))[0]
#                print(f"样本{i+1} (ID: {img_id}): {descriptions[i][:80]}...")
#    
#        # 编码描述文本
#            desc_encoded = self.tokenizer(
#                descriptions,
#                truncation=True,
#                padding='max_length',
#                max_length=60,
#                return_tensors='pt'
#            )
#    
#        # 编码主文本
#            tokenized_inputs = self.tokenizer(
#                sentence_l,
#                truncation=True,
#                is_split_into_words=True,
#                padding='max_length',
#                max_length=60,
#                return_tensors='pt'
#            )
#    
#        # 处理标签和图像特征
#            labels = torch.tensor(label_l, dtype=torch.long)
#            pixel_values = self.image_process(images=images, return_tensors="pt").pixel_values
#    
#        # 构建输入字典
#            input_dict = {
#                "input_ids": tokenized_inputs["input_ids"],
#                "attention_mask": tokenized_inputs["attention_mask"],
#                "labels": labels,
#                "pixel_values": pixel_values,
#                "pairs": pair_l,
#            # 确保描述字段存在
#                "desc_input_ids": desc_encoded["input_ids"],
#                "desc_attention_mask": desc_encoded["attention_mask"]
#            }
#    
#        # 处理跨模态标签
#            cross_labels = []
#            for pairs in pair_l:
#                label = torch.zeros(60, dtype=torch.long)
#                for pos_str, sentiment in pairs:
#                    start, end = map(int, pos_str.split('-'))
#                    label[start:end+1] = sentiment + 1
#                cross_labels.append(label)
#            input_dict["cross_labels"] = torch.stack(cross_labels)
#    
#            self.input[dataset_type] = input_dict
#            print(f"{dataset_type}子集处理完成，包含字段：{list(input_dict.keys())}\n")
#
#    def generate_im2t_input(self):
#        device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
#        batch_size = 8
#        if self.image_gen_model_type == 'ved':
#            model = VisionEncoderDecoderModel.from_pretrained(self.image_gen_text_model).to(device)
#            tokenizer = GPT2TokenizerFast.from_pretrained(self.image_gen_text_model)
#            image_processor = ViTImageProcessor.from_pretrained(self.image_gen_text_model)
#        elif self.image_gen_model_type == 'blip':
#            model = BlipForConditionalGeneration.from_pretrained(self.image_gen_text_model).to(device)
#            processor = BlipProcessor.from_pretrained(self.image_gen_text_model)
#
#        for dataset_type in self.dataset_types:
#            sentence_l, image_l, label_l, pair_l = self.data_dict[dataset_type]
#            images = []
#            for image_path in image_l:
#                img_file = os.path.join(self.data_image_dir, image_path)
#                image = Image.open(img_file).convert('RGB')
#                images.append(image)
#            images_n = len(images)
#            generated_input_ids_l = None
#            generated_sentence_l = []
#            for i in range(0, images_n, batch_size):
#                i_end = min(i + batch_size, images_n)
#                print(f'\r生成图像描述：{i}/{images_n}', end='')
#                if self.image_gen_model_type == 'ved':
#                    pixel_values = image_processor(images[i:i_end], return_tensors="pt").pixel_values.to(device)
#                    generated_ids = model.generate(pixel_values, max_new_tokens=60)
#                    generated_text = tokenizer.batch_decode(generated_ids, skip_special_tokens=True)
#                    generated_text_l = [txt.split() for txt in generated_text]
#                elif self.image_gen_model_type == 'blip':
#                    pixel_values = processor(images[i:i_end], return_tensors="pt").pixel_values.to(device)
#                    generated_ids = model.generate(pixel_values, max_new_tokens=30)
#                    generated_text_l = [processor.decode(ids, skip_special_tokens=True).split() for ids in generated_ids]
#                if self.attention_type == 'cross':
#                    gen_ids = self.tokenizer(generated_text_l, truncation=True, is_split_into_words=True,
#                                           padding='max_length', max_length=60, return_tensors='pt')["input_ids"]
#                    generated_input_ids_l = gen_ids if generated_input_ids_l is None else torch.cat([generated_input_ids_l, gen_ids])
#                elif self.attention_type == 'self':
#                    generated_sentence_l.extend(generated_text_l)
#            tokenized_inputs = None
#            new_sentence_l = []
#            if self.attention_type == 'cross':
#                tokenized_inputs = self.tokenizer(sentence_l, truncation=True, is_split_into_words=True,
#                                                padding='max_length', max_length=60, return_tensors='pt')
#            elif self.attention_type == 'self':
#                new_sentence_l = [sentence + ['[sep]'] + gen for sentence, gen in zip(sentence_l, generated_sentence_l)]
#                tokenized_inputs = self.tokenizer(new_sentence_l, truncation=True, is_split_into_words=True,
#                                                padding='max_length', max_length=90, return_tensors='pt')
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
#            tokenized_inputs["labels"] = torch.tensor(text_labels)
#            tokenized_inputs["pairs"] = pair_l
#            if self.attention_type == 'cross':
#                tokenized_inputs["cross_labels"] = torch.tensor(cross_labels)
#                tokenized_inputs["generated_input_ids"] = generated_input_ids_l
#            self.input[dataset_type] = tokenized_inputs
#
#
#def main():
#    parser = argparse.ArgumentParser()
#    parser.add_argument('--dataset_type', type=str, default='2015', nargs='?')
#    parser.add_argument('--text_model_type', type=str, default='roberta', nargs='?')
#    parser.add_argument('--image_model_type', type=str, default='vit', nargs='?')
#    parser.add_argument('--train_type', type=int, default=0, nargs='?')
#    parser.add_argument('--finetune_task', type=str, default='dualc', nargs='?')
#    parser.add_argument('--attention_type', type=str, default=None, nargs='?')
#    parser.add_argument('--image_gen_model_type', type=str, default=None, nargs='?')
#    parser.add_argument('--image_gen_text_model', type=str, default=None, nargs='?')
#    parser.add_argument('--output_dir', type=str, default='datasets/finetune', nargs='?')
#    parser.add_argument('--pretrain_task', type=str, default='mlm', nargs='?')
#    parser.add_argument('--pretrain_output_dir', type=str, default='datasets/pretrain', nargs='?')
#    parser.add_argument('--pretrain_data_text_dir', type=str, default='datasets/MVSA/data', nargs='?')
#    parser.add_argument('--pretrain_data_image_dir', type=str, default='datasets/MVSA/data', nargs='?')
#    parser.add_argument('--desc_text_dir', type=str, default='/workspace/DTCA-main/datasets/twitter2015/textual', nargs='?')
#    parser.add_argument('--total_desc_file', type=str, default='description_roberta.jsonl', nargs='?')
#    parser.add_argument('--desc_file_format', type=str, default='jsonl', choices=['jsonl', 'txt'], nargs='?')
#    args = parser.parse_args()
#
#    # 模型路径配置
#    text_model = '/workspace/DTCA-main/roberta-base' if args.text_model_type == 'roberta' else 'models/bert-base-uncased'
#    image_model = '/workspace/DTCA-main/vit' if args.image_model_type == 'vit' else 'models/clip-vit-base-patch32'
#
#    # 数据路径配置
#    if args.dataset_type == '2015':
#        data_text_dir = '/workspace/DTCA-main/datasets/twitter2015/textual'
#        data_image_dir = '/workspace/DTCA-main/datasets/twitter2015/visual'
#    elif args.dataset_type == '2017':
#        data_text_dir = '/workspace/DTCA-main/datasets/twitter2017/textual'
#        data_image_dir = '/workspace/DTCA-main/datasets/twitter2017/visual'
#    else:
#        raise ValueError("数据集类型错误，仅支持2015或2017")
#
#    # 初始化处理器并生成输入
#    trainInputProcess = TrainInputProcess(
#        text_model=text_model,
#        text_model_type=args.text_model_type,
#        image_model=image_model,
#        train_type=args.train_type,
#        dataset_type=args.dataset_type,
#        finetune_task=args.finetune_task,
#        pretrain_task=args.pretrain_task,
#        pretrain_output_dir=args.pretrain_output_dir,
#        attention_type=args.attention_type,
#        image_gen_model_type=args.image_gen_model_type,
#        image_gen_text_model=args.image_gen_text_model,
#        output_dir=args.output_dir,
#        data_text_dir=data_text_dir,
#        data_image_dir=data_image_dir,
#        pretrain_data_text_dir=args.pretrain_data_text_dir,
#        pretrain_data_image_dir=args.pretrain_data_image_dir,
#        desc_text_dir=args.desc_text_dir,
#        desc_file_format=args.desc_file_format,
#        total_desc_file=args.total_desc_file
#    )
#    
#    print("\n===== 开始生成输入数据 =====")
#    trainInputProcess.generate_input()
#    print("\n===== 开始保存输出文件 =====")
#    trainInputProcess.generate_output_file()
#    print("\n===== 处理完成 =====")
#
#
#if __name__ == '__main__':
#    main()


from transformers import AutoTokenizer
from typing import Any, Callable, Dict, List, Optional, Tuple
import torch
import os
import collections
from PIL import Image, ImageFile
import argparse

from transformers import AutoTokenizer, GPT2TokenizerFast, ViTImageProcessor, VisionEncoderDecoderModel, BlipForConditionalGeneration, BlipProcessor, AutoProcessor

ImageFile.LOAD_TRUNCATED_IMAGES = True

class TrainInputProcess:
    def __init__(self, text_model, text_model_type, image_model, train_type, dataset_type=None,
                 output_dir=None, finetune_task=None, pretrain_task=None, pretrain_output_dir=None,
                 attention_type=None, image_gen_model_type=None, image_gen_text_model=None,
                 data_text_dir=None, data_image_dir=None, pretrain_data_text_dir=None, pretrain_data_image_dir=None):
        self.text_model = text_model
        self.text_model_type = text_model_type
        self.image_model = image_model
        self.train_type = train_type
        self.dataset_type = dataset_type
        self.attention_type = attention_type
        self.image_gen_model_type = image_gen_model_type
        self.image_gen_text_model = image_gen_text_model
        self.output_dir = output_dir
        self.finetune_task = finetune_task
        self.pretrain_task = pretrain_task
        self.pretrain_output_dir = pretrain_output_dir
        self.pretrain_data_text_dir = pretrain_data_text_dir
        self.pretrain_data_image_dir = pretrain_data_image_dir
        self.data_text_dir = data_text_dir
        self.data_image_dir = data_image_dir

        self.dataset_types = ['train', 'dev', 'test']
        self.text_type = '.txt'
        self.data_dict = dict()
        self.input = dict()
        self.pretrain_input = None

        if self.text_model_type == 'bert':
            self.tokenizer = AutoTokenizer.from_pretrained(self.text_model)
            self.tokenizer.add_special_tokens({'pad_token': '[PAD]'})
        elif self.text_model_type == 'roberta':
            self.tokenizer = AutoTokenizer.from_pretrained(self.text_model, add_prefix_space=True)

        self.image_process = ViTImageProcessor.from_pretrained(self.image_model)
    def assemble_all_datasets(self):
        all_datasets = {}
        for dataset_type in self.dataset_types:
            if self.finetune_task == 'im2t':
                inputs_dir = os.path.join(self.output_dir, self.finetune_task, self.image_gen_model_type, self.attention_type, self.text_model_type, dataset_type)
            elif self.finetune_task in ('clipc', 'dualc'):
                inputs_dir = os.path.join(self.output_dir, self.finetune_task, dataset_type)
        
        # Load the generated input files for each dataset type
            input_file_path = os.path.join(inputs_dir, 'input.pt')
            all_datasets[dataset_type] = torch.load(input_file_path)
    
        return all_datasets
    def generate_input(self):
        if self.train_type == 0:
            self.get_text_dataset()
            if self.finetune_task == 'im2t':
                self.generate_im2t_input()
            elif self.finetune_task in ('clipc', 'dualc'):
                self.generate_dualc_input()
            else:
                raise ValueError("No matched finetune task!")
        elif self.train_type == 1:
            if self.pretrain_task == "mlm":
                self.generate_mlm_input()
            else:
                raise ValueError("No matched pretrain task!")

    def generate_output_file(self, file_type=0):
        file_name = 'input.pt'
        if file_type == 0:
            inputs_dir = None
            if self.finetune_task == 'im2t':
                inputs_dir = os.path.join(self.output_dir, self.finetune_task, self.image_gen_model_type, self.attention_type, self.text_model_type, self.dataset_type)
            elif self.finetune_task in ('clipc', 'dualc'):
                inputs_dir = os.path.join(self.output_dir, self.finetune_task, self.dataset_type)
            os.makedirs(inputs_dir, exist_ok=True)
            torch.save(self.input, os.path.join(inputs_dir, file_name))
        elif file_type == 1:
            inputs_dir = os.path.join(self.pretrain_output_dir, self.pretrain_task)
            os.makedirs(inputs_dir, exist_ok=True)
            torch.save(self.pretrain_input, os.path.join(inputs_dir, file_name))

    def torch_mask_tokens(self, inputs: Any, special_tokens_mask=None):
        labels = inputs.clone()
        mlm_probability = 0.15
        probability_matrix = torch.full(labels.shape, mlm_probability)
        if special_tokens_mask is None:
            special_tokens_mask = [
                self.tokenizer.get_special_tokens_mask(val, already_has_special_tokens=True)
                for val in labels.tolist()
            ]
            special_tokens_mask = torch.tensor(special_tokens_mask, dtype=torch.bool)
        else:
            special_tokens_mask = special_tokens_mask.bool()

        probability_matrix.masked_fill_(special_tokens_mask, value=0.0)
        masked_indices = torch.bernoulli(probability_matrix).bool()
        labels[~masked_indices] = -100

        indices_replaced = torch.bernoulli(torch.full(labels.shape, 0.8)).bool() & masked_indices
        inputs[indices_replaced] = self.tokenizer.convert_tokens_to_ids(self.tokenizer.mask_token)

        indices_random = torch.bernoulli(torch.full(labels.shape, 0.5)).bool() & masked_indices & ~indices_replaced
        random_words = torch.randint(len(self.tokenizer), labels.shape, dtype=torch.long)
        inputs[indices_random] = random_words[indices_random]

        return inputs, labels

    def generate_mlm_input(self):
        sentence_l, images, image_desc_l = [], [], []
        for text_no in range(2499, 22892):
            if text_no in {3151, 3910, 5995}:
                continue
            text_path = os.path.join(self.pretrain_data_text_dir, f"{text_no}.txt")
            image_path = os.path.join(self.pretrain_data_text_dir, f"{text_no}.jpg")
            if os.path.exists(text_path) and os.path.exists(image_path):
                with open(text_path, 'r', encoding='utf-8') as f:
                    sentence_l.append(f.readline().split())
                image = Image.open(image_path).convert('RGB')
                images.append(image)

                # 读取图像描述
                with open(text_path, 'r', encoding='utf-8') as f:
                    lines = f.readlines()
                    if len(lines) >= 4:
                        image_desc_line = lines[3].strip()
                        if '######' in image_desc_line:
                            desc = image_desc_line.split('######', 1)[1].strip()
                        else:
                            desc = ""
                        image_desc_l.append(desc)
                    else:
                        image_desc_l.append("")

        inputs = self.tokenizer(sentence_l, truncation=True, is_split_into_words=True,
                                padding='max_length', max_length=60, return_tensors='pt')
        image_inputs = self.image_process(images, return_tensors="pt")
        inputs["input_ids"], labels = self.torch_mask_tokens(inputs["input_ids"])
        inputs["pixel_values"] = image_inputs["pixel_values"]
        inputs["attention_mask"] = torch.cat((inputs["attention_mask"], torch.ones(len(sentence_l), 197)), 1)
        inputs["labels"] = torch.cat((labels, torch.ones(len(sentence_l), 197) * (-100)), 1).long()

        # 编码图像描述
        image_desc_inputs = self.tokenizer(
            image_desc_l,
            truncation=True,
            padding='max_length',
            max_length=60,
            return_tensors='pt'
        )
        inputs["image_desc_input_ids"] = image_desc_inputs["input_ids"]
        inputs["image_desc_attention_mask"] = image_desc_inputs["attention_mask"]

        self.pretrain_input = inputs

#    def get_text_dataset(self, process_label=False):
#        for dataset_type in self.dataset_types:
#            text_path = os.path.join(self.data_text_dir, dataset_type + self.text_type)
#            sentence_d = collections.defaultdict(list)
#
#            with open(text_path, 'r', encoding='utf-8') as f:
#                while True:
#                    text = f.readline().rstrip('\n').split()
#                    if not text:
#                        break
#                    aspect = f.readline().rstrip('\n').split()
#                    sentiment = f.readline().rstrip('\n')
#                    image_line = f.readline().rstrip('\n')
#
#                    image_path, image_desc = image_line.split('######', 1) if '######' in image_line else (image_line, "")
#                    start_pos = text.index("$T$")
#                    text = text[:start_pos] + aspect + text[start_pos + 1:]
#                    sentence_d[" ".join(text)].append((start_pos, start_pos + len(aspect) - 1, sentiment, image_path, image_desc))
#
#            sentence_l, image_l, label_l, pair_l, image_desc_l = [], [], [], [], []
#            for key, value in sentence_d.items():
#                text = key.split()
#                sentence_l.append(text)
#                image_l.append(value[0][3])
#                image_desc_l.append(value[0][4])
#
#                label = [0] * len(text)
#                pairs = []
#                for start, end, sent, _, _ in value:
#                    sentiment_val = int(sent) + 1
#                    if 0 <= start < len(text):
#                        label[start] = sentiment_val + 2
#                    for i in range(start + 1, min(end + 1, len(text))):
#                        label[i] = 1
#                    pairs.append((f"{start}-{end}", sentiment_val))
#                label_l.append(label)
#                pair_l.append(pairs)
#
#            self.data_dict[dataset_type] = (sentence_l, image_l, label_l, pair_l, image_desc_l)
    def get_text_dataset(self, process_label=False):
        for dataset_type in self.dataset_types:
            text_path = os.path.join(self.data_text_dir, dataset_type + self.text_type)
            sentence_d = collections.defaultdict(list)

            with open(text_path, 'r', encoding='utf-8') as f:
                while True:
                    text = f.readline().rstrip('\n').split()
                    if not text:
                        break
                    aspect = f.readline().rstrip('\n').split()
                    sentiment = f.readline().rstrip('\n')
                    image_line = f.readline().rstrip('\n')

                # 【修改点1】解析图像路径和描述，处理末尾的######
                    if '######' in image_line:
                        parts = image_line.split('######', 1)
                        image_path = parts[0]
                        print("parts",parts)
                        image_desc = parts[1].rstrip('######')  # 移除末尾冗余的######
                        print("image_desc",image_desc)
                    else:
                        image_path = image_line
                        image_desc = ""

                    start_pos = text.index("$T$")
                    text = text[:start_pos] + aspect + text[start_pos + 1:]
                    sentence_d[" ".join(text)].append((start_pos, start_pos + len(aspect) - 1, sentiment, image_path, image_desc))

        # 后续逻辑不变...
            sentence_l, image_l, label_l, pair_l, image_desc_l = [], [], [], [], []
            for key, value in sentence_d.items():
                text = key.split()
                sentence_l.append(text)
                image_l.append(value[0][3])
                image_desc_l.append(value[0][4])

                label = [0] * len(text)
                pairs = []
                for start, end, sent, _, _ in value:
                    sentiment_val = int(sent) + 1
                    if 0 <= start < len(text):
                        label[start] = sentiment_val + 2
                    for i in range(start + 1, min(end + 1, len(text))):
                        label[i] = 1
                    pairs.append((f"{start}-{end}", sentiment_val))
                label_l.append(label)
                pair_l.append(pairs)

            self.data_dict[dataset_type] = (sentence_l, image_l, label_l, pair_l, image_desc_l)
  


    def generate_dualc_input(self):
    # 1. 构造处理器
        processor = AutoProcessor.from_pretrained(self.image_model)
        clip_tokenizer = None
        if self.finetune_task == 'clipc':
            clip_tokenizer = AutoTokenizer.from_pretrained(self.image_model)

        for dataset_type in self.dataset_types:
            sentence_l, image_l, label_l, pair_l, image_desc_l = self.data_dict[dataset_type]

        # 2. 逐图读取 → tensor，立即关闭文件句柄
            images = []
            for img_path in image_l:
                img_full_path = os.path.join(self.data_image_dir, img_path)
                with Image.open(img_full_path) as img:
                    images.append(img.convert('RGB').copy())
            pixel_values = self.image_process(images=images, return_tensors='pt')['pixel_values']

        # 3. 原始文本 tokenize
            tokenized_inputs = self.tokenizer(
                sentence_l,
                truncation=True,
                is_split_into_words=True,
                padding='max_length',
                max_length=60,
                return_tensors='pt'
            )

        # 4. 图像描述 tokenize
            image_desc_inputs = self.tokenizer(
                image_desc_l,
                truncation=True,
                padding='max_length',
                max_length=200,
                return_tensors='pt'
            )

        # 5. 若 clipc，额外文本编码
            if self.finetune_task == 'clipc':
                clip_tok = clip_tokenizer(
                    [' '.join(s) for s in sentence_l],
                    truncation=True,
                    padding='max_length',
                    max_length=60,
                    return_tensors='pt'
                )
                tokenized_inputs['clip_input_ids'] = clip_tok['input_ids']

        # 6. label & pair 映射（与之前一致）
            text_labels, cross_labels = [], []
            for i, label in enumerate(label_l):
                word_ids = tokenized_inputs.word_ids(batch_index=i)
                label_ids, cross_ids = [], []
                label_len = len(label)
                prev_idx = None
                for w_idx in word_ids:
                   if w_idx is None or w_idx >= label_len:
                        label_ids.append(-100)
                        cross_ids.append(0)
                   else:
                       if prev_idx != w_idx:
                           label_ids.append(label[w_idx])
                           cross_ids.append(label[w_idx])
                       else:
                           label_ids.append(-100)
                           cross_ids.append(0)
                       prev_idx = w_idx
                text_labels.append(label_ids)
                cross_labels.append(cross_ids)

            tokenized_inputs['labels'] = torch.tensor(text_labels)
            tokenized_inputs['cross_labels'] = torch.tensor(cross_labels)
            tokenized_inputs['pairs'] = pair_l
            tokenized_inputs['pixel_values'] = pixel_values
            tokenized_inputs['image_desc_input_ids'] = image_desc_inputs['input_ids']
            tokenized_inputs['image_desc_attention_mask'] = image_desc_inputs['attention_mask']
           
        # 立即写盘
            inputs_dir = os.path.join(self.output_dir, self.finetune_task, dataset_type)
            os.makedirs(inputs_dir, exist_ok=True)
            torch.save(tokenized_inputs, os.path.join(inputs_dir, 'input.pt'))

        # 释放
            del images, pixel_values, tokenized_inputs, image_desc_inputs
            import gc
            gc.collect()
            torch.cuda.empty_cache()
def main():
    parser = argparse.ArgumentParser()
    # twitter 2015 or 2017
    parser.add_argument('--dataset_type', type=str, default='2017', nargs='?', help='display an string')
    # text model: roberta, bert, albert, electra
    parser.add_argument('--text_model_type', type=str, default='roberta', nargs='?', help='display an string')
    # image model: vit
    parser.add_argument('--image_model_type', type=str, default='vit', nargs='?', help='display an string')

    # train type: 0-finetune 1-pretrain
    parser.add_argument('--train_type', type=int, default=0, nargs='?', help='display an int')
    # dualc: two-stream co-attention;
    parser.add_argument('--finetune_task', type=str, default='dualc', nargs='?',help='display an string')

    # image captioning for MABSA
    parser.add_argument('--attention_type', type=str, default=None, nargs='?', help='display an string')
    parser.add_argument('--image_gen_model_type', type=str, default=None, nargs='?', help='display an string')
    parser.add_argument('--image_gen_text_model', type=str, default=None, nargs='?', help='display an string')

    # inputs output dir
    parser.add_argument('--output_dir', type=str, default='/workspace/DTCA-main/datasets/', nargs='?', help='display an string')

    # used in pretraining tasks
    parser.add_argument('--pretrain_task', type=str, default='mlm', nargs='?')
    parser.add_argument('--pretrain_output_dir', type=str, default='/workspace/DTCA-main/datasets/pretrain', nargs='?', help='display an string')
    parser.add_argument('--pretrain_data_text_dir', type=str, default='/workspace/DTCA-main/datasets/MVSA/data', nargs='?', help='display an string')
    parser.add_argument('--pretrain_data_image_dir', type=str, default='/workspace/DTCA-main/datasets/MVSA/data', nargs='?', help='display an string')

    args = parser.parse_args()

    dataset_type = args.dataset_type
    text_model_type = args.text_model_type
    image_model_type = args.image_model_type

    train_type = args.train_type
    finetune_task = args.finetune_task

    attention_type = args.attention_type
    image_gen_model_type = args.image_gen_model_type
    image_gen_text_model = args.image_gen_text_model

    output_dir = args.output_dir

    pretrain_task = args.pretrain_task
    pretrain_output_dir = args.pretrain_output_dir
    pretrain_data_text_dir = args.pretrain_data_text_dir
    pretrain_data_image_dir = args.pretrain_data_image_dir


    if text_model_type == 'bert':
        text_model = '/workspace/DTCA-main/bert-base-uncased'
    elif text_model_type == 'roberta':
        text_model = '/workspace/DTCA-main/roberta-base'

    if image_model_type == 'vit':
        image_model = '/workspace/DTCA-main/vit'


    if finetune_task == 'im2t':
        attention_type = 'cross'
        image_gen_model_type = 'ved'
        if image_gen_model_type == 'ved':
            image_gen_text_model = '/workspace/DTCA-main/vit'
        elif image_gen_model_type == 'blip':
            image_gen_text_model = '/workspace/DTCA-main/models/blip-image-captioning-base'
    elif finetune_task == 'clipc':
        image_model = 'models/clip-vit-base-patch32'

    data_text_dir = None
    data_image_dir = None
    if dataset_type == '2015':
        data_text_dir = '/workspace/DTCA-main/datasets/twitter2015/textual'
        data_image_dir = '/workspace/DTCA-main/datasets/twitter2015/visual'
    elif dataset_type == '2017':
        data_text_dir = '/workspace/DTCA-main/datasets/twitter2017/textual'
        data_image_dir = '/workspace/DTCA-main/datasets/twitter2017/visual'


    trainInputProcess = TrainInputProcess(text_model,
                                  text_model_type,
                                  image_model,
                                  train_type,
                                  dataset_type,
                                  finetune_task=finetune_task,
                                  pretrain_task=pretrain_task,
                                  pretrain_output_dir=pretrain_output_dir,
                                  attention_type=attention_type,
                                  image_gen_model_type = image_gen_model_type,
                                  output_dir=output_dir,
                                  image_gen_text_model=image_gen_text_model,
                                  data_text_dir=data_text_dir,
                                  data_image_dir=data_image_dir,
                                  pretrain_data_text_dir=pretrain_data_text_dir,
                                  pretrain_data_image_dir=pretrain_data_image_dir)
    trainInputProcess.generate_input()
    trainInputProcess.generate_output_file(file_type=0 if train_type == 0 else 1)
    return trainInputProcess



if __name__ == '__main__':
    # 调用main函数并获取trainInputProcess实例
    train_processor = main()

    # 使用train_processor实例来调用assemble_all_datasets方法
    all_datasets_dict = train_processor.assemble_all_datasets()

    # 设置最终输出路径
    final_output_path = os.path.join(train_processor.output_dir, 'all_datasets_input_2017.pt')

    # 保存组合后的数据集到一个单独的文件
    torch.save(all_datasets_dict, final_output_path)
    print(f"All datasets have been assembled and saved to {final_output_path}")
#
#from transformers import AutoTokenizer
#from typing import Any, Callable, Dict, List, NewType, Optional, Tuple, Union
#import torch
#import os
#import collections
#from PIL import Image,ImageFile
#import argparse
#
#from transformers import AutoTokenizer,GPT2TokenizerFast, ViTImageProcessor, VisionEncoderDecoderModel, BertModel, RobertaModel, BlipForConditionalGeneration,BlipProcessor, CLIPProcessor, AutoProcessor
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
#            image_l = []
#            label_l = []
#            pair_l = []
#            with open(text_path,'r',encoding="utf-8") as f:
#                while True:
#                    text = f.readline().rstrip('\n').split()
#                    if text == []:
#                        break
#                    aspect = f.readline().rstrip('\n').split()
#                    sentiment = f.readline().rstrip('\n')
#                    image_path = f.readline().rstrip('\n')
#                    start_pos = text.index("$T$")
#                    end_pos = start_pos + len(aspect) - 1
#                    text = text[:start_pos] + aspect + text[start_pos+1:]
#                    sentence_d[" ".join(text)].append((start_pos,end_pos,sentiment,image_path))
#                for key,value in sentence_d.items():
#                    text = key.split()
#                    sentence_l.append(text)
#                    n_key =len(text)
#                    s_label = [0] * n_key
#                    s_pair = []
#                    image_l.append(value[0][3])
#                    for vv in value:
#                        v_sentiment = int(vv[2]) + 1
#                        if process_label:
#                            s_label[vv[0]] = v_sentiment + 1
#                        else:
#                            s_label[vv[0]] = v_sentiment + 2
#                        for i in range(vv[0]+1,vv[1] + 1):
#                            if process_label:
#                                s_label[i] = v_sentiment + 4
#                            else:
#                                s_label[i] = 1
#                        s_pair.append((str(vv[0])+"-"+str(vv[1]),v_sentiment))
#                    label_l.append(s_label)
#                    pair_l.append(s_pair)
#                self.data_dict[dataset_type] = (sentence_l, image_l, label_l, pair_l)
#
#    def generate_im2t_input(self):
#        # mac gpu
#        device = torch.device("cuda")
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
#            sentence_l, image_l, label_l, pair_l = self.data_dict[dataset_type]
#            # load a fine-tuned image captioning model and corresponding tokenizer and image processor
#            # let's perform inference on an image
#            images = []
#            for image_path in image_l:
#                image_file_path = os.path.join(self.data_image_dir, image_path)
#                image = Image.open(image_file_path)
#                image= image.convert('RGB')
#                images.append(image)
#            images_n = len(images)
#            generated_input_ids_l = None
#            generated_sentence_l = []
#            for i in range(0,images_n, batch_size):
#                i_end = i+batch_size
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
#
#
#                elif self.image_gen_model_type == 'blip':
#                    pixel_values = processor(images[i:i_end], return_tensors="pt").pixel_values.to(device)
#                    generated_ids = model.generate(pixel_values, max_new_tokens=30)
#                    for generated_id in generated_ids:
#                        generated_text = processor.decode(generated_id,skip_special_tokens=True)
#                        generated_text_l.append(generated_text.split())
#                if self.attention_type == 'cross':
#                    generated_input_ids = self.tokenizer(generated_text_l, truncation=True, is_split_into_words=True,
#                                                     padding='max_length', max_length=60, return_tensors='pt')[
#                    "input_ids"]
#                    if generated_input_ids_l is None:
#                        generated_input_ids_l = generated_input_ids
#                    else:
#                        generated_input_ids_l = torch.cat((generated_input_ids_l,generated_input_ids),0)
#                elif self.attention_type == 'self':
#                    generated_sentence_l += generated_text_l
#            tokenized_inputs = None
#            new_sentence_l = []
#            if self.attention_type == 'cross':
#                tokenized_inputs = self.tokenizer(sentence_l, truncation=True, is_split_into_words=True,
#                                         padding='max_length', max_length=60, return_tensors='pt')
#            elif self.attention_type == 'self':
#                for i,sentence in enumerate(sentence_l):
#                    new_sentence_l.append(sentence + ['[sep]'] + generated_sentence_l[i])
#                tokenized_inputs = self.tokenizer(new_sentence_l, truncation=True, is_split_into_words=True,
#                                                  padding='max_length', max_length=90, return_tensors='pt')
#            text_labels = []
#            cross_labels = []
#            for i, label in enumerate(label_l):
#                word_ids = tokenized_inputs.word_ids(batch_index=i)  # Map tokens to their respective word.
#                label_ids = []
#                cross_label_ids = []
#                label_n = len(label)
#                pre_word_idx = None
#                for word_idx in word_ids:  # Set the special tokens to -100.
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
#            tokenized_inputs["labels"] = torch.tensor(text_labels)
#            tokenized_inputs["pairs"] = pair_l
#            if self.attention_type == 'cross':
#                tokenized_inputs["cross_labels"] = torch.tensor(cross_labels)
#                tokenized_inputs["generated_input_ids"] = generated_input_ids_l
#            self.input[dataset_type] = tokenized_inputs
#
#    def generate_dualc_input(self):
#        for dataset_type in self.dataset_types:
#            sentence_l, image_l, label_l, pair_l = self.data_dict[dataset_type]
#            images = []
#
#            for image_path in image_l:
#                image_file_path = os.path.join(self.data_image_dir, image_path)
#                image = Image.open(image_file_path)
#                image = image.convert('RGB')
#                images.append(image)
#
#            processor = AutoProcessor.from_pretrained(self.image_model)
#            if self.finetune_task == 'clipc':
#                clip_tokenizer = AutoTokenizer.from_pretrained(self.image_model)
#            pixel_values = processor(images=images,return_tensors="pt")["pixel_values"]
#            new_sentence_l = []
#            for sentence in sentence_l:
#                new_sentence_l.append(" ".join(sentence))
#            if self.finetune_task == 'clipc':
#                clip_tokenized_inputs = clip_tokenizer(new_sentence_l, truncation=True, padding='max_length', max_length=60, return_tensors='pt')
#            tokenized_inputs = self.tokenizer(sentence_l, truncation=True, is_split_into_words=True, padding='max_length', max_length=60, return_tensors='pt')
#            text_labels = []
#            cross_labels = []
#            for i, label in enumerate(label_l):
#                word_ids = tokenized_inputs.word_ids(batch_index=i)  # Map tokens to their respective word.
#                label_ids = []
#                cross_label_ids = []
#                label_n = len(label)
#                pre_word_idx = None
#                for word_idx in word_ids:  # Set the special tokens to -100.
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
#            tokenized_inputs["labels"] = torch.tensor(text_labels)
#            tokenized_inputs["pairs"] = pair_l
#            tokenized_inputs["cross_labels"] = torch.tensor(cross_labels)
#            tokenized_inputs["pixel_values"] = pixel_values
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
#    parser.add_argument('--pretrain_output_dir', type=str, default='datasets/pretrain', nargs='?', help='display an string')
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
#        text_model = '/workspace/DTCA-main/bert-base-uncased'
#    elif text_model_type == 'roberta':
#        text_model = '/workspace/DTCA-main/roberta-base'
#
#    if image_model_type == 'vit':
#        image_model = '/workspace/DTCA-main/vit'
#
#
#    if finetune_task == 'im2t':
#        attention_type = 'cross'
#        image_gen_model_type = 'ved'
#        if image_gen_model_type == 'ved':
#            image_gen_text_model = '/workspace/DTCA-main/vit'
#        elif image_gen_model_type == 'blip':
#            image_gen_text_model = '/workspace/DTCA-main/blip-image-captioning-base'
#    elif finetune_task == 'clipc':
#        image_model = '/workspace/DTCA-main/clip-vit-base-patch32'
#
#    data_text_dir = None
#    data_image_dir = None
#    if dataset_type == '2015':
#        data_text_dir = '/workspace/DTCA-main/datasets/twitter2015/textual'
#        data_image_dir = '/workspace/DTCA-main/datasets/twitter2015/visual'
#    elif dataset_type == '2017':
#        data_text_dir = '/workspace/DTCA-main/datasets/twitter2017/textual'
#        data_image_dir = '/workspace/DTCA-main/datasets/twitter2017/visual'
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