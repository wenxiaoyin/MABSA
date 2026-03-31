##import os.path
##
##from transformers import AutoConfig,TrainingArguments,Trainer,EvalPrediction
##from transformers import BertForTokenClassification,RobertaForTokenClassification,AlbertForTokenClassification, ViTForImageClassification,SwinForImageClassification,DeiTModel, ConvNextForImageClassification
##from model import DTCAModel
##import torch
##from utils.MyDataSet import  MyDataSet2
##from utils.metrics import cal_f1
##from typing import Callable, Dict
##import numpy as np
##import os
##import argparse
##import random
##
##parser = argparse.ArgumentParser()
##parser.add_argument('--dataset_type', type=str,default='2015', nargs='?',help='display a string')
##parser.add_argument('--task_name', type=str,default='dualc', nargs='?',help='display a string')
##parser.add_argument('--batch_size', type=int,default=4, nargs='?',help='display an integer')
##parser.add_argument('--output_result_file', type=str,default="./result.txt",nargs='?', help='display a string')
##parser.add_argument('--output_dir', type=str,default="./results",nargs='?', help='display a string')
##parser.add_argument('--lr', type=float, default=2e-5,nargs='?', help='display a float')
##parser.add_argument('--epochs', type=int, default=30,nargs='?', help='display an integer')
##parser.add_argument('--alpha', type=float, default=0.6,nargs='?', help='display a float')
##parser.add_argument('--beta', type=float, default=0.6,nargs='?', help='display a float')
##parser.add_argument('--text_model_name',type=str,default="roberta",nargs='?')
##parser.add_argument('--image_model_name',type=str,default="vit",nargs='?')
##parser.add_argument('--random_seed', type=int, default=2022,nargs='?')
##
##args = parser.parse_args()
##dataset_type = args.dataset_type
##task_name = args.task_name
##alpha = args.alpha
##beta = args.beta
##batch_size = args.batch_size
##output_dir = args.output_dir
##lr = args.lr
##epochs = args.epochs
##text_model_name = args.text_model_name
##image_model_name = args.image_model_name
##output_result_file = args.output_result_file
##random_seed = args.random_seed
##
##
##def set_random_seed(random_seed):
##    """Set random seed"""
##    random.seed(random_seed)
##    np.random.seed(random_seed)
##    os.environ["PYTHONHASHSEED"] = str(random_seed)
##
##    torch.manual_seed(random_seed)
##    torch.cuda.manual_seed(random_seed)
##    torch.cuda.manual_seed_all(random_seed)
##
##    torch.backends.cudnn.deterministic = True
##
##
##def predict(p_dataset, p_inputs, p_pairs):
##    outputs = trainer.predict(p_dataset)
##    pred_labels = np.argmax(outputs.predictions[0], -1)
##    return cal_f1(pred_labels,p_inputs,p_pairs)
##
##
##def build_compute_metrics_fn(text_inputs,pairs) -> Callable[[EvalPrediction], Dict]:
##    def compute_metrics_fn(p: EvalPrediction):
##        text_logits, cross_logits = p.predictions
##        text_pred_labels = np.argmax(text_logits,-1)
##        pred_labels = np.argmax(cross_logits,-1)
##        precision, recall, f1 = cal_f1(pred_labels,text_inputs,pairs)
##        text_precision, text_recall, text_f1 = cal_f1(text_pred_labels, text_inputs, pairs)
##        if best_metric.get("f1") is not None:
##            if f1 > best_metric["f1"]:
##                best_metric["f1"] = f1
##                best_metric["precision"] = precision
##                best_metric["recall"] = recall
##                # with open("my_model_result.txt", "w", encoding="utf-8") as f:
##                #     f.write(str(pred_labels.tolist())+ '\n')
##        else:
##            best_metric["f1"] = f1
##            best_metric["precision"] = precision
##            best_metric["recall"] = recall
##            # with open("my_model_result.txt", "w", encoding="utf-8") as f:
##            #     f.write(str(pred_labels.tolist())+ '\n')
##        if text_best_metric.get("f1") is not None:
##            if text_f1 > text_best_metric["f1"]:
##                text_best_metric["f1"] = text_f1
##                text_best_metric["precision"] = text_precision
##                text_best_metric["recall"] = text_recall
##        else:
##            text_best_metric["f1"] = text_f1
##            text_best_metric["precision"] = text_precision
##            text_best_metric["recall"] = text_recall
##        return {"precision": precision,"recall":recall, "f1": f1}
##    return compute_metrics_fn
##
##
##
### set random seed
##set_random_seed(random_seed)
##
##data_input_file = os.path.join("/workspace/DTCA-main/datasets/finetune",task_name,dataset_type,"input.pt")
##data_inputs = torch.load(data_input_file)
##train_word_ids = data_inputs["train"].word_ids
##train_pairs = data_inputs["train"]["pairs"]
##data_inputs["train"].pop("pairs")
##train_dataset  = MyDataSet2(inputs=data_inputs["train"])
##
##dev_word_ids = data_inputs["dev"].word_ids
##dev_pairs = data_inputs["dev"]["pairs"]
##data_inputs["dev"].pop("pairs")
##dev_dataset  = MyDataSet2(inputs=data_inputs["dev"])
##
##test_word_ids = data_inputs["test"].word_ids
##test_pairs = data_inputs["test"]["pairs"]
##data_inputs["test"].pop("pairs")
##test_dataset  = MyDataSet2(inputs=data_inputs["test"])
##
##
### text pretrained model selected
##if text_model_name == 'bert':
##    model_path1 = './models/bert-base-uncased'
##    config1 = AutoConfig.from_pretrained(model_path1)
##    text_pretrained_dict = BertForTokenClassification.from_pretrained(model_path1).state_dict()
##elif text_model_name == 'roberta':
##    model_path1 = "/workspace/DTCA-main/roberta-base"
##    config1 = AutoConfig.from_pretrained(model_path1)
##    text_pretrained_dict = RobertaForTokenClassification.from_pretrained(model_path1).state_dict()
##elif text_model_name == 'albert':
##    model_path1 = "/workspace/DTCA-main/albert-base-v2"
##    config1 = AutoConfig.from_pretrained(model_path1)
##    text_pretrained_dict = AlbertForTokenClassification.from_pretrained(model_path1).state_dict()
##elif text_model_name == 'electra':
##    model_path1 = './models/electra-base-discriminator'
##    config1 = AutoConfig.from_pretrained(model_path1)
##    text_pretrained_dict = AlbertForTokenClassification.from_pretrained(model_path1).state_dict()
##else:
##    os.error("出错了")
##    exit()
##
### image pretrained model selected
##if image_model_name == 'vit':
##    model_path2 = "/workspace/DTCA-main/vit"
##    config2 = AutoConfig.from_pretrained(model_path2)
##    image_pretrained_dict = ViTForImageClassification.from_pretrained(model_path2).state_dict()
##elif image_model_name == 'swin':
##    model_path2 = "./models/swin-tiny-patch4-window7-224"
##    config2 = AutoConfig.from_pretrained(model_path2)
##    image_pretrained_dict = SwinForImageClassification.from_pretrained(model_path2).state_dict()
##elif image_model_name == 'deit':
##    model_path2 = "./models/deit-base-patch16-224"
##    config2 = AutoConfig.from_pretrained(model_path2)
##    image_pretrained_dict = DeiTModel.from_pretrained(model_path2).state_dict()
##elif image_model_name == 'convnext':
##    model_path2 = './models/convnext-tiny-224'
##    config2 = AutoConfig.from_pretrained(model_path2)
##    image_pretrained_dict = ConvNextForImageClassification.from_pretrained(model_path2).state_dict()
##else:
##    os.error("出错了")
##    exit()
##
### init DTCAModel
##vb_model = DTCAModel(config1,config2,text_num_labels=5,text_model_name=text_model_name,image_model_name=image_model_name,alpha=alpha,beta=beta)
##vb_model_dict = vb_model.state_dict()
##
### load pretrained model weights
##for k,v in image_pretrained_dict.items():
##    if vb_model_dict.get(k) is not None and k not in {'classifier.bias', 'classifier.weight'}:
##        vb_model_dict[k] = v
##for k,v in text_pretrained_dict.items():
##    if vb_model_dict.get(k) is not None and k not in {'classifier.bias', 'classifier.weight'}:
##        vb_model_dict[k] = v
##vb_model.load_state_dict(vb_model_dict)
##
##best_metric = dict()
##text_best_metric = dict()
##
##training_args = TrainingArguments(
##    output_dir=output_dir,
##    evaluation_strategy="epoch",
##    save_steps=10000,
##    learning_rate=lr,
##    per_device_train_batch_size=batch_size,
##    per_device_eval_batch_size=batch_size,
##    num_train_epochs=epochs,
##    weight_decay=0.01,
##    label_names=["labels","cross_labels"]
##)
##
##
##trainer = Trainer(
##    model=vb_model,
##    args=training_args,
##    train_dataset=train_dataset,
##    eval_dataset=test_dataset,
##    compute_metrics=build_compute_metrics_fn(text_inputs=data_inputs["test"],pairs=test_pairs),
##)
##trainer.train()
##
### output = trainer.predict(test_dataset=test_dataset)
##
### save results
##with open(output_result_file,"a",encoding="utf-8") as f:
##    model_para = dict()
##    model_para["dataset_type"] = dataset_type
##    model_para["text_model"] = text_model_name
##    model_para["image_model"] = image_model_name
##    model_para["batch_size"] = batch_size
##    model_para["alpha"] = alpha
##    model_para["beta"] = beta
##    f.write("参数:"+str(model_para) + "\n")
##    f.write("multi: "+ str(best_metric)+"\n")
##    f.write("text: "+ str(text_best_metric)+"\n")
##    f.write("\n")
##
##import os.path
##from transformers import AutoConfig, TrainingArguments, Trainer, EvalPrediction
##from transformers import BertForTokenClassification, RobertaForTokenClassification, AlbertForTokenClassification, ViTForImageClassification, SwinForImageClassification, DeiTModel, ConvNextForImageClassification
##from model import DTCAModel
##import torch
##from utils.MyDataSet import MyDataSet2
##from utils.metrics import cal_f1
##from typing import Callable, Dict
##import numpy as np
##import os
##import argparse
##import random
##
##parser = argparse.ArgumentParser()
##parser.add_argument('--dataset_type', type=str, default='2015', nargs='?', help='display a string')
##parser.add_argument('--task_name', type=str, default='dualc', nargs='?', help='display a string')
##parser.add_argument('--batch_size', type=int, default=4, nargs='?', help='display an integer')
##parser.add_argument('--output_result_file', type=str, default="./result.txt", nargs='?', help='display a string')
##parser.add_argument('--output_dir', type=str, default="./results", nargs='?', help='display a string')
##parser.add_argument('--lr', type=float, default=2e-5, nargs='?', help='display a float')
##parser.add_argument('--epochs', type=int, default=15, nargs='?', help='display an integer')
##parser.add_argument('--alpha', type=float, default=0.6, nargs='?', help='display a float')
##parser.add_argument('--beta', type=float, default=0.6, nargs='?', help='display a float')
##parser.add_argument('--text_model_name', type=str, default="roberta", nargs='?')
##parser.add_argument('--image_model_name', type=str, default="vit", nargs='?')
##parser.add_argument('--random_seed', type=int, default=2022, nargs='?')
##
##args = parser.parse_args()
##dataset_type = args.dataset_type
##task_name = args.task_name
##alpha = args.alpha
##beta = args.beta
##batch_size = args.batch_size
##output_dir = args.output_dir
##lr = args.lr
##epochs = args.epochs
##text_model_name = args.text_model_name
##image_model_name = args.image_model_name
##output_result_file = args.output_result_file
##random_seed = args.random_seed
##
##
##def set_random_seed(random_seed):
##    """Set random seed"""
##    random.seed(random_seed)
##    np.random.seed(random_seed)
##    os.environ["PYTHONHASHSEED"] = str(random_seed)
##
##    torch.manual_seed(random_seed)
##    torch.cuda.manual_seed(random_seed)
##    torch.cuda.manual_seed_all(random_seed)
##
##    torch.backends.cudnn.deterministic = True
##
##
##def predict(p_dataset, p_inputs, p_pairs):
##    outputs = trainer.predict(p_dataset)
##    # 处理模型返回的字典格式
##    if isinstance(outputs.predictions, dict):
##        pred_labels = np.argmax(outputs.predictions['cross_logits'], -1)
##    else:
##        pred_labels = np.argmax(outputs.predictions[1], -1)
##    return cal_f1(pred_labels, p_inputs, p_pairs)
##
##
###def build_compute_metrics_fn(text_inputs, pairs) -> Callable[[EvalPrediction], Dict]:
###    def compute_metrics_fn(p: EvalPrediction):
###        # 兼容模型返回的字典格式或元组格式
###        if isinstance(p.predictions, dict):
###            text_logits = p.predictions['logits']
###            cross_logits = p.predictions['cross_logits']
###        else:
###            text_logits, cross_logits = p.predictions
###        
###        text_pred_labels = np.argmax(text_logits, -1)
###        pred_labels = np.argmax(cross_logits, -1)
###        
###        precision, recall, f1 = cal_f1(pred_labels, text_inputs, pairs)
###        text_precision, text_recall, text_f1 = cal_f1(text_pred_labels, text_inputs, pairs)
###        
###        # 更新最佳指标
###        if best_metric.get("f1") is not None:
###            if f1 > best_metric["f1"]:
###                best_metric["f1"] = f1
###                best_metric["precision"] = precision
###                best_metric["recall"] = recall
###        else:
###            best_metric.update({"f1": f1, "precision": precision, "recall": recall})
###        
###        if text_best_metric.get("f1") is not None:
###            if text_f1 > text_best_metric["f1"]:
###                text_best_metric["f1"] = text_f1
###                text_best_metric["precision"] = text_precision
###                text_best_metric["recall"] = text_recall
###        else:
###            text_best_metric.update({"f1": text_f1, "precision": text_precision, "recall": text_recall})
###        
###        return {"precision": precision, "recall": recall, "f1": f1}
###    return compute_metrics_fn
##
##def build_compute_metrics_fn(text_inputs, pairs) -> Callable[[EvalPrediction], Dict]:
##    def compute_metrics_fn(p: EvalPrediction):
##        # 打印预测结果类型和形状，用于调试
##        print(f"预测结果类型: {type(p.predictions)}")
##        
##        if isinstance(p.predictions, dict):
##            print(f"预测结果字典键: {p.predictions.keys()}")
##            # 从字典中提取logits和cross_logits
##            if 'logits' in p.predictions and 'cross_logits' in p.predictions:
##                text_logits = p.predictions['logits']
##                cross_logits = p.predictions['cross_logits']
##            else:
##                # 尝试其他可能的键名
##                key_list = list(p.predictions.keys())
##                if len(key_list) >= 2:
##                    print(f"使用前两个键作为logits和cross_logits: {key_list[0]}, {key_list[1]}")
##                    text_logits = p.predictions[key_list[0]]
##                    cross_logits = p.predictions[key_list[1]]
##                else:
##                    raise ValueError(f"预测结果字典中没有足够的键: {key_list}")
##        else:
##            # 处理非字典类型（如元组或列表）
##            print(f"预测结果长度: {len(p.predictions)}")
##            if len(p.predictions) >= 2:
##                # 假设前两个元素是logits和cross_logits
##                text_logits = p.predictions[0]
##                cross_logits = p.predictions[1]
##            else:
##                raise ValueError(f"预测结果长度不足: {len(p.predictions)}")
##        
##        # 将张量转换为numpy数组（如果需要）
##        if isinstance(text_logits, torch.Tensor):
##            text_logits = text_logits.cpu().numpy()
##        if isinstance(cross_logits, torch.Tensor):
##            cross_logits = cross_logits.cpu().numpy()
##        
##        # 计算预测标签
##        text_pred_labels = np.argmax(text_logits, -1)
##        pred_labels = np.argmax(cross_logits, -1)
##        
##        # 计算指标
##        precision, recall, f1 = cal_f1(pred_labels, text_inputs, pairs)
##        text_precision, text_recall, text_f1 = cal_f1(text_pred_labels, text_inputs, pairs)
##        
##        # 更新最佳指标
##        if best_metric.get("f1") is not None:
##            if f1 > best_metric["f1"]:
##                best_metric.update({"f1": f1, "precision": precision, "recall": recall})
##        else:
##            best_metric.update({"f1": f1, "precision": precision, "recall": recall})
##        
##        if text_best_metric.get("f1") is not None:
##            if text_f1 > text_best_metric["f1"]:
##                text_best_metric.update({"f1": text_f1, "precision": text_precision, "recall": text_recall})
##        else:
##            text_best_metric.update({"f1": text_f1, "precision": text_precision, "recall": text_recall})
##        
##        return {"precision": precision, "recall": recall, "f1": f1}
##    return compute_metrics_fn
### 设置随机种子
##set_random_seed(random_seed)
##
### 加载数据
##data_input_file = os.path.join("/workspace/DTCA-main/datasets/finetune", task_name, dataset_type, "input.pt")
##data_inputs = torch.load(data_input_file)
##
##train_word_ids = data_inputs["train"].word_ids
##train_pairs = data_inputs["train"]["pairs"]
##data_inputs["train"].pop("pairs")
##train_dataset = MyDataSet2(inputs=data_inputs["train"])
##
##dev_word_ids = data_inputs["dev"].word_ids
##dev_pairs = data_inputs["dev"]["pairs"]
##data_inputs["dev"].pop("pairs")
##dev_dataset = MyDataSet2(inputs=data_inputs["dev"])
##
##test_word_ids = data_inputs["test"].word_ids
##test_pairs = data_inputs["test"]["pairs"]
##data_inputs["test"].pop("pairs")
##test_dataset = MyDataSet2(inputs=data_inputs["test"])
##
##
### 文本预训练模型选择
##if text_model_name == 'bert':
##    model_path1 = './models/bert-base-uncased'
##    config1 = AutoConfig.from_pretrained(model_path1)
##    text_pretrained_dict = BertForTokenClassification.from_pretrained(model_path1).state_dict()
##elif text_model_name == 'roberta':
##    model_path1 = "/workspace/DTCA-main/roberta-base"
##    config1 = AutoConfig.from_pretrained(model_path1)
##    text_pretrained_dict = RobertaForTokenClassification.from_pretrained(model_path1).state_dict()
##elif text_model_name == 'albert':
##    model_path1 = "/workspace/DTCA-main/albert-base-v2"
##    config1 = AutoConfig.from_pretrained(model_path1)
##    text_pretrained_dict = AlbertForTokenClassification.from_pretrained(model_path1).state_dict()
##elif text_model_name == 'electra':
##    model_path1 = './models/electra-base-discriminator'
##    config1 = AutoConfig.from_pretrained(model_path1)
##    text_pretrained_dict = AlbertForTokenClassification.from_pretrained(model_path1).state_dict()
##else:
##    os.error("出错了")
##    exit()
##
### 图像预训练模型选择
##if image_model_name == 'vit':
##    model_path2 = "/workspace/DTCA-main/vit"
##    config2 = AutoConfig.from_pretrained(model_path2)
##    image_pretrained_dict = ViTForImageClassification.from_pretrained(model_path2).state_dict()
##elif image_model_name == 'swin':
##    model_path2 = "./models/swin-tiny-patch4-window7-224"
##    config2 = AutoConfig.from_pretrained(model_path2)
##    image_pretrained_dict = SwinForImageClassification.from_pretrained(model_path2).state_dict()
##elif image_model_name == 'deit':
##    model_path2 = "./models/deit-base-patch16-224"
##    config2 = AutoConfig.from_pretrained(model_path2)
##    image_pretrained_dict = DeiTModel.from_pretrained(model_path2).state_dict()
##elif image_model_name == 'convnext':
##    model_path2 = './models/convnext-tiny-224'
##    config2 = AutoConfig.from_pretrained(model_path2)
##    image_pretrained_dict = ConvNextForImageClassification.from_pretrained(model_path2).state_dict()
##else:
##    os.error("出错了")
##    exit()
##
### 初始化DTCAModel
##vb_model = DTCAModel(
##    config1, config2, text_num_labels=5,
##    text_model_name=text_model_name,
##    image_model_name=image_model_name,
##    alpha=alpha, beta=beta
##)
##vb_model_dict = vb_model.state_dict()
##
### 加载预训练模型权重
##for k, v in image_pretrained_dict.items():
##    if vb_model_dict.get(k) is not None and k not in {'classifier.bias', 'classifier.weight'}:
##        vb_model_dict[k] = v
##for k, v in text_pretrained_dict.items():
##    if vb_model_dict.get(k) is not None and k not in {'classifier.bias', 'classifier.weight'}:
##        vb_model_dict[k] = v
##vb_model.load_state_dict(vb_model_dict)
##
##best_metric = dict()
##text_best_metric = dict()
##
### 训练参数设置
##training_args = TrainingArguments(
##    output_dir=output_dir,
##    evaluation_strategy="epoch",
##    save_steps=10000,
##    learning_rate=lr,
##    per_device_train_batch_size=batch_size,
##    per_device_eval_batch_size=batch_size,
##    num_train_epochs=epochs,
##    weight_decay=0.01,
##    label_names=["labels", "cross_labels"]
##)
##
### 构建评估指标函数
##compute_metrics = build_compute_metrics_fn(
##    text_inputs=data_inputs["test"],
##    pairs=test_pairs
##)
##
### 初始化Trainer
##trainer = Trainer(
##    model=vb_model,
##    args=training_args,
##    train_dataset=train_dataset,
##    eval_dataset=test_dataset,
##    compute_metrics=compute_metrics,
##)
##
### 开始训练
##trainer.train()
##
### 保存结果
##with open(output_result_file, "a", encoding="utf-8") as f:
##    model_para = {
##        "dataset_type": dataset_type,
##        "text_model": text_model_name,
##        "image_model": image_model_name,
##        "batch_size": batch_size,
##        "alpha": alpha,
##        "beta": beta
##    }
##    f.write("参数:" + str(model_para) + "\n")
##    f.write("multi: " + str(best_metric) + "\n")
##    f.write("text: " + str(text_best_metric) + "\n")
##    f.write("\n")
#
#
#import os.path
#
#from transformers import AutoConfig,TrainingArguments,Trainer,EvalPrediction
#from transformers import BertForTokenClassification,RobertaForTokenClassification,AlbertForTokenClassification, ViTForImageClassification,SwinForImageClassification,DeiTModel, ConvNextForImageClassification
#from model import DTCAModel
#import torch
#from utils.MyDataSet import  MyDataSet2
#from utils.metrics import cal_f1
#from typing import Callable, Dict
#import numpy as np
#import os
#import argparse
#import random
#
#parser = argparse.ArgumentParser()
#parser.add_argument('--dataset_type', type=str,default='2015', nargs='?',help='display a string')
#parser.add_argument('--task_name', type=str,default='dualc', nargs='?',help='display a string')
#parser.add_argument('--batch_size', type=int,default=4, nargs='?',help='display an integer')
#parser.add_argument('--output_result_file', type=str,default="./result.txt",nargs='?', help='display a string')
#parser.add_argument('--output_dir', type=str,default="./results",nargs='?', help='display a string')
#parser.add_argument('--lr', type=float, default=2e-5,nargs='?', help='display a float')
#parser.add_argument('--epochs', type=int, default=20,nargs='?', help='display an integer')
#parser.add_argument('--alpha', type=float, default=0.6,nargs='?', help='display a float')
#parser.add_argument('--beta', type=float, default=0.6,nargs='?', help='display a float')
#parser.add_argument('--text_model_name',type=str,default="roberta",nargs='?')
#parser.add_argument('--image_model_name',type=str,default="vit",nargs='?')
#parser.add_argument('--random_seed', type=int, default=2022,nargs='?')
#
#args = parser.parse_args()
#dataset_type = args.dataset_type
#task_name = args.task_name
#alpha = args.alpha
#beta = args.beta
#batch_size = args.batch_size
#output_dir = args.output_dir
#lr = args.lr
#epochs = args.epochs
#text_model_name = args.text_model_name
#image_model_name = args.image_model_name
#output_result_file = args.output_result_file
#random_seed = args.random_seed
#
#
#def set_random_seed(random_seed):
#    """Set random seed"""
#    random.seed(random_seed)
#    np.random.seed(random_seed)
#    os.environ["PYTHONHASHSEED"] = str(random_seed)
#
#    torch.manual_seed(random_seed)
#    torch.cuda.manual_seed(random_seed)
#    torch.cuda.manual_seed_all(random_seed)
#
#    torch.backends.cudnn.deterministic = True
#
#
##def predict(p_dataset, p_inputs, p_pairs):
##    outputs = trainer.predict(p_dataset)
##    pred_labels = np.argmax(outputs.predictions[0], -1)
##    return cal_f1(pred_labels,p_inputs,p_pairs)
##
##
##def build_compute_metrics_fn(text_inputs,pairs) -> Callable[[EvalPrediction], Dict]:
##    def compute_metrics_fn(p: EvalPrediction):
##        text_logits, cross_logits = p.predictions
##        text_pred_labels = np.argmax(text_logits,-1)
##        pred_labels = np.argmax(cross_logits,-1)
##        precision, recall, f1 = cal_f1(pred_labels,text_inputs,pairs)
##        text_precision, text_recall, text_f1 = cal_f1(text_pred_labels, text_inputs, pairs)
##        if best_metric.get("f1") is not None:
##            if f1 > best_metric["f1"]:
##                best_metric["f1"] = f1
##                best_metric["precision"] = precision
##                best_metric["recall"] = recall
##                # with open("my_model_result.txt", "w", encoding="utf-8") as f:
##                #     f.write(str(pred_labels.tolist())+ '\n')
##        else:
##            best_metric["f1"] = f1
##            best_metric["precision"] = precision
##            best_metric["recall"] = recall
##            # with open("my_model_result.txt", "w", encoding="utf-8") as f:
##            #     f.write(str(pred_labels.tolist())+ '\n')
##        if text_best_metric.get("f1") is not None:
##            if text_f1 > text_best_metric["f1"]:
##                text_best_metric["f1"] = text_f1
##                text_best_metric["precision"] = text_precision
##                text_best_metric["recall"] = text_recall
##        else:
##            text_best_metric["f1"] = text_f1
##            text_best_metric["precision"] = text_precision
##            text_best_metric["recall"] = text_recall
##        return {"precision": precision,"recall":recall, "f1": f1}
##    return compute_metrics_fn
#
#def predict(p_dataset, p_inputs, p_pairs):
#    outputs = trainer.predict(p_dataset)
#    pred_labels = np.argmax(outputs.predictions[0], -1)
#    
#    # 确保p_inputs包含word_ids信息
#    if isinstance(p_inputs, dict) and 'word_ids' not in p_inputs:
#        # 尝试从dataset中获取word_ids
#        if hasattr(p_dataset, 'encodings'):
#            p_inputs['word_ids'] = [encoding.word_ids for encoding in p_dataset.encodings]
#        else:
#            # 如果无法获取，尝试使用input_ids和attention_mask构建简单的word_ids
#            word_ids_list = []
#            for i in range(len(p_inputs['input_ids'])):
#                word_ids = list(range(len(p_inputs['input_ids'][i])))
#                # 忽略padding位置
#                for j in range(len(word_ids)):
#                    if p_inputs['attention_mask'][i][j] == 0:
#                        word_ids[j] = None
#                word_ids_list.append(word_ids)
#            p_inputs['word_ids'] = word_ids_list
#    
#    return cal_f1(pred_labels, p_inputs, p_pairs)
#
#
#def build_compute_metrics_fn(text_inputs, pairs) -> Callable[[EvalPrediction], Dict]:
#    # 确保text_inputs包含word_ids信息
#    if isinstance(text_inputs, dict) and 'word_ids' not in text_inputs:
#        # 尝试从text_inputs中构建word_ids
#        word_ids_list = []
#        for i in range(len(text_inputs['input_ids'])):
#            word_ids = list(range(len(text_inputs['input_ids'][i])))
#            # 忽略padding位置
#            for j in range(len(word_ids)):
#                if text_inputs['attention_mask'][i][j] == 0:
#                    word_ids[j] = None
#            word_ids_list.append(word_ids)
#        text_inputs['word_ids'] = word_ids_list
#    
#    def compute_metrics_fn(p: EvalPrediction):
#        text_logits, cross_logits = p.predictions
#        text_pred_labels = np.argmax(text_logits, -1)
#        pred_labels = np.argmax(cross_logits, -1)
#        
#        # 使用修改后的text_inputs调用cal_f1
#        precision, recall, f1 = cal_f1(pred_labels, text_inputs, pairs)
#        text_precision, text_recall, text_f1 = cal_f1(text_pred_labels, text_inputs, pairs)
#        
#        # 更新最佳指标
#        update_best_metric(f1, precision, recall, best_metric)
#        update_best_metric(text_f1, text_precision, text_recall, text_best_metric)
#        
#        return {"precision": precision, "recall": recall, "f1": f1}
#    
#    return compute_metrics_fn
#
#
## 辅助函数：更新最佳指标
#def update_best_metric(f1, precision, recall, metric_dict):
#    if metric_dict.get("f1") is not None:
#        if f1 > metric_dict["f1"]:
#            metric_dict["f1"] = f1
#            metric_dict["precision"] = precision
#            metric_dict["recall"] = recall
#    else:
#        metric_dict["f1"] = f1
#        metric_dict["precision"] = precision
#        metric_dict["recall"] = recall
#
## set random seed
#set_random_seed(random_seed)
#
#data_input_file = os.path.join("/workspace/DTCA-main/datasets/finetune",task_name,dataset_type,"input.pt")
#data_inputs = torch.load(data_input_file)
##print("data_inputs 的所有键：", data_inputs['test'].keys())
##train_word_ids = data_inputs["train"].word_ids
#train_pairs = data_inputs["train"]["pairs"]
#data_inputs["train"].pop("pairs")
#train_dataset  = MyDataSet2(inputs=data_inputs["train"])
#
##dev_word_ids = data_inputs["dev"].word_ids
#dev_pairs = data_inputs["dev"]["pairs"]
#data_inputs["dev"].pop("pairs")
#dev_dataset  = MyDataSet2(inputs=data_inputs["dev"])
#
##test_word_ids = data_inputs["test"].word_ids
#test_pairs = data_inputs["test"]["pairs"]
#data_inputs["test"].pop("pairs")
#test_dataset  = MyDataSet2(inputs=data_inputs["test"])
#
#
## text pretrained model selected
#if text_model_name == 'bert':
#    model_path1 = './models/bert-base-uncased'
#    config1 = AutoConfig.from_pretrained(model_path1)
#    text_pretrained_dict = BertForTokenClassification.from_pretrained(model_path1).state_dict()
#elif text_model_name == 'roberta':
#    model_path1 = "/workspace/DTCA-main/roberta-base"
#    config1 = AutoConfig.from_pretrained(model_path1)
#    text_pretrained_dict = RobertaForTokenClassification.from_pretrained(model_path1).state_dict()
#elif text_model_name == 'albert':
#    model_path1 = "/workspace/DTCA-main/albert-base-v2"
#    config1 = AutoConfig.from_pretrained(model_path1)
#    text_pretrained_dict = AlbertForTokenClassification.from_pretrained(model_path1).state_dict()
#elif text_model_name == 'electra':
#    model_path1 = './models/electra-base-discriminator'
#    config1 = AutoConfig.from_pretrained(model_path1)
#    text_pretrained_dict = AlbertForTokenClassification.from_pretrained(model_path1).state_dict()
#else:
#    os.error("出错了")
#    exit()
#
## image pretrained model selected
#if image_model_name == 'vit':
#    model_path2 = "/workspace/DTCA-main/vit"
#    config2 = AutoConfig.from_pretrained(model_path2)
#    image_pretrained_dict = ViTForImageClassification.from_pretrained(model_path2).state_dict()
#elif image_model_name == 'swin':
#    model_path2 = "./models/swin-tiny-patch4-window7-224"
#    config2 = AutoConfig.from_pretrained(model_path2)
#    image_pretrained_dict = SwinForImageClassification.from_pretrained(model_path2).state_dict()
#elif image_model_name == 'deit':
#    model_path2 = "./models/deit-base-patch16-224"
#    config2 = AutoConfig.from_pretrained(model_path2)
#    image_pretrained_dict = DeiTModel.from_pretrained(model_path2).state_dict()
#elif image_model_name == 'convnext':
#    model_path2 = './models/convnext-tiny-224'
#    config2 = AutoConfig.from_pretrained(model_path2)
#    image_pretrained_dict = ConvNextForImageClassification.from_pretrained(model_path2).state_dict()
#else:
#    os.error("出错了")
#    exit()
#
## init DTCAModel
#vb_model = DTCAModel(config1,config2,text_num_labels=5,text_model_name=text_model_name,image_model_name=image_model_name,alpha=alpha,beta=beta)
#vb_model_dict = vb_model.state_dict()
#
## load pretrained model weights
#for k,v in image_pretrained_dict.items():
#    if vb_model_dict.get(k) is not None and k not in {'classifier.bias', 'classifier.weight'}:
#        vb_model_dict[k] = v
#for k,v in text_pretrained_dict.items():
#    if vb_model_dict.get(k) is not None and k not in {'classifier.bias', 'classifier.weight'}:
#        vb_model_dict[k] = v
#vb_model.load_state_dict(vb_model_dict)
#
#best_metric = dict()
#text_best_metric = dict()
#
#training_args = TrainingArguments(
#    output_dir=output_dir,
#    evaluation_strategy="epoch",
#    save_steps=10000,
#    learning_rate=lr,
#    per_device_train_batch_size=batch_size,
#    per_device_eval_batch_size=batch_size,
#    num_train_epochs=epochs,
#    weight_decay=0.01,
#    label_names=["labels","cross_labels"]
#)
#
#
#trainer = Trainer(
#    model=vb_model,
#    args=training_args,
#    train_dataset=train_dataset,
#    eval_dataset=test_dataset,
#    compute_metrics=build_compute_metrics_fn(text_inputs=data_inputs["test"],pairs=test_pairs),
#)
#trainer.train()
#
## output = trainer.predict(test_dataset=test_dataset)
#
## save results
#with open(output_result_file,"a",encoding="utf-8") as f:
#    model_para = dict()
#    model_para["dataset_type"] = dataset_type
#    model_para["text_model"] = text_model_name
#    model_para["image_model"] = image_model_name
#    model_para["batch_size"] = batch_size
#    model_para["alpha"] = alpha
#    model_para["beta"] = beta
#    f.write("参数:"+str(model_para) + "\n")
#    f.write("multi: "+ str(best_metric)+"\n")
#    f.write("text: "+ str(text_best_metric)+"\n")
#    f.write("\n")
#




import os.path

from transformers import AutoConfig,TrainingArguments,Trainer,EvalPrediction
from transformers import BertForTokenClassification,RobertaForTokenClassification,AlbertForTokenClassification, ViTForImageClassification,SwinForImageClassification,DeiTModel, ConvNextForImageClassification
from model import DTCAModel
import torch
from utils.MyDataSet import  MyDataSet2
from utils.metrics import cal_f1
from typing import Callable, Dict
import numpy as np
import os
import argparse
import random

parser = argparse.ArgumentParser()
parser.add_argument('--dataset_type', type=str,default='2017', nargs='?',help='display a string')
parser.add_argument('--task_name', type=str,default='dualc', nargs='?',help='display a string')
parser.add_argument('--batch_size', type=int,default=4, nargs='?',help='display an integer')
parser.add_argument('--output_result_file', type=str,default="./result.txt",nargs='?', help='display a string')
parser.add_argument('--output_dir', type=str,default="./results",nargs='?', help='display a string')
parser.add_argument('--lr', type=float, default=2e-5,nargs='?', help='display a float')
parser.add_argument('--epochs', type=int, default=30,nargs='?', help='display an integer')
parser.add_argument('--alpha', type=float, default=0.9,nargs='?', help='display a float')
parser.add_argument('--beta', type=float, default=0.3,nargs='?', help='display a float')
parser.add_argument('--text_model_name',type=str,default="roberta",nargs='?')
parser.add_argument('--image_model_name',type=str,default="vit",nargs='?')
parser.add_argument('--random_seed', type=int, default=2022,nargs='?')

args = parser.parse_args()
dataset_type = args.dataset_type
task_name = args.task_name
alpha = args.alpha
beta = args.beta
batch_size = args.batch_size
output_dir = args.output_dir
lr = args.lr
epochs = args.epochs
text_model_name = args.text_model_name
image_model_name = args.image_model_name
output_result_file = args.output_result_file
random_seed = args.random_seed


def set_random_seed(random_seed):
    """Set random seed"""
    random.seed(random_seed)
    np.random.seed(random_seed)
    os.environ["PYTHONHASHSEED"] = str(random_seed)

    torch.manual_seed(random_seed)
    torch.cuda.manual_seed(random_seed)
    torch.cuda.manual_seed_all(random_seed)

    torch.backends.cudnn.deterministic = True


def predict(p_dataset, p_inputs, p_pairs):
    outputs = trainer.predict(p_dataset)
    pred_labels = np.argmax(outputs.predictions[0], -1)
    return cal_f1(pred_labels,p_inputs,p_pairs)


def build_compute_metrics_fn(text_inputs,pairs) -> Callable[[EvalPrediction], Dict]:
    def compute_metrics_fn(p: EvalPrediction):
        text_logits, cross_logits = p.predictions
        text_pred_labels = np.argmax(text_logits,-1)
        pred_labels = np.argmax(cross_logits,-1)
        precision, recall, f1 = cal_f1(pred_labels,text_inputs,pairs)
        text_precision, text_recall, text_f1 = cal_f1(text_pred_labels, text_inputs, pairs)
        if best_metric.get("f1") is not None:
            if f1 > best_metric["f1"]:
                best_metric["f1"] = f1
                best_metric["precision"] = precision
                best_metric["recall"] = recall
                # with open("my_model_result.txt", "w", encoding="utf-8") as f:
                #     f.write(str(pred_labels.tolist())+ '\n')
        else:
            best_metric["f1"] = f1
            best_metric["precision"] = precision
            best_metric["recall"] = recall
            # with open("my_model_result.txt", "w", encoding="utf-8") as f:
            #     f.write(str(pred_labels.tolist())+ '\n')
        if text_best_metric.get("f1") is not None:
            if text_f1 > text_best_metric["f1"]:
                text_best_metric["f1"] = text_f1
                text_best_metric["precision"] = text_precision
                text_best_metric["recall"] = text_recall
        else:
            text_best_metric["f1"] = text_f1
            text_best_metric["precision"] = text_precision
            text_best_metric["recall"] = text_recall
        return {"precision": precision,"recall":recall, "f1": f1}
    return compute_metrics_fn



# set random seed
set_random_seed(random_seed)

data_input_file = "/workspace/DTCA-main/datasets/all_datasets_input_2017.pt"#os.path.join("/workspace/DTCA-main/datasets/finetune",task_name,dataset_type,"input22.pt")
data_inputs = torch.load(data_input_file)
print("data_inputs 的所有键：", data_inputs['test'].keys())
train_word_ids = data_inputs["train"].word_ids
train_pairs = data_inputs["train"]["pairs"]
data_inputs["train"].pop("pairs")
train_dataset  = MyDataSet2(inputs=data_inputs["train"])

dev_word_ids = data_inputs["dev"].word_ids
dev_pairs = data_inputs["dev"]["pairs"]
data_inputs["dev"].pop("pairs")
dev_dataset  = MyDataSet2(inputs=data_inputs["dev"])

test_word_ids = data_inputs["test"].word_ids
test_pairs = data_inputs["test"]["pairs"]
data_inputs["test"].pop("pairs")
test_dataset  = MyDataSet2(inputs=data_inputs["test"])


# text pretrained model selected
if text_model_name == 'bert':
    model_path1 = './models/bert-base-uncased'
    config1 = AutoConfig.from_pretrained(model_path1)
    text_pretrained_dict = BertForTokenClassification.from_pretrained(model_path1).state_dict()
elif text_model_name == 'roberta':
    model_path1 = "/workspace/DTCA-main/roberta-base"
    config1 = AutoConfig.from_pretrained(model_path1)
    text_pretrained_dict = RobertaForTokenClassification.from_pretrained(model_path1).state_dict()
elif text_model_name == 'albert':
    model_path1 = "/workspace/DTCA-main/albert-base-v2"
    config1 = AutoConfig.from_pretrained(model_path1)
    text_pretrained_dict = AlbertForTokenClassification.from_pretrained(model_path1).state_dict()
elif text_model_name == 'electra':
    model_path1 = './models/electra-base-discriminator'
    config1 = AutoConfig.from_pretrained(model_path1)
    text_pretrained_dict = AlbertForTokenClassification.from_pretrained(model_path1).state_dict()
else:
    os.error("出错了")
    exit()

# image pretrained model selected
if image_model_name == 'vit':
    model_path2 = "/workspace/DTCA-main/vit"
    config2 = AutoConfig.from_pretrained(model_path2)
    image_pretrained_dict = ViTForImageClassification.from_pretrained(model_path2).state_dict()
elif image_model_name == 'swin':
    model_path2 = "./models/swin-tiny-patch4-window7-224"
    config2 = AutoConfig.from_pretrained(model_path2)
    image_pretrained_dict = SwinForImageClassification.from_pretrained(model_path2).state_dict()
elif image_model_name == 'deit':
    model_path2 = "./models/deit-base-patch16-224"
    config2 = AutoConfig.from_pretrained(model_path2)
    image_pretrained_dict = DeiTModel.from_pretrained(model_path2).state_dict()
elif image_model_name == 'convnext':
    model_path2 = './models/convnext-tiny-224'
    config2 = AutoConfig.from_pretrained(model_path2)
    image_pretrained_dict = ConvNextForImageClassification.from_pretrained(model_path2).state_dict()
else:
    os.error("出错了")
    exit()

# init DTCAModel
vb_model = DTCAModel(config1,config2,text_num_labels=5,text_model_name=text_model_name,image_model_name=image_model_name,alpha=alpha,beta=beta)
vb_model_dict = vb_model.state_dict()

# load pretrained model weights
for k,v in image_pretrained_dict.items():
    if vb_model_dict.get(k) is not None and k not in {'classifier.bias', 'classifier.weight'}:
        vb_model_dict[k] = v
for k,v in text_pretrained_dict.items():
    if vb_model_dict.get(k) is not None and k not in {'classifier.bias', 'classifier.weight'}:
        vb_model_dict[k] = v
vb_model.load_state_dict(vb_model_dict)

best_metric = dict()
text_best_metric = dict()

training_args = TrainingArguments(
    output_dir=output_dir,
    evaluation_strategy="epoch",
    save_steps=10000,
    learning_rate=lr,
    per_device_train_batch_size=batch_size,
    per_device_eval_batch_size=batch_size,
    num_train_epochs=epochs,
    weight_decay=0.01,
    label_names=["labels","cross_labels"]
)


trainer = Trainer(
    model=vb_model,
    args=training_args,
    train_dataset=train_dataset,
    eval_dataset=test_dataset,
    compute_metrics=build_compute_metrics_fn(text_inputs=data_inputs["test"],pairs=test_pairs),
)
trainer.train()

# output = trainer.predict(test_dataset=test_dataset)

# save results
with open(output_result_file,"a",encoding="utf-8") as f:
    model_para = dict()
    model_para["dataset_type"] = dataset_type
    model_para["text_model"] = text_model_name
    model_para["image_model"] = image_model_name
    model_para["batch_size"] = batch_size
    model_para["alpha"] = alpha
    model_para["beta"] = beta
    f.write("参数:"+str(model_para) + "\n")
    f.write("multi: "+ str(best_metric)+"\n")
    f.write("text: "+ str(text_best_metric)+"\n")
    f.write("\n")

import numpy as np
from sklearn.manifold import TSNE
import matplotlib.pyplot as plt

# -------------------------- 1. 模拟/加载数据 --------------------------
# 假设已获取两个数据集的高维特征和标签（实际需替换为真实数据）
# 示例：生成模拟数据（实际需加载自己的多模态特征）
np.random.seed(42)  # 固定随机种子保证可复现
# TWITTER-15数据集：1000个样本，每个样本是128维的多模态特征
feat_15 = np.random.randn(1000, 128)  # 高维特征
label_15 = np.random.choice([0, 1, 2], 1000, p=[0.3, 0.4, 0.3])  # 标签：0=negative,1=neutral,2=positive
# TWITTER-17数据集：1200个样本，每个样本是128维的多模态特征
feat_17 = np.random.randn(1200, 128)
label_17 = np.random.choice([0, 1, 2], 1200, p=[0.3, 0.4, 0.3])


# -------------------------- 2. T-SNE降维 --------------------------
def tsne_reduce(features):
    """将高维特征降维到二维"""
    tsne = TSNE(n_components=2,  # 降维到2维
                perplexity=30,   # 邻域大小（通常5-50）
                random_state=42, # 固定随机种子
                learning_rate=200)
    return tsne.fit_transform(features)

# 对两个数据集的特征分别降维
tsne_15 = tsne_reduce(feat_15)
tsne_17 = tsne_reduce(feat_17)


# -------------------------- 3. 绘制可视化图 --------------------------
# 设置颜色和标签映射
colors = ['red', 'yellow', 'blue']  # 对应negative/neutral/positive
labels = ['negative', 'neutral', 'positive']

# 创建子图（1行2列，对应两个数据集）
fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(12, 5))

# 绘制TWITTER-15的散点图
for i in range(3):
    mask = (label_15 == i)
    ax1.scatter(tsne_15[mask, 0], tsne_15[mask, 1], 
                c=colors[i], label=labels[i], s=10, alpha=0.7)
ax1.set_title('TWITTER-15')
ax1.legend()

# 绘制TWITTER-17的散点图
for i in range(3):
    mask = (label_17 == i)
    ax2.scatter(tsne_17[mask, 0], tsne_17[mask, 1], 
                c=colors[i], label=labels[i], s=10, alpha=0.7)
ax2.set_title('TWITTER-17')
ax2.legend()

# 调整布局并保存/显示
plt.tight_layout()
plt.savefig('图5-9_TWITTER多模态特征可视化.png', dpi=300)  # 保存高清图
plt.show()