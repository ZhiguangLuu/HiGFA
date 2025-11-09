import logging
import torch
import torch.nn.functional as F
from torchvision import transforms
from fgvc.models import WSDAN_CAL
from transformers import AutoModelForImageClassification

def import_dataset_config(dataset):
    if dataset in ['planes', 'planes_biased']: import fgvc.configs.config_planes as config
    elif dataset == 'cars': import fgvc.configs.config_cars as config
    elif dataset == 'dtd': import fgvc.configs.config_dtd as config
    elif dataset == 'compcars': import fgvc.configs.config_compcars as config
    elif dataset == 'compcars-parts': import fgvc.configs.config_compcars_parts as config
    elif dataset == 'cub': import fgvc.configs.config_cub as config
    elif dataset == 'dogs': import fgvc.configs.config_dogs as config
    else: raise ValueError('Unsupported dataset {}'.format(dataset))
    return config


def classifier_guidance_init(dataset):
    config = import_dataset_config(dataset)
    # config.net = 'resnet50'
    if dataset == 'cub':
        config.ckpt = 'all_utils/checkpoints/cub/cub.pth'
        num_classes = 200
    elif dataset == 'planes':
        config.ckpt = 'all_utils/checkpoints/planes/planes.pth'
        num_classes = 100
    elif dataset == 'cars':
        config.ckpt = 'all_utils/checkpoints/cars/cars.pth'
        num_classes = 196
    elif dataset == 'dtd':
        config.ckpt = 'all_utils/checkpoints/dtd/dtd.pth'
        num_classes = 47
    elif dataset == 'dogs':
        config.ckpt = 'all_utils/checkpoints/dogs/dogs.pth'
        num_classes = 120
    elif dataset == 'compcars-parts':
        config.ckpt = 'all_utils/checkpoints/compcars/compcars-parts.pth'
        num_classes = 431
    
    classifier = WSDAN_CAL(num_classes=num_classes, M=config.num_attentions, net=config.net, pretrained=True)
    checkpoint = torch.load(config.ckpt, weights_only=False)
    state_dict = checkpoint['state_dict']
    new_state_dict = {}
    for k,v in state_dict.items(): new_state_dict[k.replace('_orig_mod.', '')] = v
    classifier.load_state_dict(new_state_dict)
    logging.info('Network loaded from {}'.format(config.ckpt))
    return classifier

def classifier_guidance_init_few_shot4(dataset):
    config = import_dataset_config(dataset)
    config.net = 'resnet50'
    if dataset == 'cub':
        config.ckpt = 'logs/cub/0fewshot/2025_0426_1426_45_baseline/model_bestacc.pth'
        num_classes = 200
    elif dataset == 'planes':
        config.ckpt = 'logs/planes/0fewshot/2025_0426_1748_41_baseline/model_bestacc.pth'
        num_classes = 100
    elif dataset == 'cars':
        config.ckpt = 'logs/cars/0fewshot/2025_0426_1748_41_baseline/model_bestacc.pth'
        num_classes = 196
    # elif dataset == 'dtd':
    #     config.ckpt = 'all_utils/checkpoints/dtd/dtd.pth'
    #     num_classes = 47
    elif dataset == 'dogs':
        config.ckpt = 'logs/dogs/0fewshot/2025_0426_1427_25_baseline/model_bestacc.pth'
        num_classes = 120
    # elif dataset == 'compcars-parts':
    #     config.ckpt = 'all_utils/checkpoints/compcars/compcars-parts.pth'
    #     num_classes = 431
    
    classifier = WSDAN_CAL(num_classes=num_classes, M=config.num_attentions, net=config.net, pretrained=True)
    checkpoint = torch.load(config.ckpt, weights_only=False)
    state_dict = checkpoint['state_dict']
    new_state_dict = {}
    for k,v in state_dict.items(): new_state_dict[k.replace('_orig_mod.', '')] = v
    classifier.load_state_dict(new_state_dict)
    logging.info('Network loaded from {}'.format(config.ckpt))
    return classifier

def classifier_guidance_init_few_shot8(dataset):
    config = import_dataset_config(dataset)
    config.net = 'resnet50'
    if dataset == 'cub':
        config.ckpt = 'logs/cub/0fewshot/baseline/2025_0428_2323_49_baseline-8-shot-few_shot8/model_bestacc.pth'
        num_classes = 200
    elif dataset == 'planes':
        config.ckpt = 'logs/planes/0fewshot/baseline/2025_0428_2320_57_baseline-8-shot-few_shot8/model_bestacc.pth'
        num_classes = 100
    elif dataset == 'cars':
        config.ckpt = 'logs/cars/0fewshot/baseline/2025_0428_2331_17_baseline-8-shot-few_shot8/model_bestacc.pth'
        num_classes = 196
    # elif dataset == 'dtd':
    #     config.ckpt = 'all_utils/checkpoints/dtd/dtd.pth'
    #     num_classes = 47
    elif dataset == 'dogs':
        config.ckpt = 'logs/dogs/0fewshot/baseline/2025_0428_2315_57_baseline-8-shot-few-shot-8/model_bestacc.pth'
        num_classes = 120
    # elif dataset == 'compcars-parts':
    #     config.ckpt = 'all_utils/checkpoints/compcars/compcars-parts.pth'
    #     num_classes = 431
    
    classifier = WSDAN_CAL(num_classes=num_classes, M=config.num_attentions, net=config.net, pretrained=True)
    checkpoint = torch.load(config.ckpt, weights_only=False)
    state_dict = checkpoint['state_dict']
    new_state_dict = {}
    for k,v in state_dict.items(): new_state_dict[k.replace('_orig_mod.', '')] = v
    classifier.load_state_dict(new_state_dict)
    logging.info('Network loaded from {}'.format(config.ckpt))
    return classifier

def classifier_guidance_init_few_shot16(dataset):
    config = import_dataset_config(dataset)
    config.net = 'resnet50'
    if dataset == 'cub':
        config.ckpt = 'logs/cub/0fewshot/baseline/2025_0428_2353_20_baseline-16-shot-few_shot16/model_bestacc.pth'
        num_classes = 200
    elif dataset == 'planes':
        config.ckpt = 'logs/planes/0fewshot/baseline/2025_0428_2344_55_baseline-16-shot-few_shot16/model_bestacc.pth'
        num_classes = 100
    elif dataset == 'cars':
        config.ckpt = 'logs/cars/0fewshot/baseline/2025_0429_0007_00_baseline-16-shot-few_shot16/model_bestacc.pth'
        num_classes = 196
    # elif dataset == 'dtd':
    #     config.ckpt = 'all_utils/checkpoints/dtd/dtd.pth'
    #     num_classes = 47
    elif dataset == 'dogs':
        config.ckpt = 'logs/dogs/0fewshot/baseline/2025_0428_2333_45_baseline-16-shot-few-shot-16/model_bestacc.pth'
        num_classes = 120
    # elif dataset == 'compcars-parts':
    #     config.ckpt = 'all_utils/checkpoints/compcars/compcars-parts.pth'
    #     num_classes = 431
    
    classifier = WSDAN_CAL(num_classes=num_classes, M=config.num_attentions, net=config.net, pretrained=True)
    checkpoint = torch.load(config.ckpt, weights_only=False)
    state_dict = checkpoint['state_dict']
    new_state_dict = {}
    for k,v in state_dict.items(): new_state_dict[k.replace('_orig_mod.', '')] = v
    classifier.load_state_dict(new_state_dict)
    logging.info('Network loaded from {}'.format(config.ckpt))
    return classifier

def classifier_guidance_init_hf(dataset):
    if dataset == 'cub':
        model_name = "anonauthors/cub200-ViT-b32"
    elif dataset == 'planes':
        model_name = "anonauthors/fgvc_aircraft-ViT-b32"
    elif dataset == 'cars':
        model_name = "anonauthors/stanford_cars-ViT-b32"
    elif dataset == 'dtd':
        model_name = "anonauthors/dtd-ViT-b32"
    elif dataset == 'dogs':
        model_name = "anonauthors/stanford_dogs-ViT-b32"
    elif dataset == 'compcars-parts':
        raise NotImplementedError
    
    classifier = AutoModelForImageClassification.from_pretrained(model_name)
    logging.info('Network loaded from {}'.format(model_name))
    return classifier

if __name__ == '__main__':
    classifier_guidance_init('cub', 200)