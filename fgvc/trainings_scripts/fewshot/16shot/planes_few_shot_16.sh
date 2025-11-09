#!/bin/bash
timestamp=$(date +"%Y-%m-%d_%H-%M-%S")

############################################################################################################
# Define the hyperparameter values

dataset="planes"
net="resnet50"
gpu_id="1"
aug_json="data/FGVC-Aircraft/fgvc-aircraft-2013b/data/aug_data/controlnet/sd_v1.5/v1-res_512-num_2-cfg_7.5-cg_20.0-control_1.0-num_inf_steps_30_low_120_high_200_ctrlflip_ctrl10/gpt-meta_class_prompt_w_sub_class_artistic_prompts_p_0.5_seed_1/semantic_filtering-model_confidence_based_filtering_top_10_classes-aug.json"
run_name="ours-16-shot"
stop_aug_after_epoch=("1000")
# iterate over
seeds=("1" "2" "3")
train_sample_ratios=("1.0")
few_shot_k=("16")

special_augs=("classic")
aug_sample_ratios=("0.6")
limit_aug_per_image=("2")
run_name_to_use="$run_name-few_shot$few_shot_k"


############################################################################################################


CUDA_VISIBLE_DEVICES=7 python fgvc/train.py --seed 1 --train_sample_ratio 1.0 --logdir logs/$dataset/0fewshot/ours/$run_name_to_use --special_aug $special_augs --aug_json $aug_json --aug_sample_ratio $aug_sample_ratios --dataset $dataset --stop_aug_after_epoch $stop_aug_after_epoch --limit_aug_per_image 2 --net $net --few_shot $few_shot_k 



###############################################################################################################################################################





echo "Finished running all the trainings"
