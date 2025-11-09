#!/bin/bash
timestamp=$(date +"%Y-%m-%d_%H-%M-%S")

############################################################################################################
# Define the hyperparameter values

dataset="dogs"
net="resnet50"
gpu_id="1"
aug_json="data/stanford_dogs/aug_data/controlnet/sd_v1.5/v1-res_512-num_2-cfg_7.5-cg_20.0-control_1.0-num_inf_steps_30_low_120_high_200_ctrlflip_ctrl10/gpt-meta_class_prompt_w_sub_class_seed_1/aug.json"
run_name="dogs-ours-bz16"
stop_aug_after_epoch=("1000")
# iterate over
train_sample_ratios=("1.0")
special_augs=("classic")
aug_sample_ratios=("0.4")
limit_aug_per_image_list=("2")
run_name_to_use="$run_name-$net"

############################################################################################################

# add to run name the net
echo "Running with aug_json: $aug_json and run_name: $run_name"

# set the gpu environment variable
# export CUDA_VISIBLE_DEVICES=$gpu_id

# Run the training 

CUDA_VISIBLE_DEVICES=7 python fgvc/train.py --seed 1 --train_sample_ratio 1.0 --logdir logs/$dataset/$run_name_to_use --special_aug classic --aug_json $aug_json --aug_sample_ratio 0.4 --dataset $dataset --stop_aug_after_epoch $stop_aug_after_epoch --limit_aug_per_image 2 --net $net --learning_rate 0.001 --batch_size 16
CUDA_VISIBLE_DEVICES=7 python fgvc/train.py --seed 1 --train_sample_ratio 1.0 --logdir logs/$dataset/$run_name_to_use --special_aug classic --aug_json $aug_json --aug_sample_ratio 0.4 --dataset $dataset --stop_aug_after_epoch $stop_aug_after_epoch --limit_aug_per_image 2 --net $net --learning_rate 0.0001 --batch_size 16
CUDA_VISIBLE_DEVICES=7 python fgvc/train.py --seed 1 --train_sample_ratio 1.0 --logdir logs/$dataset/$run_name_to_use --special_aug classic --aug_json $aug_json --aug_sample_ratio 0.4 --dataset $dataset --stop_aug_after_epoch $stop_aug_after_epoch --limit_aug_per_image 2 --net $net --learning_rate 0.01 --batch_size 16

###############################################################################################################################################################





echo "Finished running all the trainings"

