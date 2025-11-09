#!/bin/bash
timestamp=$(date +"%Y-%m-%d_%H-%M-%S")

############################################################################################################
# Define the hyperparameter values

dataset="dtd"
net="resnet50"
gpu_id="1"
aug_json="data/DTD/dtdataset/dtd/aug_data/controlnet/sd_v1.5/v1-res_512-num_2-cfg_7.5-cg_25.0-control_1.0-num_inf_steps_30_low_120_high_200_ctrlflip_ctrl10/txt2sentence-per_class_prompt_w_sub_class_seed_1/semantic_filtering-model_confidence_based_filtering_top_10_classes-aug.json"
run_name="ours-cg25"
stop_aug_after_epoch=("1000")
# iterate over
seeds=("1" "2" "3")
train_sample_ratios=("1.0")

if [ "$dataset" == "planes" ]; then
    special_augs=("classic")
    aug_sample_ratios=("0.4")
elif [ "$dataset" == "cars" ]; then
    special_augs=("classic-cutmix")
    aug_sample_ratios=("0.4")
elif [ "$dataset" == "compcars-parts" ]; then
    special_augs=("randaug-cutmix")
    aug_sample_ratios=("0.4")
elif [ "$dataset" == "cub" ]; then
    special_augs=("classic")
    aug_sample_ratios=("0.1")
elif [ "$dataset" == "dtd" ]; then
    special_augs=("classic-cutmix")
    aug_sample_ratios=("0.4")
elif [ "$dataset" == "planes_biased" ]; then
    special_augs=("classic")
    aug_sample_ratios=("0.4")
else
    echo "Dataset not recognized"
    exit 1
fi

# use aug ratio = 0 if u want to use the original dataset
# aug_sample_ratios=("0.0")

limit_aug_per_image_list=("2")
run_name_to_use="$run_name-$net"

############################################################################################################

# add to run name the net
echo "Running with aug_json: $aug_json and run_name: $run_name"

# set the gpu environment variable
# export CUDA_VISIBLE_DEVICES=$gpu_id

# Run the training 

CUDA_VISIBLE_DEVICES=0 python fgvc/train.py --seed 1 --train_sample_ratio 1.0 --logdir logs/$dataset/$run_name_to_use --special_aug classic --aug_json $aug_json --aug_sample_ratio 0.4 --dataset $dataset --stop_aug_after_epoch $stop_aug_after_epoch --limit_aug_per_image 2 --net $net &
CUDA_VISIBLE_DEVICES=1 python fgvc/train.py --seed 2 --train_sample_ratio 1.0 --logdir logs/$dataset/$run_name_to_use --special_aug classic --aug_json $aug_json --aug_sample_ratio 0.4 --dataset $dataset --stop_aug_after_epoch $stop_aug_after_epoch --limit_aug_per_image 2 --net $net &
CUDA_VISIBLE_DEVICES=2 python fgvc/train.py --seed 3 --train_sample_ratio 1.0 --logdir logs/$dataset/$run_name_to_use --special_aug classic --aug_json $aug_json --aug_sample_ratio 0.4 --dataset $dataset --stop_aug_after_epoch $stop_aug_after_epoch --limit_aug_per_image 2 --net $net
wait # Wait for the previous training process to finish before starting the next one

###############################################################################################################################################################





echo "Finished running all the trainings"

