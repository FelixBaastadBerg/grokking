#!/usr/bin/env bash

# TRAIN FRACTION SWEEP (one at a time)
# ==================================
python grokking_experiments.py --lr 0.02 --num_epochs 80000 --log_frequency 1000 --device cpu --train_fraction 0.4 --loss_function stablemax --cross_entropy_dtype float64 --beta2 0.999 --weight_decay 0
python grokking_experiments.py --lr 0.02 --num_epochs 80000 --log_frequency 1000 --device cpu --train_fraction 0.4 --loss_function stablemax --cross_entropy_dtype float64 --beta2 0.999 --weight_decay 0.03 
python grokking_experiments.py --lr 0.02 --num_epochs 80000 --log_frequency 1000 --device cpu --train_fraction 0.4 --loss_function stablemax --cross_entropy_dtype float64 --beta2 0.999 --weight_decay 0.003
python grokking_experiments.py --lr 0.02 --num_epochs 80000 --log_frequency 1000 --device cpu --train_fraction 0.4 --loss_function stablemax --cross_entropy_dtype float64 --beta2 0.999 --weight_decay 0.0003 

python grokking_experiments.py --lr 0.02 --num_epochs 80000 --log_frequency 1000 --device cpu --train_fraction 0.42 --loss_function stablemax --cross_entropy_dtype float64 --beta2 0.999 --weight_decay 0 
python grokking_experiments.py --lr 0.02 --num_epochs 80000 --log_frequency 1000 --device cpu --train_fraction 0.42 --loss_function stablemax --cross_entropy_dtype float64 --beta2 0.999 --weight_decay 0.03 
python grokking_experiments.py --lr 0.02 --num_epochs 80000 --log_frequency 1000 --device cpu --train_fraction 0.42 --loss_function stablemax --cross_entropy_dtype float64 --beta2 0.999 --weight_decay 0.003
python grokking_experiments.py --lr 0.02 --num_epochs 80000 --log_frequency 1000 --device cpu --train_fraction 0.42 --loss_function stablemax --cross_entropy_dtype float64 --beta2 0.999 --weight_decay 0.0003 

python grokking_experiments.py --lr 0.02 --num_epochs 80000 --log_frequency 1000 --device cpu --train_fraction 0.45 --loss_function stablemax --cross_entropy_dtype float64 --beta2 0.999 --weight_decay 0 
python grokking_experiments.py --lr 0.02 --num_epochs 80000 --log_frequency 1000 --device cpu --train_fraction 0.45 --loss_function stablemax --cross_entropy_dtype float64 --beta2 0.999 --weight_decay 0.03 
python grokking_experiments.py --lr 0.02 --num_epochs 80000 --log_frequency 1000 --device cpu --train_fraction 0.45 --loss_function stablemax --cross_entropy_dtype float64 --beta2 0.999 --weight_decay 0.003
python grokking_experiments.py --lr 0.02 --num_epochs 80000 --log_frequency 1000 --device cpu --train_fraction 0.45 --loss_function stablemax --cross_entropy_dtype float64 --beta2 0.999 --weight_decay 0.0003 

python grokking_experiments.py --lr 0.02 --num_epochs 80000 --log_frequency 1000 --device cpu --train_fraction 0.47 --loss_function stablemax --cross_entropy_dtype float64 --beta2 0.999 --weight_decay 0 
python grokking_experiments.py --lr 0.02 --num_epochs 80000 --log_frequency 1000 --device cpu --train_fraction 0.47 --loss_function stablemax --cross_entropy_dtype float64 --beta2 0.999 --weight_decay 0.03 
python grokking_experiments.py --lr 0.02 --num_epochs 80000 --log_frequency 1000 --device cpu --train_fraction 0.47 --loss_function stablemax --cross_entropy_dtype float64 --beta2 0.999 --weight_decay 0.003
python grokking_experiments.py --lr 0.02 --num_epochs 80000 --log_frequency 1000 --device cpu --train_fraction 0.47 --loss_function stablemax --cross_entropy_dtype float64 --beta2 0.999 --weight_decay 0.0003 

 

