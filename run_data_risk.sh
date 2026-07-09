#!/bin/bash
cd ~/TraceDet-



CUDA_VISIBLE_DEVICES=1 python -m DLM_generate.generate_risk_interoutput --dataset triviaqa --task train --generate_task risk --gen_length 128 > logs_risk/triviaqa_train_risk_ent.log 2>&1
CUDA_VISIBLE_DEVICES=0 python -m DLM_generate.generate_risk_interoutput --dataset triviaqa --task val --generate_task risk --gen_length 128 > logs_risk/triviaqa_val_risk_ent.log 2>&1
CUDA_VISIBLE_DEVICES=0 python -m DLM_generate.generate_risk_interoutput --dataset triviaqa --task test --generate_task risk --gen_length 128 > logs_risk/triviaqa_test_risk_ent.log 2>&1




wait
