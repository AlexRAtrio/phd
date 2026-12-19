import sys
sys.path.insert(0, '..')
from utils.utils import run

# from utils import run
import pyonmttok
import os
import argparse


"""Receives name of model (folder) and port value (only necessary if we're training several models in the same machine in different gpus).
Calls build_vocab with -n_sample -1 (learn vocabulary from all training data), and assumes we have a configs/model.yaml file with all training info.
"""


##########################################################

# example training 3 models on 2 GPUs on port 1
# CUDA_VISIBLE_DEVICES=0 python train.py -m "de_cs/de_cs_tlm de_cs_mftrans de_cs_nsgtrans" -p 1


##########################################################


if __name__ == '__main__':  
    parser = argparse.ArgumentParser()
    
    parser.add_argument('-m', "--modelnames")
    parser.add_argument('-p', "--port")
    parser.add_argument('-v', "--build_vocab", default=False)
    args = parser.parse_args()
        
    MODELNAMES = args.modelnames.split(" ")
    PORT = args.port
    BUILD_VOCAB = args.build_vocab
    
    
for m in MODELNAMES:
    print(m, "\n")
    
    if BUILD_VOCAB:
        print("BUILDING VOCAB!")
        vocab = f"onmt_build_vocab -config configs/{m}.yaml -n_sample -1 ".split()
        run(vocab)

    else:
        if not os.path.exists(f"models/{m}"):
            os.makedirs(f"models/{m}")
            print(f"created directory models/{m}\n")
        if not os.path.exists(f"models/{m}/train_preds"):
            os.makedirs(f"models/{m}/train_preds")
            print(f"created directory models/{m}/train_preds\n")

    # print(f"models/{m}")
    train = f"onmt_train -config configs/{m}.yaml -master_port 1000{PORT}".split()
    # print(train)
    run(train)
