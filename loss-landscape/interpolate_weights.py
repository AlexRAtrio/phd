import torch
import pandas as pd
import os
import numpy as np
from tqdm import tqdm
# from tqdm.notebook import tqdm
import pickle
import time
from torch.nn import CosineSimilarity as cossim

import sys
sys.path.insert(0, "../")
from utils.utils import get_elapsed_time, run

from sklearn.decomposition import PCA
import matplotlib.pyplot as plt
from scipy.interpolate import interp1d
from torch import lerp 
from copy import deepcopy

# (alpha 1.5) # 

SOURCE_CHECKPOINTS = "$WORKSPACE/unisub/models/simple_multilingual/hsb_de_en_usersymbols"
original_model = SOURCE_CHECKPOINTS.split("/")[-1]


# interpolation function
def interp (alpha, theta_t, theta_t1):
    return (alpha*theta_t1) + ((1-alpha)*theta_t)


# interpolate theta_t2 weights
def interp_weights (alpha, path_theta_t, path_theta_t1, interp_checkpoint, outfilename=None, outfolder=None, modelname=None):
    
    # interp_checkpoint = int(path_theta_t.split("_")[-1][:-3]) + 2500
    # print(f"Interpolating checkpoint {interp_checkpoint}")
    
    # print("loading models...")
    theta_t = torch.load(path_theta_t)
    theta_t1 = torch.load(path_theta_t1)
    theta_t2_interp = deepcopy(theta_t1)   
    # theta_t2 = torch.load(path_theta_t2)
    # print("done loading models!")
    
    keys = [key for key in theta_t["model"].keys()]
    for layer in keys:
        theta_t2_interp["model"][layer] = interp(alpha, theta_t["model"][layer], theta_t1["model"][layer])
        
    keys = [key for key in theta_t["generator"].keys()]
    for layer in keys:
        theta_t2_interp["generator"][layer] = interp(alpha, theta_t["generator"][layer], theta_t1["generator"][layer])
    
    # print(f"saving {interp_checkpoint}.pt")
    # torch.save(theta_t2_interp,
    #            f"{outfolder}/{modelname}_step_{interp_checkpoint}.pt",
    #           )
    
    if not outfilename:
        outfilename = f"{outfolder}/{modelname}_step_{interp_checkpoint}.pt"
    
    torch.save(theta_t2_interp,
               outfilename,
              )

    
    return


def predict_interp(outfolder, modelname, sigma=1, alpha=1.5, ):
    # how often we saved checkpoints, introduce manually
    i = 2500
    
    all_models = sorted(
    [f"{i.split('_')[-1][:-3]}" for i in os.listdir(f"{SOURCE_CHECKPOINTS}") if ".pt" in i],
    key=lambda x: int(x.split("_")[-1][:-3]))
    
    T = len(all_models) + 1
    checkpoints_iter = range(i*sigma, T*i, i)
    
    # copy config file    
    config = (SOURCE_CHECKPOINTS.replace("models", "configs"))+".yaml"
    out_config = outfolder.replace("models", "configs") + ".yaml"
    cmd = f"cp {config} {out_config}".split()
    run(cmd)
    
    # copy trainlog
    cmd = f"cp {SOURCE_CHECKPOINTS}/train_log {outfolder}/train_log".split()
    run(cmd)
    # copy first checkpoints
    # checkpoints_to_start = all_models[:sigma-1]
    # print(f"copying {len(checkpoints_to_start)} initial checkpoints!")
    # for checkpoint in checkpoints_to_start:
    #     cmd = f"cp {SOURCE_CHECKPOINTS}/{original_model}_step_{checkpoint}.pt \
    #     {outfolder}/{modelname}_step_{checkpoint}.pt"
    #     run(cmd.split())
        
    for pos, t in tqdm(enumerate(checkpoints_iter)):
        
        if pos % sigma == 0:
            # predict checkpoint            
            # print(f"checkpoint{t} - special")
            
            interp_weights (alpha,
                            # f"{outfolder}/{modelname}_step_{t-(i*2)}.pt",
                            f"{SOURCE_CHECKPOINTS}/{original_model}_step_{t-(i*2)}.pt",
                            # f"{outfolder}/{modelname}_step_{t-(i)}.pt",
                            f"{SOURCE_CHECKPOINTS}/{original_model}_step_{t-(i)}.pt",
                            t,
                            outfilename=None,
                            outfolder=outfolder, modelname=modelname)
            
            with open(f"{OUTFOLDER}/interpolated_checkpoints", "a") as f:
                f.write(str(t) + "\n")
            
        else:
            # normal checkpoint
            # cmd = f"cp {SOURCE_CHECKPOINTS}/{SOURCE_CHECKPOINTS.split('/')[-1]}_step_{t}.pt \
            # {outfolder}/{modelname}_step_{t}.pt".split()
            # run(cmd)
            pass
    
    return



if __name__ == '__main__':
    
    OUTFOLDER = "$WORKSPACE/loss/models/simple_multilingual/hsb_de_en_usersymbols_sigma5"
    modelname = OUTFOLDER.split("/")[-1]
    
    if not os.path.exists(f"{OUTFOLDER}"):
        os.makedirs(f"{OUTFOLDER}")
        with open(f"{OUTFOLDER}/interpolated_checkpoints", "w") as f:
            pass
    
    # predict_interp(OUTFOLDER, modelname,
    #                sigma=5, alpha=1.5)
    
    for a in [1.15, 1.25, 1.75, 2]:
        interp_weights (a,
                        f"{SOURCE_CHECKPOINTS}/hsb_de_en_usersymbols_step_132500.pt",
                        f"{SOURCE_CHECKPOINTS}/hsb_de_en_usersymbols_step_135000.pt",
                        137500,
                        outfilename=f"{OUTFOLDER}/{modelname}_step_{137500}_{a}.pt")