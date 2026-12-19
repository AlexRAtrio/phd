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
sys.path.insert(0, "../../")
from utils.utils import get_elapsed_time

from sklearn.decomposition import PCA
import matplotlib.pyplot as plt
from scipy.interpolate import interp1d
from torch import lerp 
from copy import deepcopy

# (alpha 0.5) # 

SOURCE_CHECKPOINTS = "$WORKSPACE/unisub/models/simple_multilingual/hsb_de_en_usersymbols"
OUTFOLDER = "$WORKSPACE/loss/models/simple_multilingual/hsb_de_en_usersymbols_predict"
modelname = OUTFOLDER.split("/")[-1]


# interpolation function
def interp (alpha, theta_t, theta_t1):
    return (alpha*theta_t) + ((1-alpha)*theta_t1)


# get groupings of theta_t, theta_t1, theta_t2 checkpoints
def organize_ensembles(modelname, ensemble_nb, checkpoints):

    print(f"Selecting {checkpoints} of checkpoints with ensemble {ensemble_nb}.")
    
    all_models = sorted(
        [f"{modelname}/{i}" for i in os.listdir(f"{modelname}") if ".pt" in i],
        key=lambda x: int(x.split("_")[-1][:-3]))
    
    ensembles = []
    for pos, model in enumerate(all_models):
        if pos < ensemble_nb:
            ensembles.append(" ".join(all_models[:pos+1]))
        else:
            ensembles.append(" ".join(all_models[pos-ensemble_nb:pos+1]))

    # in case we only want a selection of checkpoints
    if checkpoints != "all":
        indices = np.array(eval(checkpoints))
        ensembles = np.array(ensembles)[indices]
    
    ensembles_len = len(ensembles)
    ensembles_printable = "\n".join(ensembles)
    
    print(f"Evaluating {ensembles_len} models out of {len(all_models)}\n")
    
    return ensembles


groupings = organize_ensembles(SOURCE_CHECKPOINTS,
                   2,
                   "all")[2:]
groupings = [f.split() for f in groupings]
# ../../unisub/models/simple_multilingual/hsb_de_en_usersymbols/hsb_de_en_usersymbols_step_2500.pt
# ../../unisub/models/simple_multilingual/hsb_de_en_usersymbols/hsb_de_en_usersymbols_step_5000.pt
# ../../unisub/models/simple_multilingual/hsb_de_en_usersymbols/hsb_de_en_usersymbols_step_7500.pt


# interpolate theta_t1 weights
def interp_weights (alpha, path_theta_t, path_theta_t1, path_theta_t2):
    
    interp_checkpoint = int(path_theta_t.split("_")[-1][:-3]) + 2500
    print(f"Interpolating checkpoint {interp_checkpoint}")
    
    print("loading models...")
    theta_t = torch.load(path_theta_t)
    # theta_t1 = torch.load(path_theta_t1)
    theta_t1_interp = deepcopy(theta_t)    
    theta_t2 = torch.load(path_theta_t2)
    print("done loading models!")
    
    keys = [key for key in theta_t["model"].keys()]
    for layer in keys:
        theta_t1_interp["model"][layer] = interp(alpha, theta_t["model"][layer], theta_t2["model"][layer])
        
    keys = [key for key in theta_t["generator"].keys()]
    for layer in keys:
        theta_t1_interp["generator"][layer] = interp(alpha, theta_t["generator"][layer], theta_t2["generator"][layer])
    
    print(f"saving {interp_checkpoint}.pt")
    torch.save(theta_t1_interp,
               f"{OUTFOLDER}/{modelname}_step_{interp_checkpoint}.pt",
              )
    
    return


if __name__ == '__main__':

    for t, t1, t2 in tqdm(groupings):
        
        interp_weights(0.5, t, t1, t2)