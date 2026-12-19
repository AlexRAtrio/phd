import torch
import pandas as pd
import os
import numpy as np
from tqdm import tqdm
import pickle
import time
from torch.nn import CosineSimilarity as cossim
import sys
sys.path.insert(0, "../../..")
from utils.utils import get_elapsed_time


# path containing the checkpoints to measure
model_path = "$WORKSPACE/unisub/experiments/WP1/1_Benchmarking/experiments/v2/AAL_nrc-cnrc_system4/models/"
# model_path = "$WORKSPACE/unisub/models/simple_multilingual/hsb_de_en_usersymbols/"

# get list containing absolute paths of sorted (less2more) checkpoints to compare
all_models = sorted(
        [f"{model_path}{i}"
         for i in os.listdir(f"{model_path}")
         if ".pt" in i],
        key=lambda x: int(x.split("_")[-1][:-3]))

# get names of matrices from inspect_weights.ipynb.
# this is a very blunt list of **all** matrices in checkpoint["model"], a total of 260 matrices.
# As long as architecture is the same this shouldn't change.
with open("weight_matrices_names.txt", "r") as f:
    matrices = f.read().split("\n")[:-1]    

# initialize dictionary of delta: len(matrices): (nb_checkpoints-1, 1). For each matrix, change between checkpoint_i and checkpoint_{i+1}.
# We are prepending a "pos_" to each matrix so that we can know correct order, just in case.
nb_checkpoints = len(all_models)
matrices_dictionary = {f"{pos}_{k}": torch.zeros((nb_checkpoints-1,1)) for pos,k in enumerate(matrices)}
print(f"Storing change in dictionary with shape {len(matrices_dictionary)}: ({matrices_dictionary['0_encoder.embeddings.make_embedding.emb_luts.0.weight'].shape})")


# distance / similarity meatrics
def norm_difference (x, y):
    return torch.linalg.norm(x - y)

def cosine_similarity (x, y, dim=1):
    cos = cossim(dim=dim, eps=1e-6)
    return cos(x, y)


def compare_weight_change (outfilename, overwrite=False):
    
    if os.path.isfile(outfilename) and not overwrite:
        return print(f"file {outfilename} already exists, aborting!")
    

    # device = "cpu"
    device = "cuda:0"
    # init: start with the second checkpoint and compare change with previous (first checkpoint)
    current_pos = 1
    previous = torch.load(all_models[0])
    
    for i in tqdm(range(current_pos, (len(all_models)))):
        
        current = torch.load(all_models[current_pos])
        
        # get per-layer diff
        for matrix in matrices_dictionary:
            # don't get the "n_" at the beginning
            matrix_name = "_".join(matrix.split("_")[1:])
            
            current_matrix = current["model"][matrix_name].to(device)
            previous_matrix = previous["model"][matrix_name].to(device)
            # print(f"\n\tChange between {current_matrix.shape} & {previous_matrix.shape}")
            
            # norm difference
            # delta = norm_difference(current_matrix, previous_matrix)
            # cosine similarity
            if current_matrix.dim() == 1:
                dimension = 0
            else:
                dimension = 1
            delta = cosine_similarity(current_matrix, previous_matrix, dim=dimension).mean()
            # print("\n\tCurrent delta:", delta)
            
            # log change
            matrices_dictionary[matrix][current_pos-1] = delta
            
        current_pos += 1
        previous = current
        
    with open(f'{outfilename}', 'wb') as handle:
        pickle.dump(matrices_dictionary, handle, protocol=pickle.HIGHEST_PROTOCOL)
        print("file written!")


tick = time.perf_counter()
compare_weight_change("system4_matrices_dictionary_csm.pickle")
get_elapsed_time(tick, time.perf_counter())