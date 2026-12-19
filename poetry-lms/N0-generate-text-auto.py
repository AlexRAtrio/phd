# # Notebook N0 : Génération directe avec le modèle GPT-2

# Ce notebook montre comment générer du texte avec un modèle GPT-2 pré-entraîné.  Le modèle est celui fourni par Huggingface (https://huggingface.co/gpt2).  Il a été ensuite adapté (*fine-tuned*) par continuation de l'entraînement sur un corpus de poèmes en anglais.  Ce travail a été fait par Teo Ferrari, dans le cadre de son mémoire de bachelor à la HEIG-VD, supervisé par Andrei Popescu-Belis.

# Le notebook nécessite l'installation du package Transformers (`pip install transformers`), puis le téléchargement du modèle GPT-2 depuis https://drive.switch.ch/index.php/s/ICq06PM0od7cjrD (prendre uniquement `gpt2-poetry-model-crpo.zip` et le décompresser à un emplacement qui devra être indiqué à la `pipeline`). 

# La génération est très simple : elle permet de générer une continuation aléatoire probable d'un texte donné en entrée, jusqu'à une longueur maximale donnée (comptée en mots ou plus exactement en fragments de mots calculés par [SentencePiece](https://github.com/google/sentencepiece)).

from transformers import pipeline, GPT2Tokenizer, GPT2LMHeadModel

import time

LENGTH = 10000


poem_generator = pipeline('text-generation', model='../models/gpt2-poetry-model-crpo', tokenizer='gpt2') # change path!

tick = time.perf_counter()
# print(poem_generator('<start>', max_length = LENGTH)[0]['generated_text'])
with open("unconstrained_text_gen.txt", "a") as f:
    text = poem_generator('<start>', max_length = LENGTH)[0]['generated_text']
    f.write(text)
tock = time.perf_counter()

print(f"{round((tock-tick)/60,2)} minutes to generate {LENGTH} tokens")