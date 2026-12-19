from transformers import pipeline, GPT2Tokenizer, GPT2LMHeadModel
from tqdm import tqdm
import warnings
warnings.filterwarnings('ignore')


DEVICE = 1 # -1 for CPU, 0 to n for CUDA devices (like a NIVDIA GPU)

# MODEL = "gpt2" # GPT2 from scratch
MODEL = "../../models/gpt2-poetry-model-crpo" # fine-tuned GPT2

tokenizer = GPT2Tokenizer.from_pretrained("gpt2")
poem_generator = pipeline('text-generation', model=MODEL, tokenizer='gpt2', pad_token_id=tokenizer.eos_token_id, device = DEVICE)

for i in tqdm(range(300)):
    # with open("gpt_unconstrained", "a") as f:
    with open("gpt_finetuned_unconstrained", "a") as f:
        text = poem_generator("",
                              max_length = 1000,
                             )[0]['generated_text']

        text = text + "\n####\n"
        f.write(text)
