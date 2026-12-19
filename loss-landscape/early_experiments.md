used for custom dataset: https://towardsdatascience.com/how-to-use-torchtext-for-neural-machine-translation-plus-hack-to-make-it-5x-faster-77f3884d95 

“experimentation.ipynb” has all the experimentation, I simplify it in mt.ipynb and .py

try to go back to the multi30k dataset: load it, write it into file, and load it as I would load the gl-en, tokenize with moses, and see if the scores are the same

- multi30 vanilla (original file, ): at 30 epochs, trainloss: 0.733, testloss: 1.669. Test BLEU: 35.48

  - [train again, why is it better and faster?] 2nd run with lr 0.0005->0.0001:
      - trainloss: 0.877, testloss: 1.797. Test BLEU: 35.32 (time: 17s x epoch)

- multi30 straight from torchtext with moses (changes with original file “vanilla” should be none): at 30 epochs, trainloss: 0.728, testloss: 1.722. Test BLEU: 36.22 (time: 17s x epoch)
  - 2nd run with lr 0.0005->0.0001:
    - trainloss: 0.919, testloss: 1.832. Test BLEU: 34.59 (time: 17s x epoch)
   
- multi30 written into file with moses: at 30 epochs, trainloss: 0.829, testloss: 1.716. Test BLEU: 35.41 (temps: 17s x epoch)
  - 2nd run with lr 0.0001:
    - trainloss: 0.825, testloss: 1.837. Test BLEU: 35.68 (temps: 17s x epoch)
   
- multi30k text spm (same as written, but substitute moses with trained sentencepiece 5k separately. src and trg separate): at 30 epochs, trainloss: 0.649, testloss: 1.584. Test BLEU: 37.90  (temps: 19s x epoch)
  - 2nd run with lr 0.0001:
    - trainloss: 0.692, testloss: 1.655. Test BLEU: 37.41  (temps: 20s x epoch)

- multi30k text spm_joint (same as spm, but newly trained joint 10k vocab): at 30 epochs, trainloss: 0.636 testloss: 1.652. Test BLEU: 36.71  (temps: 21s x epoch) [no shared embeddings]
  - 2nd run with same lr:
    - trainloss: 0.707, testloss: 1.645. Test BLEU: 36.54  (temps: 21s x epoch)
   
  - slightly lower scores, try with vocab of spm_joint_5k instead of 10k:
    - trainloss: 0.800, testloss: 1.610. Test BLEU: 35.41  (temps: 20s x epoch)

gl-en (scores should be between 16 and 19, with 30 min at 10 BLEU?) - although araabi gets like a 13

- spm_join_10k, lr 0.0005, :
trainloss: 2.026, testloss: 3.665. Test BLEU: 11.31  (temps: 17s x epoch) (vocab with 9248 - cutoff 100?)

- spm_join_10k_2, lr 0.0005, stricter cutoff of 80 tokens:
trainloss: 2.049, testloss: 3.740. Test BLEU: 10.58 (temps: 14s x epoch) (vocab 9199)

- spm_join_10k_5, lr 0.0005, train for longer (50 epochs):
trainloss: 2.645, testloss: 3.789. Test BLEU: 7.95 (temps: 23s x epoch)

- spm_join_10k_6, lr 0.00001, train for longer (100 epochs):
trainloss: 3.174, testloss: 3.938. Test BLEU: 9.42 (temps: 23s x epoch)

- spm_join_10k_7, lr 0.0001, train for longer (50 epochs):
trainloss: 3.036, testloss: 3.770. Test BLEU: 9.59 (temps: 23s x epoch)

architecture

- spm_join_10k_3, lr 0.0005, 6 layers (OOM, so batch size of 128/2) -> this only takes 4.5 Gb!:
trainloss: 5.693, testloss: 5.702. Test BLEU: 0 (temps: 30s x epoch)

- spm_join_10k_4, lr 0.0005, 6 layers (batch size 128/6 and max len of 85):
trainloss: 5.963, testloss: 5.923. Test BLEU: 0 (temps: 32s x epoch)

- gl-en_spm_join_10k_base: same architecture as in onmt, batch size 128/6, no max len. Now it seems to work better because I lower the lr a lot: 0.0005 -> 0.00001. This one’s val loss actually decreases, but probably needs a lot more time.
trainloss: 3.226, testloss: 3.933. Test BLEU: 8.90 (temps: 1.26min x epoch)

- gl-en_spm_join_10k_base_2: same but train for longer (50 epochs).
trainloss: 3.250, testloss: 3.871. Test BLEU: 9.53 (temps: 1.23min x epoch)

- gl-en_spm_join_10k_base_3: lr 0.00001, batch 35, dropout 0.3 (50 epochs) [with saved tabular datasets]
trainloss: 3.704, testloss: 3.977. Test BLEU: 7.21 (temps: 1.23min x epoch) (keeps lowering valid loss)

- (continued - plateaus at 70 epochs)
trainloss: 3.393, testloss: 3.906. Test BLEU: 8.19 (temps: 1.23min x epoch)

- gl-en_spm_join_10k_base_4: lr 0.0001, batch 35, dropout 0.1 (50 epochs) [with saved tabular datasets] (after 20 epochs val loss climbs up again)
trainloss: 3.245, testloss: 3.785. Test BLEU: 8.91 (temps: 1.23min x epoch) (keeps lowering valid loss)
