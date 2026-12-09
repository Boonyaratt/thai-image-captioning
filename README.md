# Thai image captioning

How much of a scene can THAI-BLIP-2 describe before its Thai caption cuts off?

Super AI Engineer · [Explore the notebook](notebooks/main.ipynb)

## A caption from the saved run

Cell 11 generated “พระพุทธรูปสีดำที่ตั้งอยู่บนโต๊ะบูชาอยู่ภายในศาลาและ” for val/val/travel/00000.jpg. The trailing “และ” means “and” and shows where this short generation ends mid-phrase. Open that cell with the competition image to see the image and its caption together. The saved run has no aggregate captioning score.

## How pixels become Thai text

![English gloss of the subject, scene and unfinished ending in the saved Thai caption.](figures/technical-detail.png)

The notebook loads the processor and conditional-generation model from `kkatiz/THAI-BLIP-2`. In the BLIP-2 architecture, a vision encoder represents the image as features. A query transformer (Q-Former) reads those features through learned queries, and the projected output conditions the language model.

Cell 10 sets the image token index to 0 and aligns the model’s beginning-of-sequence ID with the tokenizer. In cell 11 the processor prepares image tensors for bfloat16 inference. Generation allows up to 20 new tokens, and decoding removes special tokens. The saved sentence mentions a black Buddha statue, an altar table and a pavilion, then ends with the conjunction “และ”. That ending is visible in the output. The notebook does not record which stopping condition fired.

## A shareable input

![A labeled small-flowered cranesbill seedling](figures/sample-seedling.png)

This is a separate input for a fresh model run. After loading THAI-BLIP-2, run the final notebook cell to display this photograph alongside the caption it generates. The archived caption above belongs to the challenge image.

Image © 2014 Mads Dyrmann, Peter Christiansen, University of Southern Denmark and Aarhus University. Re-encoded as PNG. [Original dataset](https://vision.eng.au.dk/plant-seedlings-dataset/) · [CC BY-SA 4.0](https://creativecommons.org/licenses/by-sa/4.0/) · [Sample file](https://github.com/csstarfish/Adv-Machine-Learning/blob/main/SmallfloweredCranesbill.png) · [Giselsson et al. (2017)](https://arxiv.org/abs/1711.05458)

## How it works

I used the Thai image-captioning challenge to generate one Thai caption per image ID. The training notebook references the Season 6 brief and downloads the image archive from the Image Processing competition.

The processor converts an RGB image to model inputs. THAI-BLIP-2 generates Thai tokens, and the decoder removes special tokens before writing the caption next to the image ID.

```mermaid
flowchart TD
    n0["Image"]
    n1["BLIP-2 processor"]
    n2["THAI-BLIP-2 generation"]
    n3["Decode token IDs"]
    n4["Thai caption"]
    n0 --> n1
    n1 --> n2
    n2 --> n3
    n3 --> n4
```

## Challenge brief

Both the Season 6 challenge and the Image Processing competition appear in Kaggle Work. Their data pages list train/, val/, test/ and sample_submission.csv. The notebook downloads the Image Processing archive. The Season 6 leaderboard uses BLEU for submitted Thai captions.

The deliverable is one generated Thai caption per test image ID. BLEU measures overlap between generated word sequences and reference captions, so a plausible paraphrase can score differently from the reference wording. The saved caption in Results illustrates decoder output. Computing a BLEU score requires reference captions as well.

- [Season 6 challenge brief](https://www.kaggle.com/competitions/super-ai-engineer-ss-6-thai-language-image-captioning) · [Season 6 data](https://www.kaggle.com/competitions/super-ai-engineer-ss-6-thai-language-image-captioning/data)
- [Image Processing challenge brief](https://www.kaggle.com/competitions/image-processing-thai-language-image-captioning) · [Image archive used by the notebook](https://www.kaggle.com/competitions/image-processing-thai-language-image-captioning/data)
- [THAI-BLIP-2 model](https://huggingface.co/kkatiz/THAI-BLIP-2)

## Run the project

Extract the challenge images in /content and enable a GPU with bfloat16 support. Run the model setup and single-image example, then the batch cells to generate submission.csv. The illustrated input file is distributed through the challenge.

[Main notebook](notebooks/main.ipynb)

Archived source: `BLIP_image_captioning_final.ipynb`. Cell numbers refer to the saved notebook order.
