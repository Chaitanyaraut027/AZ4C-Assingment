# Research note (one page)

## 1. What I compared

How I measured: I tested on the **600 labelled reviews** in `data/reviews.csv` using **5-fold cross-validation** (so every review was tested unseen) and also checked a **450 train / 150 test** split. Speed was measured on 1,000 reviews on my laptop CPU.

| Approach | Theme accuracy | Sentiment accuracy | Cost per 1,000 reviews (time, money) | Notes |
| --- | --- | --- | --- | --- |
| Keywords and rules | 0.81 | 0.79 | ~49 ms, \$0 | Simple and fast, but misses typos (`app crased`), Hinglish, and sarcasm. |
| Trained model: TF-IDF + Naive Bayes | 0.82 | 0.88 | ~366 ms, \$0 | Good on sentiment, but mixes up similar complaint themes. |
| Trained model: Word + Char TF-IDF + LinearSVC | **0.88** | **0.89** | ~300 ms, \$0 | Best overall; character chunks handle spelling mistakes and Hinglish well. |
| AI model (`reviews/llm.py`) | Not run | Not run | A few seconds + API/GPU cost | Too slow and depends on an external model for 2,000 reviews a week. |

## 2. Labels

I only trained on the **600 labelled reviews** in `data/reviews.csv` (and never edited the file). I also tried using the **920 unlabelled reviews** by letting the model auto-label high-confidence ones and retraining on them, but it took ~8x longer (~1.67 s vs ~0.21 s) and slightly lowered theme accuracy (`0.878` vs `0.883`) because confident mistakes reinforced themselves.

Looking through the 600 rows, I noticed a few noisy intern labels (like `"superb 😍😍..."` tagged as `late_delivery` and `"Too costly"` tagged as `late_delivery`). Keeping `LinearSVC` lightly regularized stopped it from memorizing those mistakes.

## 3. What I chose and why

I chose **Word + Character TF-IDF with `LinearSVC`** (plus a few simple cue tags for item swaps, sarcasm, and emojis). For 2,000 reviews a week, it trains in ~0.2 seconds, predicts 1,000 reviews in ~300 ms for \$0, and gives better accuracy than rules or Naive Bayes without needing an LLM.

## 4. Where it goes wrong

1. **Reviews with two problems:** `"Ordered for my family. fries were cold and limp. and the rider was rude. 1 star 😞"` — the first complaint is `cold_food`, but the second part about the rider pushed the prediction to `rude_staff`.
2. **Short praise after a complaint-style opener:** `"3rd time this month. pizza tasted like home"` — predicted `negative` because `"3rd time this month"` usually appears in complaints.
3. **Borderline neutral reviews:** `"rider was a bit impatieet but ok 😐😐"` — predicted `neutral` because of `"ok"` and `😐`, while the intern marked it `negative`.

**How I solved earlier mistakes (and what I'd do for the rest):**
- *Fixed during development:* typos (`"app crased"`, `"otp neevr came"`) and Hinglish were fixed by adding character n-grams `(3, 5)`; dynamic item swaps (`"ordered X, got Y"`) and sarcasm (`"great, only 90 minutes late"`) were fixed by adding simple cue tags in `reviews/preprocess.py`.

## 5. One number that shows it works

**Theme accuracy 0.883 and sentiment accuracy 0.885** across 5-fold cross-validation on the 600 labelled reviews (and **0.840 theme / 0.853 sentiment** on 150 held-out reviews).
