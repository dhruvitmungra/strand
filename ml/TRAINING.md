# Training on free resources

Nothing trains on a laptop or phone. Checked in December 2026; free offers change often.

| Service | Role | What it gives | Watch out for |
|---|---|---|---|
| [Kaggle](https://www.kaggle.com/docs/efficient-gpu-usage) | Main | 30 GPU hours a week, sometimes more; 16 GB cards; sessions up to 12 hours | Needs phone verification |
| [Google Colab free](https://colab.research.google.com/) | First backup | Sessions up to 12 hours | No published quota; can stop when idle |
| [Lightning AI free](https://lightning.ai/) | Second backup | One studio with storage that persists | Restarts every 4 hours; monthly credit unconfirmed |
| [Modal Starter](https://modal.com/resources/best-free-cloud-gpu-tiers) | Only if no card is needed | $30 of credit a month | Use beyond the credit is billed |

Ruled out: SageMaker Studio Lab (closed to new users), Paperspace free (8 GB card), Hugging Face
ZeroGPU (minutes a day, meant for demos).

**Rules**

1. No payment details are entered on any service.
2. Every run saves a checkpoint at least every 30 minutes and can resume elsewhere.
3. Datasets and checkpoints live in one private store that every service can read.

## Phase 1: judging the teacher

[`teacher/phase1.ipynb`](teacher/phase1.ipynb) makes about 200 before/after pairs with FLUX.2 klein 4B
and packs them into one page for judging by eye. No training starts until most of them look real.

- **People:** 27 openly licensed photos and 73 invented portraits, balanced across six skin tones.
- **Edits:** a buzz cut and short stubble for each person.
- **Automatic checks:** how far the face moved, and how much the face, background and styled area
  changed. The ratings show which limits separate good pairs from bad ones, so later runs can reject
  failures without a person looking.
- **Photo rules:** no children, no public figures, no names or identity labels. The repository holds
  only photo IDs and credits. Notebook output stays private because it includes edited real people.

**First run, 30 December 2026:** 200 pairs in 34 minutes on two T4 cards, about 559 pairs an hour
(6.9 seconds a picture in float16, against 42.9 in bfloat16). In the six-person preview
the haircuts looked convincing, but the prompt listed glasses among the things to keep, and the model put glasses on men who had none. Glasses
are now named only for people wearing them.

The notebook installs its own pinned environment. CI runs the whole notebook with a miniature model;
it does not cover GPU memory, speed or picture quality.
