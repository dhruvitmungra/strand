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
